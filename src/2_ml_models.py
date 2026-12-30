import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.ensemble import RandomForestClassifier
from utils_db import get_connection


def compute_markov_category_attribution(con) -> pd.DataFrame:
    """Builds a first-order Markov transition matrix over session category paths."""
    # Sample up to 250k multi-step sessions in DuckDB to keep RAM tiny
    paths_df = con.execute("""
        WITH session_paths AS (
            SELECT
                user_session,
                list(top_category ORDER BY event_ts) AS cat_path,
                MAX(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS converted
            FROM raw_events
            WHERE top_category != 'uncategorized'
            GROUP BY user_session
            USING SAMPLE 250000 ROWS
        )
        SELECT cat_path, converted FROM session_paths;
    """).df()

    transitions = defaultdict(lambda: defaultdict(int))
    state_totals = defaultdict(int)

    for path, converted in zip(paths_df["cat_path"], paths_df["converted"]):
        # Deduplicate consecutive identical categories in a session
        dedup = [path[0]]
        for c in path[1:]:
            if c != dedup[-1]:
                dedup.append(c)

        seq = ["START"] + dedup + (["CONVERSION"] if converted == 1 else ["NULL"])
        for a, b in zip(seq[:-1], seq[1:]):
            transitions[a][b] += 1
            state_totals[a] += 1

    states = sorted([s for s in state_totals.keys() if s not in ("START", "CONVERSION", "NULL")])
    idx = {s: i for i, s in enumerate(["START"] + states)}
    n = len(idx)

    # Transition matrix P among transient states and vector R to CONVERSION
    P = np.zeros((n, n))
    R = np.zeros(n)

    for s, i in idx.items():
        tot = state_totals[s]
        if tot == 0:
            continue
        for nxt, cnt in transitions[s].items():
            if nxt in idx:
                P[i, idx[nxt]] = cnt / tot
            elif nxt == "CONVERSION":
                R[i] = cnt / tot

    def baseline_conv_prob(P_mat, R_vec):
        # Fundamental matrix N = (I - P)^-1; conversion prob from START is (N @ R)[0]
        I = np.eye(len(P_mat))
        try:
            N = np.linalg.inv(I - P_mat)
            return float((N @ R_vec)[0])
        except np.linalg.LinAlgError:
            return 0.0

    base_p = baseline_conv_prob(P, R)
    removal_effects = {}

    for s in states:
        i = idx[s]
        P_removed = P.copy()
        R_removed = R.copy()
        P_removed[i, :] = 0.0
        R_removed[i] = 0.0
        p_without = baseline_conv_prob(P_removed, R_removed)
        removal_effects[s] = max(0.0, base_p - p_without)

    total_effect = sum(removal_effects.values()) or 1.0

    rev_df = con.execute("""
        SELECT top_category, SUM(purchases) AS purchases, SUM(revenue) AS direct_revenue
        FROM daily_category_funnel
        WHERE top_category != 'uncategorized'
        GROUP BY top_category
    """).df()

    total_rev = rev_df["direct_revenue"].sum()
    rev_df["markov_share"] = rev_df["top_category"].map(
        lambda c: round(removal_effects.get(c, 0.0) / total_effect, 4)
    )
    rev_df["markov_attributed_revenue"] = (rev_df["markov_share"] * total_rev).round(2)
    rev_df = rev_df.sort_values("markov_attributed_revenue", ascending=False)

    con.execute("CREATE OR REPLACE TABLE category_attribution AS SELECT * FROM rev_df")
    return rev_df


def score_user_rfm_churn(con) -> pd.DataFrame:
    """Computes real RFM features per user in DuckDB and scores churn & predicted LTV."""
    rfm = con.execute("""
        WITH ref AS (SELECT MAX(event_ts) AS max_ts FROM raw_events)
        SELECT
            u.user_id,
            DATE_DIFF('day', MAX(u.event_ts), r.max_ts) AS recency_days,
            COUNT(DISTINCT u.user_session) AS session_freq,
            COUNT(*) FILTER (WHERE u.event_type = 'view') AS total_views,
            COUNT(*) FILTER (WHERE u.event_type = 'cart') AS total_carts,
            COUNT(*) FILTER (WHERE u.event_type = 'purchase') AS total_purchases,
            ROUND(COALESCE(SUM(u.price) FILTER (WHERE u.event_type = 'purchase'), 0), 2) AS historical_spend
        FROM raw_events u
        CROSS JOIN ref r
        GROUP BY u.user_id, r.max_ts
        USING SAMPLE 50000 ROWS
    """).df()

    # Label users inactive in the last 14 days with <= 1 purchase as churn-risk proxy
    rfm["churn_label"] = ((rfm["recency_days"] >= 14) & (rfm["total_purchases"] <= 1)).astype(int)

    features = ["recency_days", "session_freq", "total_views", "total_carts", "total_purchases", "historical_spend"]
    clf = RandomForestClassifier(n_estimators=60, max_depth=8, random_state=42, n_jobs=-1)
    clf.fit(rfm[features], rfm["churn_label"])

    rfm["churn_prob"] = clf.predict_proba(rfm[features])[:, 1].round(3)
    avg_order = (rfm["historical_spend"] / rfm["total_purchases"].replace(0, np.nan)).fillna(rfm["historical_spend"].median())
    rfm["predicted_90d_ltv"] = (avg_order * (1 + rfm["total_carts"] * 0.15) * (1 - rfm["churn_prob"])).round(2)

    con.execute("CREATE OR REPLACE TABLE user_rfm_scores AS SELECT * FROM rfm")
    return rfm


def run_ml_pipeline():
    con = get_connection(read_only=False)
    attr_df = compute_markov_category_attribution(con)
    rfm_df = score_user_rfm_churn(con)
    print("Top Markov Category Attribution:\n", attr_df.head(10))
    print(f"\nScored {len(rfm_df):,} real users for Churn & LTV.")
    con.close()


if __name__ == "__main__":
    run_ml_pipeline()
