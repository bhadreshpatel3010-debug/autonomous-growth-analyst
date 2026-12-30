import os
import re
from pathlib import Path
from typing import TypedDict, List
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from utils_db import get_connection

# Load GOOGLE_API_KEY from D:\autonomous-growth-analyst\.env
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

SCHEMA_CONTEXT = """
DuckDB Tables available in warehouse.duckdb:
1. raw_events (event_ts TIMESTAMP, event_type VARCHAR ['view','cart','remove_from_cart','purchase'], product_id BIGINT, category_id BIGINT, top_category VARCHAR, category_code VARCHAR, brand VARCHAR, price DOUBLE, user_id BIGINT, user_session VARCHAR)
2. daily_category_funnel (event_date DATE, top_category VARCHAR, sessions BIGINT, views BIGINT, carts BIGINT, purchases BIGINT, revenue DOUBLE)
3. category_attribution (top_category VARCHAR, purchases BIGINT, direct_revenue DOUBLE, markov_share DOUBLE, markov_attributed_revenue DOUBLE)
4. user_rfm_scores (user_id BIGINT, recency_days INT, session_freq BIGINT, total_views BIGINT, total_carts BIGINT, total_purchases BIGINT, historical_spend DOUBLE, churn_label INT, churn_prob DOUBLE, predicted_90d_ltv DOUBLE)
"""


def get_gemini_llm() -> ChatGoogleGenerativeAI:
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY missing. Add it to D:\\autonomous-growth-analyst\\.env")
    return ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0.1,
    )


class AnalystState(TypedDict):
    question: str
    anomalies: List[dict]
    generated_sql: str
    sql_results: str
    attribution: List[dict]
    final_report: str


def detect_funnel_anomalies_node(state: AnalystState) -> dict:
    con = get_connection(read_only=True)
    df = con.execute("""
        WITH max_dt AS (SELECT MAX(event_date) AS md FROM daily_category_funnel),
        baseline AS (
            SELECT
                f.top_category,
                AVG(f.purchases) AS avg_purchases,
                STDDEV(f.purchases) AS std_purchases
            FROM daily_category_funnel f
            CROSS JOIN max_dt m
            WHERE f.event_date < m.md - 2
            GROUP BY f.top_category
        )
        SELECT
            f.event_date,
            f.top_category,
            f.carts,
            f.purchases,
            ROUND(b.avg_purchases, 1) AS baseline_purchases,
            ROUND((f.purchases - b.avg_purchases) / NULLIF(b.std_purchases, 0), 2) AS z_score
        FROM daily_category_funnel f
        JOIN baseline b ON f.top_category = b.top_category
        CROSS JOIN max_dt m
        WHERE f.event_date >= m.md - 2
          AND ABS((f.purchases - b.avg_purchases) / NULLIF(b.std_purchases, 0)) > 2.0
        ORDER BY z_score ASC
    """).df()
    con.close()
    return {"anomalies": df.to_dict(orient="records")}


def gemini_sql_analyst_node(state: AnalystState) -> dict:
    """Uses Gemini to generate and execute a read-only DuckDB query for the user's question."""
    llm = get_gemini_llm()
    prompt = f"""You are a senior DuckDB data engineer. Write ONE valid, read-only DuckDB SELECT query to answer the user's question.
{SCHEMA_CONTEXT}

Rules:
- Return ONLY raw SQL (no markdown fences, no explanations).
- Only use SELECT or WITH ... SELECT. Never modify data.
- Always include LIMIT 15 so output stays compact.
- For fast queries over 42M rows, prefer aggregated tables (daily_category_funnel, category_attribution, user_rfm_scores) unless brand/product/session detail from raw_events is explicitly needed.

User Question: {state['question']}
"""
    raw_sql = llm.invoke(prompt).content.strip()
    clean_sql = re.sub(r"^```(?:sql)?|```$", "", raw_sql, flags=re.IGNORECASE | re.MULTILINE).strip()

    # Safety guard: block non-read queries
    if not re.match(r"^(SELECT|WITH)\b", clean_sql, flags=re.IGNORECASE):
        return {"generated_sql": clean_sql, "sql_results": "Blocked non-SELECT query."}

    con = get_connection(read_only=True)
    try:
        res_df = con.execute(clean_sql).df()
        result_str = res_df.to_markdown(index=False) if not res_df.empty else "Query returned 0 rows."
    except Exception as e:
        result_str = f"SQL Execution Error: {e}"
    finally:
        con.close()

    return {"generated_sql": clean_sql, "sql_results": result_str}


def fetch_attribution_node(state: AnalystState) -> dict:
    con = get_connection(read_only=True)
    df = con.execute("SELECT * FROM category_attribution ORDER BY markov_attributed_revenue DESC LIMIT 5").df()
    con.close()
    return {"attribution": df.to_dict(orient="records")}


def synthesize_report_node(state: AnalystState) -> dict:
    """Uses Gemini to synthesize anomalies, SQL findings, and Markov attribution into recommendations."""
    llm = get_gemini_llm()
    prompt = f"""You are an Autonomous Growth Analyst AI advising a VP of Growth & eCommerce.
Analyze the evidence below and write a crisp, executive-ready diagnosis with concrete next actions.

User Question: {state['question']}

1. Automated Z-Score Funnel Anomalies (Last 72 Hours):
{state.get('anomalies', [])}

2. Custom DuckDB Query Executed:
{state.get('generated_sql', '')}

3. Custom Query Results:
{state.get('sql_results', '')}

4. Top Markov Multi-Touch Category Attribution:
{state.get('attribution', [])}

Structure your response with:
- **Executive Summary** (2-3 bullet points with exact numbers)
- **Root-Cause Diagnosis** (connecting anomalies + SQL data)
- **Recommended Growth Actions** (3 prioritized, high-ROI experiments or fixes)
"""
    response = llm.invoke(prompt)
    return {"final_report": response.content}


def build_growth_graph():
    builder = StateGraph(AnalystState)
    builder.add_node("detect_anomalies", detect_funnel_anomalies_node)
    builder.add_node("gemini_sql_analyst", gemini_sql_analyst_node)
    builder.add_node("fetch_attribution", fetch_attribution_node)
    builder.add_node("synthesize_report", synthesize_report_node)

    builder.add_edge(START, "detect_anomalies")
    builder.add_edge("detect_anomalies", "gemini_sql_analyst")
    builder.add_edge("gemini_sql_analyst", "fetch_attribution")
    builder.add_edge("fetch_attribution", "synthesize_report")
    builder.add_edge("synthesize_report", END)

    return builder.compile()
