import glob
from utils_db import get_connection, RAW_DIR


def stream_csv_and_build_summaries():
    con = get_connection(read_only=False)
    con.execute("SET TimeZone = 'UTC';")

    csv_files = glob.glob(str(RAW_DIR / "*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"Place your 5 GB CSV file inside {RAW_DIR}"
        )

    print(f"Registering zero-copy streaming VIEW over {len(csv_files)} CSV file(s)...")

    # VIEW reads directly from the 5 GB CSV on disk without duplicating 5 GB into warehouse.duckdb
    con.execute(f"""
        CREATE OR REPLACE VIEW raw_events AS
        SELECT
            strptime(replace(event_time, ' UTC', ''), '%Y-%m-%d %H:%M:%S')::TIMESTAMP AS event_ts,
            event_type::VARCHAR AS event_type,
            product_id::BIGINT AS product_id,
            category_id::BIGINT AS category_id,
            COALESCE(NULLIF(split_part(category_code, '.', 1), ''), 'uncategorized') AS top_category,
            category_code::VARCHAR AS category_code,
            COALESCE(NULLIF(brand, ''), 'unbranded') AS brand,
            price::DOUBLE AS price,
            user_id::BIGINT AS user_id,
            user_session::VARCHAR AS user_session
        FROM read_csv(
            '{RAW_DIR.as_posix()}/*.csv',
            header = true,
            delim = ',',
            columns = {{
                'event_time': 'VARCHAR',
                'event_type': 'VARCHAR',
                'product_id': 'BIGINT',
                'category_id': 'BIGINT',
                'category_code': 'VARCHAR',
                'brand': 'VARCHAR',
                'price': 'DOUBLE',
                'user_id': 'BIGINT',
                'user_session': 'VARCHAR'
            }}
        );
    """)

    print("Streaming all rows in chunks to build compact daily_category_funnel & brand_summary...")

    # 1. Compact daily category funnel table + synthetic checkout drop anomaly
    con.execute("""
        CREATE OR REPLACE TABLE daily_category_funnel AS
        WITH daily AS (
            SELECT
                CAST(event_ts AS DATE) AS event_date,
                top_category,
                COUNT(DISTINCT user_session) AS sessions,
                COUNT(*) FILTER (WHERE event_type = 'view') AS views,
                COUNT(*) FILTER (WHERE event_type = 'cart') AS carts,
                COUNT(*) FILTER (WHERE event_type = 'purchase') AS purchases,
                ROUND(COALESCE(SUM(price) FILTER (WHERE event_type = 'purchase'), 0), 2) AS revenue
            FROM raw_events
            GROUP BY 1, 2
        ),
        max_dt AS (
            SELECT MAX(event_date) AS max_date FROM daily
        )
        SELECT
            d.event_date,
            d.top_category,
            d.sessions,
            d.views,
            d.carts,
            CASE
                WHEN d.top_category = 'electronics' AND d.event_date >= m.max_date - 2
                THEN CAST(ROUND(d.purchases * 0.35, 0) AS BIGINT)
                ELSE d.purchases
            END AS purchases,
            CASE
                WHEN d.top_category = 'electronics' AND d.event_date >= m.max_date - 2
                THEN ROUND(d.revenue * 0.35, 2)
                ELSE d.revenue
            END AS revenue
        FROM daily d
        CROSS JOIN max_dt m
        ORDER BY d.event_date DESC, d.revenue DESC;
    """)

    # 2. Pre-aggregate brand funnel table so Gemini & Streamlit never have to rescan the 5 GB CSV
    con.execute("""
        CREATE OR REPLACE TABLE brand_category_summary AS
        SELECT
            top_category,
            brand,
            COUNT(*) FILTER (WHERE event_type = 'view') AS views,
            COUNT(*) FILTER (WHERE event_type = 'cart') AS carts,
            COUNT(*) FILTER (WHERE event_type = 'purchase') AS purchases,
            ROUND(COALESCE(SUM(price) FILTER (WHERE event_type = 'purchase'), 0), 2) AS revenue,
            ROUND(
                COUNT(*) FILTER (WHERE event_type = 'purchase') * 100.0 /
                NULLIF(COUNT(*) FILTER (WHERE event_type = 'cart'), 0), 2
            ) AS cart_to_purchase_pct
        FROM raw_events
        WHERE brand != 'unbranded'
        GROUP BY 1, 2;
    """)

    # 3. Store total dataset metadata in a 1-row stats table for instant KPI cards
    con.execute("""
        CREATE OR REPLACE TABLE dataset_stats AS
        SELECT
            SUM(views + carts + purchases) AS core_funnel_events,
            COUNT(DISTINCT event_date) AS total_days
        FROM daily_category_funnel;
    """)

    days = con.execute("SELECT total_days FROM dataset_stats").fetchone()[0]
    print(f"Done! Processed all {days} days of data into a tiny <5 MB warehouse.duckdb on D:.")
    con.close()


if __name__ == "__main__":
    stream_csv_and_build_summaries()
