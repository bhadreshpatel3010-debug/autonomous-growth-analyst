import sys
from pathlib import Path
from importlib import import_module
import streamlit as st
import plotly.express as px

sys.path.append(str(Path(__file__).resolve().parent / "src"))
from utils_db import get_connection, DB_PATH

agent_module = import_module("3_agent_graph")

st.set_page_config(page_title="Autonomous Growth Analyst", layout="wide")
st.title("Autonomous Growth Analyst — eCommerce Funnel & Attribution")

if not DB_PATH.exists():
    st.warning("Run `python src/1_generate_data.py` and `python src/2_ml_models.py` first.")
    st.stop()

con = get_connection(read_only=True)

c1, c2, c3, c4 = st.columns(4)
total_events = con.execute("SELECT SUM(views + carts + purchases) FROM daily_category_funnel").fetchone()[0]
total_purchases = con.execute("SELECT SUM(purchases) FROM daily_category_funnel").fetchone()[0]
total_rev = con.execute("SELECT SUM(revenue) FROM daily_category_funnel").fetchone()[0]
avg_churn = con.execute("SELECT AVG(churn_prob) FROM user_rfm_scores").fetchone()[0]

c1.metric("Funnel Events Analyzed", f"{total_events:,.0f}")
c2.metric("Total Purchases", f"{total_purchases:,.0f}")
c3.metric("Gross Merchandise Value", f"${total_rev:,.2f}")
c4.metric("Avg User Churn Risk", f"{avg_churn*100:.1f}%")

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Daily Purchase Trend by Top Category")
    trend_df = con.execute("""
        SELECT event_date, top_category, purchases
        FROM daily_category_funnel
        WHERE top_category IN ('electronics', 'appliances', 'computers', 'furniture', 'apparel')
        ORDER BY event_date
    """).df()
    st.plotly_chart(px.line(trend_df, x="event_date", y="purchases", color="top_category"), width="stretch")

with col_right:
    st.subheader("Markov Multi-Touch Category Attribution")
    attr_df = con.execute("SELECT * FROM category_attribution LIMIT 8").df()
    st.plotly_chart(px.bar(attr_df, x="top_category", y="markov_attributed_revenue", color="markov_share"), width="stretch")

st.subheader("Ask the Gemini Autonomous Growth Agent")
question = st.text_input(
    "Ask a natural-language question:",
    value="Which category had a conversion drop recently, and which brands in electronics have the lowest cart-to-purchase rate?"
)
if st.button("Investigate with Gemini"):
    with st.spinner("Gemini is querying DuckDB and diagnosing root causes..."):
        graph = agent_module.build_growth_graph()
        out = graph.invoke({"question": question})
        with st.expander("View Gemini's Generated DuckDB SQL & Raw Table"):
            st.code(out.get("generated_sql", ""), language="sql")
            st.markdown(out.get("sql_results", ""))
        st.markdown(out["final_report"])

con.close()
