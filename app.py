import streamlit as st
from src import agent_graph as agent_module


st.subheader("Ask the Gemini Autonomous Growth Agent")
question = st.text_input(
    "Ask any natural-language question across your 42M+ events:",
    value="Which category had a conversion drop recently, and which brands in electronics have the lowest cart-to-purchase rate?"
)
if st.button("Investigate with Gemini"):
    with st.spinner("Gemini is querying DuckDB on D: and diagnosing root causes..."):
        graph = agent_module.build_growth_graph()
        out = graph.invoke({"question": question})
        with st.expander("View Gemini's Generated DuckDB SQL & Raw Table"):
            st.code(out.get("generated_sql", ""), language="sql")
            st.markdown(out.get("sql_results", ""))
        st.markdown(out["final_report"])
