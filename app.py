from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from policy_agent.graph import run_policy_agent
from policy_agent.retriever import split_policy_documents
from policy_agent.sample_docs import load_sample_policies
from policy_agent.storage import list_runs, save_run


load_dotenv(override=True)

DB_PATH = Path("data/policy_agent.db")

st.set_page_config(page_title="PolicyFlow Agent", page_icon="PF", layout="wide")

st.title("PolicyFlow Agent")
st.caption("Enterprise policy QA and approval assistant")

with st.sidebar:
    st.header("Settings")
    review_mode = st.select_slider("Review mode", options=["normal", "strict"], value="normal")
    st.divider()
    st.write("Runtime")
    st.code(
        "\n".join(
            [
                f"OPENAI_API_KEY={'set' if os.getenv('OPENAI_API_KEY') else 'missing'}",
                f"OPENAI_BASE_URL={os.getenv('OPENAI_BASE_URL', 'missing')}",
                f"OPENAI_MODEL={os.getenv('OPENAI_MODEL', 'glm-4')}",
            ]
        )
    )

if "docs" not in st.session_state:
    st.session_state["docs"] = load_sample_policies()
if "chunks" not in st.session_state:
    st.session_state["chunks"] = split_policy_documents(st.session_state["docs"])

left, right = st.columns([2, 1])
with left:
    query = st.text_area(
        "Employee question or request",
        value="我去上海出差，酒店 680 元一晚，可以报销吗？",
        height=90,
    )
with right:
    st.metric("Loaded Policies", len(st.session_state["docs"]))
    st.metric("Policy Chunks", len(st.session_state["chunks"]))

col_run, col_load, col_clear = st.columns([1, 1, 5])
with col_run:
    run = st.button("Analyze", type="primary", use_container_width=True)
with col_load:
    if st.button("Load Sample Policies", use_container_width=True):
        st.session_state["docs"] = load_sample_policies()
        st.session_state["chunks"] = split_policy_documents(st.session_state["docs"])
        st.success("Sample policies loaded.")
with col_clear:
    if st.button("Clear Result"):
        st.session_state.pop("result", None)
        st.rerun()

with st.expander("Loaded policy documents", expanded=False):
    for name, content in st.session_state["docs"].items():
        st.markdown(f"**{name}**")
        st.text(content.strip()[:1000])

if run:
    if not query.strip():
        st.error("Please enter a question.")
    else:
        with st.status("PolicyFlow Agent is running...", expanded=True) as status:
            st.write("Classifying query and retrieving policy chunks")
            result = run_policy_agent(query.strip(), st.session_state["chunks"])
            st.write("Saving run history")
            save_run(DB_PATH, result)
            status.update(label="Analysis complete", state="complete")
        st.session_state["result"] = result

result = st.session_state.get("result")
if result:
    st.subheader("Final Answer")
    st.markdown(result.answer.markdown)

    metric_a, metric_b, metric_c, metric_d = st.columns(4)
    with metric_a:
        st.metric("Query Type", result.query_type)
    with metric_b:
        st.metric("Risk Level", result.answer.risk_level)
    with metric_c:
        st.metric("Needs Approval", "Yes" if result.answer.needs_human_approval else "No")
    with metric_d:
        st.metric("Report Source", result.answer.source)

    with st.expander("Cited policy chunks", expanded=True):
        for chunk in result.retrieved_chunks:
            st.markdown(f"**{chunk.doc_name} / {chunk.section}** · score `{chunk.score}`")
            st.write(chunk.text)

    with st.expander("Agent execution steps", expanded=True):
        for index, step in enumerate(result.steps, start=1):
            st.markdown(f"**{index}. {step.name}**")
            st.caption(step.description)
            st.json(step.output)

    with st.expander("Raw agent state", expanded=False):
        st.json(result.model_dump())

st.subheader("History")
history = list_runs(DB_PATH, limit=8)
if history:
    st.dataframe(history, use_container_width=True)
else:
    st.info("No history yet.")
