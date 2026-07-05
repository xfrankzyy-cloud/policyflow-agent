from policy_agent.graph import run_policy_agent
from policy_agent.retriever import retrieve_chunks, split_policy_documents
from policy_agent.sample_docs import load_sample_policies


def test_retrieves_travel_policy_for_hotel_query():
    chunks = split_policy_documents(load_sample_policies())
    retrieved = retrieve_chunks("上海出差酒店 680 元可以报销吗", chunks)

    assert retrieved
    assert retrieved[0].doc_name == "差旅报销制度"


def test_hotel_over_limit_needs_human_approval():
    chunks = split_policy_documents(load_sample_policies())
    result = run_policy_agent("我去上海出差，酒店 680 元一晚，可以报销吗？", chunks)

    assert result.query_type == "approval_request"
    assert result.assessment.needs_human_approval is True
    assert result.answer.risk_level in {"Medium", "High"}
    assert len(result.steps) == 4
