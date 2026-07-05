from __future__ import annotations

import re
from typing import TypedDict

from langgraph.graph import END, StateGraph

from policy_agent.llm import answer_to_markdown, build_answer_with_llm
from policy_agent.models import AgentStep, ApprovalAssessment, PolicyAnswer, PolicyChunk, PolicyRunResult
from policy_agent.retriever import retrieve_chunks


class PolicyState(TypedDict, total=False):
    query: str
    chunks: list[PolicyChunk]
    retrieved_chunks: list[PolicyChunk]
    query_type: str
    assessment: ApprovalAssessment
    answer: PolicyAnswer
    steps: list[AgentStep]


def run_policy_agent(query: str, chunks: list[PolicyChunk]) -> PolicyRunResult:
    graph = StateGraph(PolicyState)
    graph.add_node("classify_query", classify_query)
    graph.add_node("retrieve_policy", retrieve_policy)
    graph.add_node("assess_approval", assess_approval)
    graph.add_node("generate_answer", generate_answer)
    graph.set_entry_point("classify_query")
    graph.add_edge("classify_query", "retrieve_policy")
    graph.add_edge("retrieve_policy", "assess_approval")
    graph.add_edge("assess_approval", "generate_answer")
    graph.add_edge("generate_answer", END)
    state = graph.compile().invoke({"query": query, "chunks": chunks, "steps": []})
    return PolicyRunResult(
        query=query,
        query_type=state["query_type"],  # type: ignore[arg-type]
        retrieved_chunks=state["retrieved_chunks"],
        assessment=state["assessment"],
        answer=state["answer"],
        steps=state.get("steps", []),
    )


def classify_query(state: PolicyState) -> PolicyState:
    query = state["query"]
    approval_keywords = ["报销", "审批", "采购", "申请", "超标", "多少钱", "金额", "酒店", "请假"]
    unclear_keywords = ["怎么办", "可以吗", "行不行"]
    if any(keyword in query for keyword in approval_keywords):
        query_type = "approval_request"
    elif any(keyword in query for keyword in unclear_keywords):
        query_type = "unclear"
    else:
        query_type = "policy_qa"
    return {
        **state,
        "query_type": query_type,
        "steps": [
            *state.get("steps", []),
            AgentStep(
                name="classify_query",
                description="Classified the user query by business intent.",
                output={"query_type": query_type},
            ),
        ],
    }


def retrieve_policy(state: PolicyState) -> PolicyState:
    retrieved = retrieve_chunks(state["query"], state["chunks"], top_k=4)
    return {
        **state,
        "retrieved_chunks": retrieved,
        "steps": [
            *state.get("steps", []),
            AgentStep(
                name="retrieve_policy",
                description="Retrieved the most relevant policy chunks from local documents.",
                output={
                    "retrieved": [
                        {"doc": chunk.doc_name, "section": chunk.section, "score": chunk.score}
                        for chunk in retrieved
                    ]
                },
            ),
        ],
    }


def assess_approval(state: PolicyState) -> PolicyState:
    query = state["query"]
    evidence_text = "\n".join(chunk.text for chunk in state.get("retrieved_chunks", []))
    amount = detect_amount(query)
    limit = detect_limit(evidence_text)
    needs_human = False
    risk_level = "Low"
    reason = "未发现明显超标或高风险信号。"

    if amount and limit and amount > limit:
        needs_human = True
        risk_level = "High"
        reason = f"申请金额 {amount:.0f} 元高于制度标准 {limit:.0f} 元，需要人工审批。"
    elif any(keyword in query for keyword in ["超标", "特殊", "客户数据", "生产系统", "长期合同"]):
        needs_human = True
        risk_level = "Medium"
        reason = "问题涉及特殊场景或高风险关键词，建议人工确认。"
    elif not state.get("retrieved_chunks"):
        needs_human = True
        risk_level = "Medium"
        reason = "未检索到明确制度依据，需要人工确认。"

    assessment = ApprovalAssessment(
        needs_human_approval=needs_human,
        risk_level=risk_level,  # type: ignore[arg-type]
        reason=reason,
        detected_amount=amount,
        policy_limit=limit,
    )
    return {
        **state,
        "assessment": assessment,
        "steps": [
            *state.get("steps", []),
            AgentStep(
                name="assess_approval",
                description="Assessed whether the request exceeds policy limits or needs human approval.",
                output=assessment.model_dump(),
            ),
        ],
    }


def generate_answer(state: PolicyState) -> PolicyState:
    llm_error: str | None = None
    try:
        answer = build_answer_with_llm(
            state["query"],
            state["query_type"],
            state.get("retrieved_chunks", []),
            state["assessment"],
        )
    except Exception as exc:  # noqa: BLE001
        llm_error = f"{type(exc).__name__}: {exc}"
        answer = None

    if answer is None:
        answer = build_fallback_answer(
            state["query"],
            state.get("retrieved_chunks", []),
            state["assessment"],
            llm_error=llm_error,
        )

    return {
        **state,
        "answer": answer,
        "steps": [
            *state.get("steps", []),
            AgentStep(
                name="generate_answer",
                description="Generated the final answer with LLM or rule-based fallback.",
                output={"source": answer.source, "risk_level": answer.risk_level, "llm_error": llm_error},
            ),
        ],
    }


def build_fallback_answer(
    query: str,
    chunks: list[PolicyChunk],
    assessment: ApprovalAssessment,
    llm_error: str | None,
) -> PolicyAnswer:
    evidence = [f"{chunk.doc_name} / {chunk.section}: {chunk.text}" for chunk in chunks[:3]]
    conclusion = assessment.reason
    next_steps = ["查看引用制度条款。"]
    if assessment.needs_human_approval:
        next_steps.append("提交直属主管或相关负责人进行人工审批。")
    else:
        next_steps.append("按制度准备材料并正常提交。")
    if llm_error:
        next_steps.append("LLM 调用失败，当前为规则 fallback 结果。")
    data = {
        "conclusion": conclusion,
        "evidence": evidence,
        "risk_level": assessment.risk_level,
        "needs_human_approval": assessment.needs_human_approval,
        "next_steps": next_steps,
    }
    return PolicyAnswer(
        conclusion=conclusion,
        evidence=evidence,
        risk_level=assessment.risk_level,
        needs_human_approval=assessment.needs_human_approval,
        next_steps=next_steps,
        markdown=answer_to_markdown(data, source="rule_fallback"),
        source="rule_fallback",
    )


def detect_amount(text: str) -> float | None:
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*(?:元|块|rmb|人民币)?", text.lower())
    if not matches:
        return None
    return max(float(match) for match in matches)


def detect_limit(text: str) -> float | None:
    limit_matches = re.findall(r"(?:标准|以内|超过|不超过|金额)\D{0,8}(\d+(?:\.\d+)?)\s*元", text)
    if not limit_matches:
        all_amounts = re.findall(r"(\d+(?:\.\d+)?)\s*元", text)
        if not all_amounts:
            return None
        return min(float(value) for value in all_amounts)
    return min(float(value) for value in limit_matches)
