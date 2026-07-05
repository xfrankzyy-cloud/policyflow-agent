from __future__ import annotations

import json
import os

from openai import OpenAI

from policy_agent.models import ApprovalAssessment, PolicyAnswer, PolicyChunk


def build_answer_with_llm(
    query: str,
    query_type: str,
    chunks: list[PolicyChunk],
    assessment: ApprovalAssessment,
) -> PolicyAnswer | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    base_url = os.getenv("OPENAI_BASE_URL")
    model = os.getenv("OPENAI_MODEL", "glm-4")
    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
    evidence_text = "\n\n".join(
        f"[{index}] {chunk.doc_name} / {chunk.section}\n{chunk.text}"
        for index, chunk in enumerate(chunks, start=1)
    )
    prompt = f"""
你是企业制度问答与审批辅助 Agent。请只基于给定制度片段回答。

返回严格 JSON，字段如下：
conclusion: string
evidence: string array
risk_level: Low / Medium / High
needs_human_approval: boolean
next_steps: string array

用户问题：{query}
问题类型：{query_type}
规则评估：{assessment.model_dump()}
制度片段：
{evidence_text}
"""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你输出简洁、可执行、带制度依据的企业制度答复。"},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
    )
    data = json.loads(response.choices[0].message.content or "{}")
    return PolicyAnswer(
        conclusion=data.get("conclusion", ""),
        evidence=data.get("evidence", []),
        risk_level=data.get("risk_level", assessment.risk_level),
        needs_human_approval=bool(data.get("needs_human_approval", assessment.needs_human_approval)),
        next_steps=data.get("next_steps", []),
        markdown=answer_to_markdown(data, source="llm"),
        source="llm",
    )


def answer_to_markdown(data: dict, source: str) -> str:
    def bullet(items: list[str]) -> str:
        return "\n".join(f"- {item}" for item in items) if items else "- 暂无。"

    return "\n\n".join(
        [
            "## PolicyFlow Answer",
            f"### 结论\n{data.get('conclusion', '')}",
            f"### 风险等级\n{data.get('risk_level', 'Medium')}",
            f"### 是否需要人工审批\n{'是' if data.get('needs_human_approval') else '否'}",
            f"### 制度依据\n{bullet(data.get('evidence', []))}",
            f"### 建议下一步\n{bullet(data.get('next_steps', []))}",
            f"### Report Source\n{source}",
        ]
    )
