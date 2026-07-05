from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


QueryType = Literal["policy_qa", "approval_request", "unclear"]
RiskLevel = Literal["Low", "Medium", "High"]


class PolicyChunk(BaseModel):
    doc_name: str
    section: str
    text: str
    score: float = 0.0


class ApprovalAssessment(BaseModel):
    needs_human_approval: bool
    risk_level: RiskLevel
    reason: str
    detected_amount: float | None = None
    policy_limit: float | None = None


class AgentStep(BaseModel):
    name: str
    description: str
    output: dict[str, object] = Field(default_factory=dict)


class PolicyAnswer(BaseModel):
    conclusion: str
    evidence: list[str] = Field(default_factory=list)
    risk_level: RiskLevel
    needs_human_approval: bool
    next_steps: list[str] = Field(default_factory=list)
    markdown: str
    source: str


class PolicyRunResult(BaseModel):
    query: str
    query_type: QueryType
    retrieved_chunks: list[PolicyChunk]
    assessment: ApprovalAssessment
    answer: PolicyAnswer
    steps: list[AgentStep] = Field(default_factory=list)
