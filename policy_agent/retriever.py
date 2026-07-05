from __future__ import annotations

import math
import re
from collections import Counter

from policy_agent.models import PolicyChunk


TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+")


def split_policy_documents(docs: dict[str, str]) -> list[PolicyChunk]:
    chunks: list[PolicyChunk] = []
    for doc_name, content in docs.items():
        section = "General"
        buffer: list[str] = []
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(("第一", "第二", "第三", "第四", "第五", "第六")) and "条" in line:
                if buffer:
                    chunks.append(PolicyChunk(doc_name=doc_name, section=section, text="\n".join(buffer)))
                    buffer = []
                section = line
            else:
                buffer.append(line)
        if buffer:
            chunks.append(PolicyChunk(doc_name=doc_name, section=section, text="\n".join(buffer)))
    return chunks


def retrieve_chunks(query: str, chunks: list[PolicyChunk], top_k: int = 4) -> list[PolicyChunk]:
    query_tokens = tokenize(query)
    if not query_tokens:
        return []
    query_counter = Counter(query_tokens)
    scored: list[PolicyChunk] = []
    for chunk in chunks:
        chunk_tokens = tokenize(f"{chunk.doc_name} {chunk.section} {chunk.text}")
        score = cosine_score(query_counter, Counter(chunk_tokens))
        if score > 0:
            scored.append(chunk.model_copy(update={"score": round(score, 4)}))
    return sorted(scored, key=lambda item: item.score, reverse=True)[:top_k]


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower())
    expanded: list[str] = []
    for token in tokens:
        expanded.append(token)
        if len(token) > 1 and re.search(r"[\u4e00-\u9fff]", token):
            expanded.extend(list(token))
    return expanded


def cosine_score(left: Counter[str], right: Counter[str]) -> float:
    common = set(left) & set(right)
    numerator = sum(left[token] * right[token] for token in common)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)
