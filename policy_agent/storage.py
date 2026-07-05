from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from policy_agent.models import PolicyRunResult


def init_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                query_type TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                needs_human_approval INTEGER NOT NULL,
                source TEXT NOT NULL,
                markdown TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def save_run(path: Path, result: PolicyRunResult) -> None:
    init_db(path)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT INTO runs (
                query, query_type, risk_level, needs_human_approval, source, markdown, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.query,
                result.query_type,
                result.answer.risk_level,
                int(result.answer.needs_human_approval),
                result.answer.source,
                result.answer.markdown,
                json.dumps(result.model_dump(), ensure_ascii=False),
            ),
        )


def list_runs(path: Path, limit: int = 10) -> list[dict[str, object]]:
    init_db(path)
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, query, query_type, risk_level, needs_human_approval, source, created_at
            FROM runs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]
