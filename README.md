# PolicyFlow Agent

PolicyFlow Agent is a local enterprise policy QA and approval assistant. It demonstrates how an agent can retrieve company policy clauses, reason about approval risk, and generate a cited answer for business users.

## Highlights

- RAG-style policy retrieval from local policy documents
- LangGraph workflow orchestration for multi-step agent execution
- Query classification, policy retrieval, risk assessment, and answer generation
- Human-in-the-loop approval flag for high-risk requests
- LLM generation through OpenAI-compatible providers
- Rule-based fallback when no model key is available
- SQLite history storage for reviewed questions
- Streamlit UI with execution trace for demos and interviews

## Agent Workflow

```text
User question
  -> classify_query
  -> retrieve_policy
  -> assess_approval
  -> generate_answer
  -> cited answer + risk level + approval decision
```

## Tech Stack

- Python
- Streamlit
- LangGraph
- Pydantic
- SQLite
- OpenAI-compatible LLM API
- Pytest

## Project Structure

```text
policy-agent/
  app.py
  requirements.txt
  .env.example
  policy_agent/
    graph.py
    llm.py
    models.py
    policies.py
    retrieval.py
    storage.py
  tests/
    test_graph.py
```

## Run Locally

```powershell
cd policy-agent
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
python -m streamlit run app.py --server.port 8502
```

Open:

```text
http://localhost:8502
```

## Environment Variables

```env
OPENAI_API_KEY=
OPENAI_MODEL=glm-4
OPENAI_BASE_URL=https://open.bigmodel.cn/api/paas/v4/
```

The project can still run without an API key. In that case, it uses deterministic rule-based fallback output.

## Demo Questions

```text
我去上海出差，酒店 680 元一晚，可以报销吗？
```

```text
我请病假 2 天需要什么材料？
```

```text
采购一台 12000 元的服务器需要谁审批？
```

## Resume Pitch

Built an enterprise policy QA and approval assistant using LangGraph and RAG-style retrieval. The system supports local policy loading, chunk retrieval, query routing, approval risk assessment, cited answer generation, LLM fallback, agent execution trace display, and SQLite history.
