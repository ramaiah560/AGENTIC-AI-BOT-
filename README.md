# Agentic AI Chatbot

A production-shaped starter for an **agentic** chatbot. The agent **reasons, calls tools, reads the results, and repeats** until it can answer. It also has short-term memory (the conversation), long-term memory (facts about each user), a knowledge base (RAG), streaming responses and a web UI.

Stack: Python 3.11+ · FastAPI · Open-Source LLMs via Groq (`openai/gpt-oss-120b`) + Gemini fallback (or Ollama / Anthropic) · Server-Sent Events.

---

## 1. Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # set GROQ_API_KEY (and optional GEMINI_API_KEY fallback) in .env
uvicorn app.main:app --reload
```

Open http://localhost:8000. Try these prompts:
- "What is (17.5% of 2340) + sqrt(144)?" → calculator tool
- "What's your refund policy?" → knowledge-base search
- "Remember that I prefer short answers in Hindi" → save_memory (recalled in later chats)
- "What time is it in Tokyo and in Delhi?" → two parallel tool calls

Run the tests (offline, no API key needed): `pytest -q`
Run with Docker: `docker build -t agent-bot . && docker run -p 8000:8000 --env-file .env agent-bot`

---

## 2. Code structure

```
agentic-chatbot/
├── app/
│   ├── main.py               # FastAPI: /api/chat, /api/chat/stream (SSE), UI, health
│   ├── config.py             # all settings from env vars
│   ├── agent/
│   │   ├── core.py           # ★ the agent loop (reason → act → observe → answer)
│   │   ├── llm.py            # LLM abstraction (Groq, Gemini, OpenAI-compat, Anthropic)
│   │   └── prompts.py        # system prompt + injected user memories
│   ├── tools/
│   │   ├── base.py           # Tool + ToolRegistry (schema, safe execution, ctx injection)
│   │   └── builtin.py        # calculator, datetime, KB search, save/recall memory
│   ├── memory/
│   │   ├── short_term.py     # recent conversation per session (→ Redis in prod)
│   │   ├── long_term.py      # durable per-user facts, retrieved by relevance
│   │   ├── knowledge.py      # RAG: ingest, chunk, search documents
│   │   └── vector_store.py   # tiny vector store (→ Chroma/Qdrant/pgvector in prod)
│   └── static/index.html     # chat UI that shows the agent's steps live
├── data/knowledge/           # drop your .md/.txt docs here (auto-indexed at startup)
├── tests/test_agent.py       # offline tests with a scripted FakeLLM
├── Dockerfile · requirements.txt · .env.example
```

---

## 3. Architecture

```mermaid
flowchart LR
    U[User / Web UI] -->|POST /api/chat/stream| API[FastAPI layer<br/>validation · SSE]
    API --> AG[Agent core<br/>agent loop]
    AG <-->|messages + tool specs| LLM[(LLM<br/>Groq / Gemini)]
    AG --> TR[Tool registry]
    TR --> T1[calculator]
    TR --> T2[current_datetime]
    TR --> T3[search_knowledge_base]
    TR --> T4[save / recall memory]
    TR -.-> T5[your tools: web, SQL, CRM, MCP…]
    AG <--> STM[(Short-term memory<br/>conversation)]
    AG <--> LTM[(Long-term memory<br/>user facts)]
    T3 --> KB[(Knowledge base<br/>vector index)]
    T4 --> LTM
    DOCS[data/knowledge/*.md] -->|ingest + chunk at startup| KB
```

| Layer | Responsibility | Swap for production |
|---|---|---|
| API (`main.py`) | Input validation, sessions, streaming | Add auth (JWT), rate limiting, CORS |
| Agent core (`core.py`) | Loop control, step budget, parallel tools, timeouts, error handling | Add a planner, reflection, or a multi-agent supervisor |
| LLM (`llm.py`) | One `complete()` interface | Groq (open-source models), Gemini fallback, Ollama/OpenAI-compatible, or Anthropic |
| Tools (`tools/`) | Typed JSON-schema tools, safe execution | Web search, DB, email, ticketing, MCP servers |
| Memory (`memory/`) | Conversation, user facts, documents | Redis + Postgres/pgvector + a real embedding model |

---

## 4. Workflow: one user turn

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant M as Memory
    participant L as LLM
    participant T as Tools
    U->>A: message
    A->>M: recall relevant user facts + conversation history
    A->>L: system prompt + history + message + tool specs
    loop until no tool calls (max AGENT_MAX_STEPS)
        L-->>A: thought + tool_use blocks
        A-->>U: stream "thought", "tool_call"
        A->>T: run tool calls in parallel (with timeout)
        T-->>A: results / errors
        A-->>U: stream "tool_result"
        A->>L: tool_result blocks
    end
    L-->>A: final answer
    A->>M: save the turn to conversation history
    A-->>U: stream "final"
```

Plain-language version:
1. **Context.** Load the session history and the 3 most relevant long-term memories for this user into the system prompt.
2. **Reason.** The LLM decides whether it can answer directly or needs tools.
3. **Act.** Every requested tool runs concurrently, each with a timeout. Errors come back to the model as results so it can adapt; they never crash the turn.
4. **Observe.** Tool results go back to the LLM, and the loop repeats.
5. **Answer.** When the LLM stops calling tools, the answer is streamed and saved. If the step budget runs out, the agent is forced to answer with what it has.

---

## 5. API

| Method | Path | Body / notes |
|---|---|---|
| POST | `/api/chat` | `{message, session_id, user_id}` → `{answer, events[]}` |
| POST | `/api/chat/stream` | Same body → SSE events: `thought`, `tool_call`, `tool_result`, `final`, `error` |
| DELETE | `/api/sessions/{id}` | Clear one conversation |
| GET | `/health` | Status, active provider/model, and loaded tools |

---

## 6. Adding a tool (about 10 lines)

```python
# app/tools/builtin.py, inside build_default_registry()
@reg.tool(
    "get_order_status",
    "Look up the status of a customer order by its ID.",
    {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
)
async def get_order_status(order_id: str, ctx: ToolContext):
    return await orders_api.fetch(order_id, customer=ctx.user_id)   # any sync/async code
```

The description matters: it is how the model decides when to use the tool. Write it the way you would explain the tool to a new teammate.

---

## 7. Roadmap to "advanced"

- **Real embeddings and vector DB.** Replace `embed()` in `vector_store.py` (Voyage / OpenAI / sentence-transformers) and the store (pgvector/Qdrant). Keep the interface the same.
- **Web search and browsing tools** for live information.
- **Planner → executor.** For long tasks, have the LLM write a step plan first, then run the loop per step.
- **Reflection.** Before finalising, ask the model to check its answer against the tool results.
- **Multi-agent.** A supervisor agent routes to specialist agents (research, coding, support). Each one is just an `Agent` with its own tools and prompt.
- **MCP.** Expose company systems as MCP servers and load their tools into the registry.
- **Human-in-the-loop.** Mark risky tools (send email, refund) `requires_approval` and pause the loop for a UI confirmation.
- **Guardrails.** Input moderation, PII redaction, allow-listed tools per user role.
- **Observability.** Log every event with a trace ID (OpenTelemetry / Langfuse), and track tokens, latency and tool error rates.
- **Evals.** Grow `tests/` into a regression set of real conversations and expected tool usage.
- **Persistence.** Redis for sessions; Postgres for users, memories and transcripts.
