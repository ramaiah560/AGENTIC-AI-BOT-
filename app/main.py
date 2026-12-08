"""FastAPI entrypoint: REST + Server-Sent-Events streaming + web UI."""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.agent.core import Agent
from app.agent.llm import AnthropicLLM, FallbackLLM, GeminiLLM, GroqLLM, LLMClient, OpenAICompatLLM
from app.config import Settings, has_key, settings
from app.memory.knowledge import KnowledgeBase
from app.memory.long_term import LongTermMemory
from app.memory.short_term import ConversationStore
from app.memory.vector_store import VectorStore
from app.tools.builtin import build_default_registry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")
STATIC = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    session_id: str = Field("default", max_length=128)
    user_id: str = Field("anonymous", max_length=128)


def build_llm(cfg: Settings) -> tuple[LLMClient, str, str]:
    provider = cfg.resolve_provider()
    model = cfg.resolve_model(provider)

    if provider == "groq":
        if not has_key(cfg.groq_api_key):
            raise RuntimeError("GROQ_API_KEY is not set")
        primary: LLMClient = GroqLLM(cfg.groq_api_key, model, cfg.max_tokens, base_url=cfg.groq_base_url)
        if has_key(cfg.gemini_api_key) and cfg.fallback_model:
            fallback = GeminiLLM(cfg.gemini_api_key, cfg.fallback_model, cfg.max_tokens)
            return FallbackLLM(primary, fallback, "groq", "gemini"), "groq+gemini", model
        return primary, "groq", model

    if provider == "gemini":
        if not has_key(cfg.gemini_api_key):
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set")
        return GeminiLLM(cfg.gemini_api_key, model, cfg.max_tokens), "gemini", model

    if provider == "openai":
        if not (has_key(cfg.openai_api_key) or cfg.openai_base_url):
            raise RuntimeError("OPENAI_API_KEY or OPENAI_BASE_URL is not set")
        return (
            OpenAICompatLLM(cfg.openai_api_key, model, cfg.max_tokens, base_url=cfg.openai_base_url or None),
            "openai",
            model,
        )

    if provider == "anthropic":
        if not has_key(cfg.anthropic_api_key):
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        return AnthropicLLM(cfg.anthropic_api_key, model, cfg.max_tokens), "anthropic", model

    raise RuntimeError(
        "No LLM API key configured. Set GROQ_API_KEY, GEMINI_API_KEY, OPENAI_BASE_URL, "
        "or ANTHROPIC_API_KEY in .env (copy .env.example to .env)."
    )


def build_agent(cfg: Settings = settings) -> Agent:
    llm, provider_label, model_label = build_llm(cfg)
    data = Path(cfg.data_dir)

    kb = KnowledgeBase(VectorStore(data / "index" / "knowledge.json"))
    n = kb.ingest_directory(data / "knowledge")
    log.info("knowledge base: %d chunks indexed", n)

    memory = LongTermMemory(VectorStore(data / "index" / "memory.json"))
    tools = build_default_registry(kb, memory)
    log.info("llm: %s (%s) | tools: %s", provider_label, model_label, tools.names())

    agent = Agent(
        llm=llm,
        tools=tools,
        conversations=ConversationStore(cfg.history_turns),
        memory=memory,
        max_steps=cfg.max_steps,
        tool_timeout_s=cfg.tool_timeout_s,
    )
    agent.provider_label = provider_label  # type: ignore[attr-defined]
    agent.model_label = model_label        # type: ignore[attr-defined]
    return agent


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent = build_agent()
    yield


app = FastAPI(title="Agentic AI Chatbot", version="1.0.0", lifespan=lifespan)


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """Run the agent to completion and return the answer plus every step it took."""
    return await app.state.agent.chat(req.session_id, req.message, req.user_id)


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    """Stream agent events (thought / tool_call / tool_result / final / error) as SSE."""
    agent: Agent = app.state.agent

    async def events():
        async for e in agent.run(req.session_id, req.message, req.user_id):
            yield f"event: {e.type}\ndata: {json.dumps(e.data, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.delete("/api/sessions/{session_id}")
async def reset_session(session_id: str):
    app.state.agent.conversations.clear(session_id)
    return {"ok": True}


@app.get("/health")
async def health():
    agent = app.state.agent
    return {
        "status": "ok",
        "provider": getattr(agent, "provider_label", "unknown"),
        "model": getattr(agent, "model_label", settings.model),
        "tools": agent.tools.names(),
    }


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")
