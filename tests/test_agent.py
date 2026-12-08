"""Tests run fully offline: a scripted FakeLLM replaces Claude."""
import asyncio

from app.agent.core import Agent
from app.agent.llm import LLMResponse
from app.memory.knowledge import KnowledgeBase, chunk_text
from app.memory.long_term import LongTermMemory
from app.memory.short_term import ConversationStore
from app.memory.vector_store import VectorStore
from app.tools.base import ToolContext
from app.tools.builtin import build_default_registry, calculate


class FakeLLM:
    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.calls = []

    async def complete(self, system, messages, tools, tool_choice=None):
        self.calls.append({"system": system, "messages": [dict(m) for m in messages], "tool_choice": tool_choice})
        return self.scripted.pop(0)


def text(t):
    return LLMResponse([{"type": "text", "text": t}], "end_turn")


def tool_use(name, inp, tid="t1", thought=None):
    content = [{"type": "text", "text": thought}] if thought else []
    content.append({"type": "tool_use", "id": tid, "name": name, "input": inp})
    return LLMResponse(content, "tool_use")


def make_agent(llm, max_steps=8):
    kb = KnowledgeBase(VectorStore())
    kb.add_document("faq.md", "Refund policy: annual plans can be refunded within 30 days.\n\nSupport hours are 9 to 18 IST.")
    mem = LongTermMemory(VectorStore())
    return Agent(llm, build_default_registry(kb, mem), ConversationStore(), mem, max_steps=max_steps), mem


def run(agent, msg, session="s1", user="u1"):
    return asyncio.run(agent.chat(session, msg, user))


def test_calculator_safe():
    assert calculate("2 + 3 * 4") == "14"
    assert calculate("sqrt(16) + pi") .startswith("7.14")
    for bad in ("__import__('os')", "open('x')", "2 ** 100000"):
        try:
            calculate(bad)
            assert False, bad
        except Exception:
            pass


def test_agent_uses_tool_then_answers():
    llm = FakeLLM([tool_use("calculator", {"expression": "12*7"}, thought="I'll compute it."), text("12 × 7 = 84")])
    agent, _ = make_agent(llm)
    out = run(agent, "what is 12*7?")
    types = [e["type"] for e in out["events"]]
    assert types == ["thought", "tool_call", "tool_result", "final"]
    assert out["answer"] == "12 × 7 = 84"
    # tool result was fed back to the model
    last_msg = llm.calls[1]["messages"][-1]
    assert last_msg["content"][0]["type"] == "tool_result" and last_msg["content"][0]["content"] == "84"


def test_knowledge_search_and_history():
    llm = FakeLLM([tool_use("search_knowledge_base", {"query": "refund policy"}), text("30 days."), text("You're welcome")])
    agent, _ = make_agent(llm)
    out = run(agent, "refund?")
    assert "faq.md" in out["events"][1]["data"]["output"]
    run(agent, "thanks")
    # second turn sees the first turn's visible history (no tool internals)
    msgs = llm.calls[2]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1]["content"] == "30 days."


def test_memory_tool_and_recall_into_prompt():
    llm = FakeLLM([tool_use("save_memory", {"fact": "User prefers answers in Hindi"}), text("Noted!"), text("ok")])
    agent, mem = make_agent(llm)
    run(agent, "Please always answer in Hindi")
    assert mem.recall("u1", "what language does the user prefer for answers") == ["User prefers answers in Hindi"]
    assert mem.recall("someone-else", "Hindi") == []
    run(agent, "which language do I prefer for answers?", session="s2")
    assert "Hindi" in llm.calls[2]["system"]


def test_unknown_tool_and_step_limit():
    llm = FakeLLM([tool_use("nope", {}), tool_use("nope", {}, tid="t2"), text("best effort")])
    agent, _ = make_agent(llm, max_steps=2)
    out = run(agent, "loop")
    assert out["events"][1]["data"]["is_error"] is True
    assert out["answer"] == "best effort"
    assert llm.calls[-1]["tool_choice"] == {"type": "none"}


def test_registry_ctx_injection():
    kb, mem = KnowledgeBase(VectorStore()), LongTermMemory(VectorStore())
    reg = build_default_registry(kb, mem)
    out, err = asyncio.run(reg.run("save_memory", {"fact": "likes cricket"}, ToolContext("u9", "s")))
    assert not err and mem.recall("u9", "cricket") == ["likes cricket"]


def test_chunking():
    chunks = chunk_text("\n\n".join(["para " + str(i) + " " + "x" * 300 for i in range(6)]), size=800)
    assert len(chunks) >= 2 and all(len(c) <= 1200 for c in chunks)


def test_openai_compat_llm_formatting_and_parsing():
    import json
    from types import SimpleNamespace
    from app.agent.llm import OpenAICompatLLM

    recorded = []

    class FakeCompletions:
        async def create(self, **kwargs):
            recorded.append(kwargs)
            tc = SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(name="calculator", arguments=json.dumps({"expression": "2+2"})),
            )
            msg = SimpleNamespace(content="Let me calculate.", tool_calls=[tc])
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    llm = OpenAICompatLLM(api_key="test", model="openai/gpt-oss-120b", client=fake_client)

    msgs = [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c0", "name": "calculator", "input": {"expression": "1+1"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c0", "content": "2", "is_error": False}, {"type": "text", "text": "Now do 2+2"}]},
    ]
    tools = [{"name": "calculator", "description": "calc", "input_schema": {"type": "object"}}]
    resp = asyncio.run(llm.complete("sys", msgs, tools, tool_choice={"type": "none"}))

    assert resp.text == "Let me calculate."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "calculator"
    assert resp.tool_calls[0].input == {"expression": "2+2"}
    assert recorded[0]["tool_choice"] == "none"
    roles = [m["role"] for m in recorded[0]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "user"]


def test_gemini_llm_step_formatting_and_parsing():
    from types import SimpleNamespace
    from app.agent.llm import GeminiLLM

    recorded = []

    class FakeStep:
        def __init__(self, stype, **kw):
            self.type = stype
            for k, v in kw.items():
                setattr(self, k, v)

        def model_dump(self, exclude_none=True):
            data = {"type": self.type}
            for k in ("id", "name", "arguments", "content", "signature"):
                if hasattr(self, k):
                    data[k] = getattr(self, k)
            return data

    class FakeInteractions:
        async def create(self, **kwargs):
            recorded.append(kwargs)
            return SimpleNamespace(
                status="requires_action",
                output_text=None,
                steps=[
                    FakeStep("thought", signature="sig123"),
                    FakeStep("function_call", id="fc_1", name="calculator", arguments={"expression": "6*7"}),
                ],
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(interactions=FakeInteractions()))
    llm = GeminiLLM(api_key="test", model="gemini-4-hydrogen", client=fake_client)
    tools = [{"name": "calculator", "description": "calc", "input_schema": {"type": "object"}}]

    resp1 = asyncio.run(llm.complete("sys", [{"role": "user", "content": "6*7?"}], tools))
    assert resp1.tool_calls[0].name == "calculator"
    assert resp1.tool_calls[0].input == {"expression": "6*7"}

    msgs2 = [
        {"role": "user", "content": "6*7?"},
        {"role": "assistant", "content": resp1.content},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "fc_1", "content": "42", "is_error": False}]},
    ]
    asyncio.run(llm.complete("sys", msgs2, tools, tool_choice={"type": "none"}))
    assert recorded[1]["generation_config"]["tool_choice"] == "none"
    assert [s["type"] for s in recorded[1]["input"]] == ["user_input", "thought", "function_call", "function_result"]


def test_fallback_llm():
    from app.agent.llm import FallbackLLM

    class BoomLLM:
        async def complete(self, system, messages, tools, tool_choice=None):
            raise RuntimeError("rate limit")

    fb = FallbackLLM(BoomLLM(), FakeLLM([text("ok from fallback")]), "groq", "gemini")
    resp = asyncio.run(fb.complete("sys", [{"role": "user", "content": "hi"}], []))
    assert resp.text == "ok from fallback"


def test_build_llm_providers():
    from app.config import Settings
    from app.main import build_llm
    from app.agent.llm import FallbackLLM, OpenAICompatLLM

    llm, label, model = build_llm(Settings(llm_provider="auto", groq_api_key="gsk_real", gemini_api_key="gem_real"))
    assert label == "groq+gemini"
    assert model == "openai/gpt-oss-120b"
    assert isinstance(llm, FallbackLLM)

    llm_local, label_local, _ = build_llm(
        Settings(
            llm_provider="auto",
            groq_api_key="",
            gemini_api_key="",
            openai_base_url="http://localhost:11434/v1",
        )
    )
    assert label_local == "openai"
    assert isinstance(llm_local, OpenAICompatLLM)

    try:
        build_llm(Settings(llm_provider="auto", groq_api_key="", gemini_api_key="", openai_api_key="", openai_base_url="", anthropic_api_key=""))
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


def test_vector_store_utf8_and_datetime_tz(tmp_path):
    store_path = tmp_path / "memory.json"
    store = VectorStore(store_path)
    hindi_fact = "मैं हिंदी में छोटे उत्तर पसंद करता हूँ — 12 × 7 = 84"
    store.upsert("m1", hindi_fact, {"user_id": "u1"})
    reloaded = VectorStore(store_path)
    hits = reloaded.search("हिंदी उत्तर", k=1, min_score=0.0, user_id="u1")
    assert hits and hits[0]["text"] == hindi_fact

    reg = build_default_registry(KnowledgeBase(VectorStore()), LongTermMemory(VectorStore()))
    out, err = asyncio.run(reg.run("current_datetime", {"timezone": "Asia/Kolkata"}))
    assert not err and ("IST" in out or "+" in out or "202" in out)
