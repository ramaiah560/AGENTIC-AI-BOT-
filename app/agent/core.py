"""The agent loop: Reason -> Act (tools) -> Observe -> repeat -> Answer.

`Agent.run()` is an async generator that yields AgentEvents so the API can stream
the agent's progress (thoughts, tool calls, tool results, final answer) live.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict, dataclass, field
from typing import Any, AsyncIterator

from app.agent.llm import LLMClient
from app.agent.prompts import build_system_prompt
from app.memory.long_term import LongTermMemory
from app.memory.short_term import ConversationStore
from app.tools.base import ToolContext, ToolRegistry

log = logging.getLogger("agent")


@dataclass
class AgentEvent:
    type: str  # "thought" | "tool_call" | "tool_result" | "final" | "error"
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        conversations: ConversationStore,
        memory: LongTermMemory | None = None,
        max_steps: int = 8,
        tool_timeout_s: float = 20.0,
    ):
        self.llm = llm
        self.tools = tools
        self.conversations = conversations
        self.memory = memory
        self.max_steps = max_steps
        self.tool_timeout_s = tool_timeout_s

    async def run(
        self, session_id: str, user_message: str, user_id: str = "anonymous"
    ) -> AsyncIterator[AgentEvent]:
        try:
            async for event in self._run(session_id, user_message, user_id):
                yield event
        except Exception as exc:  # never let one bad turn kill the stream
            log.exception("agent run failed")
            yield AgentEvent("error", {"message": f"{type(exc).__name__}: {exc}"})

    async def _run(self, session_id, user_message, user_id):
        ctx = ToolContext(user_id=user_id, session_id=session_id)

        # 1. Build context: long-term memories + short-term history + new message
        memories = self.memory.recall(user_id, user_message, k=3) if self.memory else []
        system = build_system_prompt(memories)
        messages: list[dict[str, Any]] = self.conversations.get(session_id) + [
            {"role": "user", "content": user_message}
        ]
        tool_specs = self.tools.specs()

        # 2. Agent loop
        for step in range(1, self.max_steps + 1):
            resp = await self.llm.complete(system, messages, tool_specs)
            calls = resp.tool_calls

            if not calls:  # model is done -> final answer
                yield self._finish(session_id, user_message, resp.text, step)
                return

            if resp.text:
                yield AgentEvent("thought", {"text": resp.text, "step": step})

            messages.append({"role": "assistant", "content": resp.content})
            for c in calls:
                yield AgentEvent("tool_call", {"id": c.id, "name": c.name, "input": c.input, "step": step})

            # 3. Act: run independent tool calls concurrently, each with a timeout
            results = await asyncio.gather(*(self._run_tool(c.name, c.input, ctx) for c in calls))

            tool_results = []
            for c, (output, is_error) in zip(calls, results):
                yield AgentEvent(
                    "tool_result",
                    {"id": c.id, "name": c.name, "output": output[:2000], "is_error": is_error, "step": step},
                )
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": c.id, "content": output, "is_error": is_error}
                )
            # 4. Observe: feed results back to the model
            messages.append({"role": "user", "content": tool_results})

        # 3b. Step budget exhausted -> force a final answer without more tool use
        if messages and isinstance(messages[-1]["content"], list):
            messages[-1]["content"].append(
                {"type": "text", "text": "Step limit reached. Give your best final answer now using what you have."}
            )
        else:
            messages.append(
                {"role": "user", "content": "Step limit reached. Give your best final answer now using what you have."}
            )
        resp = await self.llm.complete(system, messages, tool_specs, tool_choice={"type": "none"})
        yield self._finish(session_id, user_message, resp.text, self.max_steps)

    async def _run_tool(self, name: str, args: dict, ctx: ToolContext) -> tuple[str, bool]:
        try:
            return await asyncio.wait_for(self.tools.run(name, args, ctx), timeout=self.tool_timeout_s)
        except asyncio.TimeoutError:
            return f"Error: tool '{name}' timed out after {self.tool_timeout_s}s", True

    def _finish(self, session_id, user_message, text, steps) -> AgentEvent:
        text = text or "(no answer)"
        # Short-term memory stores only the visible turns, so history never has
        # dangling tool_use/tool_result pairs when it's trimmed.
        self.conversations.append(session_id, user_message, text)
        return AgentEvent("final", {"text": text, "steps": steps})

    async def chat(self, session_id: str, message: str, user_id: str = "anonymous") -> dict:
        """Non-streaming convenience wrapper."""
        events = [e async for e in self.run(session_id, message, user_id)]
        final = next((e for e in reversed(events) if e.type in ("final", "error")), None)
        answer = (final.data.get("text") or final.data.get("message", "")) if final else ""
        return {"answer": answer, "events": [e.to_dict() for e in events]}
