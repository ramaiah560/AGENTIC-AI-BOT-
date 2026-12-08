"""LLM abstraction layer.

The agent only depends on the `LLMClient` protocol, so open-source/free-tier
providers (Groq, Google Gemini, OpenAI-compatible/Ollama) and Anthropic Claude
are all interchangeable without touching the agent loop.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

log = logging.getLogger("agent.llm")


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class LLMResponse:
    # Assistant content blocks in canonical format:
    #   {"type": "text", "text": ...} | {"type": "tool_use", "id", "name", "input"}
    content: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str | None = None

    @property
    def text(self) -> str:
        return "\n".join(b["text"] for b in self.content if b.get("type") == "text").strip()

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [
            ToolCall(id=b["id"], name=b["name"], input=b.get("input") or {})
            for b in self.content
            if b.get("type") == "tool_use"
        ]


class LLMClient(Protocol):
    async def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: dict[str, Any] | None = None,
    ) -> LLMResponse: ...


def _parse_json_args(raw: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"_raw_arguments": raw}


def _to_openai_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue

        if role == "assistant":
            texts = [b["text"] for b in content if b.get("type") == "text" and b.get("text")]
            tool_calls = [
                {
                    "id": b["id"],
                    "type": "function",
                    "function": {
                        "name": b["name"],
                        "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False),
                    },
                }
                for b in content
                if b.get("type") == "tool_use"
            ]
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(texts) if texts else (None if tool_calls else ""),
            }
            if tool_calls:
                entry["tool_calls"] = tool_calls
            out.append(entry)
        elif role == "user":
            texts = []
            for b in content:
                btype = b.get("type")
                if btype == "tool_result":
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": b["tool_use_id"],
                            "content": str(b.get("content", "")),
                        }
                    )
                elif btype == "text" and b.get("text"):
                    texts.append(b["text"])
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
    return out


def _to_openai_tool_choice(tool_choice: dict[str, Any] | None) -> Any:
    if not tool_choice:
        return "auto"
    kind = tool_choice.get("type")
    if kind == "none":
        return "none"
    if kind == "any":
        return "required"
    if kind == "tool" and tool_choice.get("name"):
        return {"type": "function", "function": {"name": tool_choice["name"]}}
    return "auto"


def _to_gemini_steps(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    call_names: dict[str, str] = {}
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if isinstance(content, str):
            step_type = "user_input" if role == "user" else "model_output"
            steps.append({"type": step_type, "content": [{"type": "text", "text": content}]})
            continue

        if role == "assistant":
            for b in content:
                if b.get("type") == "tool_use":
                    call_names[b["id"]] = b["name"]
            raw = next((b.get("steps") for b in content if b.get("type") == "_gemini_steps"), None)
            if raw is not None:
                steps.extend(raw)
                continue
            texts = [{"type": "text", "text": b["text"]} for b in content if b.get("type") == "text" and b.get("text")]
            if texts:
                steps.append({"type": "model_output", "content": texts})
            for b in content:
                if b.get("type") == "tool_use":
                    steps.append(
                        {
                            "type": "function_call",
                            "id": b["id"],
                            "name": b["name"],
                            "arguments": b.get("input") or {},
                        }
                    )
        elif role == "user":
            texts = []
            for b in content:
                btype = b.get("type")
                if btype == "tool_result":
                    call_id = b["tool_use_id"]
                    steps.append(
                        {
                            "type": "function_result",
                            "name": call_names.get(call_id, ""),
                            "call_id": call_id,
                            "result": [{"type": "text", "text": str(b.get("content", ""))}],
                        }
                    )
                elif btype == "text" and b.get("text"):
                    texts.append({"type": "text", "text": b["text"]})
            if texts:
                steps.append({"type": "user_input", "content": texts})
    return steps


class OpenAICompatLLM:
    """OpenAI-compatible chat completions client (Groq, OpenRouter, Ollama, vLLM, OpenAI)."""

    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int = 2048,
        base_url: str | None = None,
        client: Any = None,
    ):
        if client is None:
            from openai import AsyncOpenAI

            kwargs: dict[str, Any] = {
                "api_key": api_key or "not-required",
                "timeout": 30.0,
                "max_retries": 1,
            }
            if base_url:
                kwargs["base_url"] = base_url
            client = AsyncOpenAI(**kwargs)
        self.client = client
        self.model = model
        self.max_tokens = max_tokens

    async def complete(self, system, messages, tools, tool_choice=None) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": _to_openai_messages(system, messages),
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["input_schema"],
                    },
                }
                for t in tools
            ]
            kwargs["tool_choice"] = _to_openai_tool_choice(tool_choice)

        resp = await self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message

        content: list[dict[str, Any]] = []
        if getattr(msg, "content", None):
            content.append({"type": "text", "text": msg.content})
        for tc in getattr(msg, "tool_calls", None) or []:
            content.append(
                {
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.function.name,
                    "input": _parse_json_args(tc.function.arguments),
                }
            )
        return LLMResponse(content=content, stop_reason=choice.finish_reason)


class GroqLLM(OpenAICompatLLM):
    """Open-source models hosted on Groq (free tier compatible)."""

    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-oss-120b",
        max_tokens: int = 2048,
        base_url: str = "https://api.groq.com/openai/v1",
        client: Any = None,
    ):
        super().__init__(
            api_key=api_key,
            model=model,
            max_tokens=max_tokens,
            base_url=base_url,
            client=client,
        )


class GeminiLLM:
    """Google Gemini via the official google-genai Interactions API."""

    def __init__(self, api_key: str, model: str = "gemini-4-hydrogen", max_tokens: int = 2048, client: Any = None):
        if client is None:
            from google import genai

            client = genai.Client(api_key=api_key)
        self.client = client
        self.model = model
        self.max_tokens = max_tokens

    async def complete(self, system, messages, tools, tool_choice=None) -> LLMResponse:
        gen_cfg: dict[str, Any] = {"max_output_tokens": self.max_tokens}
        if tools and tool_choice:
            kind = tool_choice.get("type")
            if kind in ("none", "auto", "any", "validated"):
                gen_cfg["tool_choice"] = kind
            elif kind == "tool" and tool_choice.get("name"):
                gen_cfg["tool_choice"] = {"allowed_tools": {"mode": "any", "tools": [tool_choice["name"]]}}

        kwargs: dict[str, Any] = {
            "model": self.model,
            "store": False,
            "system_instruction": system,
            "input": _to_gemini_steps(messages),
            "generation_config": gen_cfg,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                }
                for t in tools
            ]

        interaction = await self.client.aio.interactions.create(**kwargs)
        content: list[dict[str, Any]] = []
        raw_steps: list[dict[str, Any]] = []
        has_tool_call = False

        for step in getattr(interaction, "steps", None) or []:
            if hasattr(step, "model_dump"):
                raw_steps.append(step.model_dump(exclude_none=True))
            stype = getattr(step, "type", None)
            if stype == "model_output":
                for item in getattr(step, "content", None) or []:
                    if getattr(item, "type", None) == "text" and getattr(item, "text", None):
                        content.append({"type": "text", "text": item.text})
            elif stype == "function_call":
                has_tool_call = True
                content.append(
                    {
                        "type": "tool_use",
                        "id": step.id,
                        "name": step.name,
                        "input": dict(getattr(step, "arguments", None) or {}),
                    }
                )

        if not any(b.get("type") == "text" for b in content):
            out_text = getattr(interaction, "output_text", None)
            if out_text:
                content.insert(0, {"type": "text", "text": out_text})

        if has_tool_call and raw_steps:
            content.append({"type": "_gemini_steps", "steps": raw_steps})

        return LLMResponse(content=content, stop_reason=getattr(interaction, "status", None))


class FallbackLLM:
    """Wrap a primary LLM and fall back to a secondary LLM if the primary call fails."""

    def __init__(
        self,
        primary: LLMClient,
        fallback: LLMClient,
        primary_name: str = "primary",
        fallback_name: str = "fallback",
    ):
        self.primary = primary
        self.fallback = fallback
        self.primary_name = primary_name
        self.fallback_name = fallback_name

    async def complete(self, system, messages, tools, tool_choice=None) -> LLMResponse:
        try:
            return await self.primary.complete(system, messages, tools, tool_choice=tool_choice)
        except Exception as exc:
            log.warning("%s LLM failed (%s: %s); falling back to %s", self.primary_name, type(exc).__name__, exc, self.fallback_name)
            return await self.fallback.complete(system, messages, tools, tool_choice=tool_choice)


class AnthropicLLM:
    """Claude via the official Anthropic SDK, with native tool use."""

    def __init__(self, api_key: str, model: str, max_tokens: int = 2048):
        from anthropic import AsyncAnthropic

        self.client = AsyncAnthropic(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens

    async def complete(self, system, messages, tools, tool_choice=None) -> LLMResponse:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=messages,
        )
        if tools:
            kwargs["tools"] = tools
            if tool_choice:
                kwargs["tool_choice"] = tool_choice

        resp = await self.client.messages.create(**kwargs)

        content: list[dict[str, Any]] = []
        for block in resp.content:
            if block.type == "text":
                content.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                content.append(
                    {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
                )
        return LLMResponse(content=content, stop_reason=resp.stop_reason)
