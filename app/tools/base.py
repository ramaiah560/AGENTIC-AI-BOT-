"""Tool registry. Add a tool = write a function + register it with a JSON schema."""
from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ToolContext:
    """Per-request context passed to tools that declare a `ctx` parameter."""
    user_id: str
    session_id: str


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    func: Callable[..., Any]

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def tool(self, name: str, description: str, input_schema: dict[str, Any]):
        """Decorator: @registry.tool("name", "desc", {...json schema...})"""
        def deco(func):
            self.register(Tool(name, description, input_schema, func))
            return func
        return deco

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self._tools.values()]

    async def run(self, name: str, args: dict[str, Any], ctx: ToolContext | None = None) -> tuple[str, bool]:
        """Execute a tool. Returns (output_text, is_error). Never raises."""
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: unknown tool '{name}'. Available: {', '.join(self._tools)}", True
        try:
            kwargs = dict(args)
            if "ctx" in inspect.signature(tool.func).parameters:
                kwargs["ctx"] = ctx
            result = tool.func(**kwargs)
            if inspect.isawaitable(result):
                result = await result
            if not isinstance(result, str):
                result = json.dumps(result, default=str, ensure_ascii=False)
            return result, False
        except Exception as exc:
            return f"Error: {type(exc).__name__}: {exc}", True
