"""Built-in tools. Each one is a plain function plus a JSON schema the LLM sees."""
from __future__ import annotations

import ast
import math
import operator
from datetime import datetime
from zoneinfo import ZoneInfo

from app.memory.knowledge import KnowledgeBase
from app.memory.long_term import LongTermMemory
from app.tools.base import ToolContext, ToolRegistry

# ---------- safe calculator (no eval) ----------
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCS = {n: getattr(math, n) for n in ("sqrt", "log", "log10", "exp", "sin", "cos", "tan", "floor", "ceil")}
_FUNCS.update(abs=abs, round=round)
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS and not node.keywords):
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")


def calculate(expression: str) -> str:
    if len(expression) > 300:
        raise ValueError("expression too long")
    return str(_eval(ast.parse(expression, mode="eval")))


def build_default_registry(kb: KnowledgeBase, memory: LongTermMemory) -> ToolRegistry:
    reg = ToolRegistry()

    reg.tool(
        "calculator",
        "Evaluate a math expression exactly. Supports + - * / // % **, parentheses, "
        "sqrt, log, log10, exp, sin, cos, tan, floor, ceil, abs, round, pi, e.",
        {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
    )(calculate)

    @reg.tool(
        "current_datetime",
        "Get the current date and time in an IANA timezone, e.g. 'Asia/Kolkata', 'UTC'.",
        {"type": "object", "properties": {"timezone": {"type": "string", "default": "UTC"}}},
    )
    def current_datetime(timezone: str = "UTC") -> str:
        return datetime.now(ZoneInfo(timezone)).strftime("%A, %Y-%m-%d %H:%M:%S %Z")

    @reg.tool(
        "search_knowledge_base",
        "Search the internal knowledge base (company docs, FAQs, policies). "
        "Use this before answering questions about the product or organisation.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer", "minimum": 1, "maximum": 8, "default": 4},
            },
            "required": ["query"],
        },
    )
    def search_knowledge_base(query: str, k: int = 4):
        hits = kb.search(query, k=k)
        if not hits:
            return "No relevant documents found."
        return [{"source": h["metadata"].get("source"), "score": round(h["score"], 3), "text": h["text"]} for h in hits]

    @reg.tool(
        "save_memory",
        "Save a durable fact or preference about the user for future conversations.",
        {"type": "object", "properties": {"fact": {"type": "string"}}, "required": ["fact"]},
    )
    def save_memory(fact: str, ctx: ToolContext) -> str:
        memory.save(ctx.user_id, fact)
        return "Saved."

    @reg.tool(
        "recall_memory",
        "Search what you remember about the user from past conversations.",
        {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    )
    def recall_memory(query: str, ctx: ToolContext):
        return memory.recall(ctx.user_id, query, k=5) or "Nothing remembered yet."

    # ---- add your own tools here: web search, SQL, CRM, email, ticketing, MCP... ----
    return reg
