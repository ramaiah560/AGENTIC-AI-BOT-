"""Central configuration, loaded from environment variables / .env."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv(override=False)

_PLACEHOLDERS = {"", "your-key-here", "gsk-...", "AIza...", "sk-...", "sk-ant-..."}


def has_key(value: str | None) -> bool:
    val = (value or "").strip()
    return bool(val) and val not in _PLACEHOLDERS


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
    groq_base_url: str = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip()
    gemini_api_key: str = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")).strip()
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "").strip()
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "").strip()

    model: str = os.getenv("AGENT_MODEL", "").strip()
    fallback_model: str = os.getenv("AGENT_FALLBACK_MODEL", "gemini-4-hydrogen").strip()
    max_tokens: int = int(os.getenv("AGENT_MAX_TOKENS", "2048"))
    max_steps: int = int(os.getenv("AGENT_MAX_STEPS", "8"))          # agent loop iterations per turn
    tool_timeout_s: float = float(os.getenv("AGENT_TOOL_TIMEOUT", "20"))
    history_turns: int = int(os.getenv("AGENT_HISTORY_TURNS", "20"))  # short-term memory window
    data_dir: str = os.getenv("DATA_DIR", "data")
    port: int = int(os.getenv("PORT", "8000"))

    def resolve_provider(self) -> str:
        if self.llm_provider and self.llm_provider != "auto":
            return self.llm_provider
        if has_key(self.groq_api_key):
            return "groq"
        if has_key(self.gemini_api_key):
            return "gemini"
        if has_key(self.openai_api_key) or self.openai_base_url:
            return "openai"
        if has_key(self.anthropic_api_key):
            return "anthropic"
        return ""

    def resolve_model(self, provider: str) -> str:
        if self.model:
            return self.model
        return {
            "groq": "openai/gpt-oss-120b",
            "gemini": "gemini-4-hydrogen",
            "openai": "gpt-4o-mini",
            "anthropic": "claude-sonnet-5-5",
        }.get(provider, "openai/gpt-oss-120b")


settings = Settings()
