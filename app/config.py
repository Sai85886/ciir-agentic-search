import logging
from pathlib import Path

from dotenv import load_dotenv
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Anchored paths to the repo root so `.env` still loads when uvicorn starts from another cwd.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_PATH = _PROJECT_ROOT / ".env"
load_dotenv(_ENV_PATH, override=False)

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ENV_PATH,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    brave_api_key: str | None = None
    serpapi_key: str | None = None

    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    # Sent when using OpenRouter (referer/title per their docs).
    openrouter_http_referer: str | None = None
    openrouter_x_title: str = "CIIR Agentic Search"

    @field_validator("brave_api_key", "serpapi_key", "openai_api_key", mode="before")
    @classmethod
    def strip_blank(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("openai_api_key", mode="after")
    @classmethod
    def strip_openai_key_quotes(cls, v: object) -> object:
        if v is None:
            return None
        if not isinstance(v, str):
            return v
        s = v.strip()
        if len(s) >= 2 and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")):
            return s[1:-1].strip() or None
        return s

    @model_validator(mode="after")
    def ollama_placeholder_api_key(self) -> "Settings":
        # Injected a placeholder key for Ollama; the API ignores it but the client expects a bearer token.
        if self.openai_api_key:
            return self
        base = (self.openai_base_url or "").lower()
        if "11434" in base or "ollama" in base:
            object.__setattr__(self, "openai_api_key", "ollama")
        return self

    max_search_results: int = 10
    max_scrape_urls: int = 8
    scrape_timeout_sec: float = 12.0
    max_chars_per_page: int = 6000
    # Defaults kept conservative after Groq-tier APIs rejected oversized prompts.
    max_llm_chars_per_source: int = 3000
    max_llm_total_chars: int = 14000
    # Long default for slow Ollama runs; override with LLM_TIMEOUT_SEC in `.env` if needed.
    llm_timeout_sec: float = 300.0


settings = Settings()

# Surfaced in errors so the loaded `.env` path is obvious.
ENV_FILE_PATH = _ENV_PATH

if not settings.openai_api_key:
    logger.warning(
        "OPENAI_API_KEY is not set. Add it to %s (or export it in the shell) and restart the server.",
        _ENV_PATH,
    )
