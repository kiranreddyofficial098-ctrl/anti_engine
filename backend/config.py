"""Application configuration powered by pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # MongoDB
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "anti_engine"
    mongo_fallback_in_memory: bool = True

    # LLM (Gemini, Groq, or xAI Grok, with automatic local-analytical fallback)
    llm_provider: Literal["auto", "gemini", "grok", "groq", "local"] = "auto"
    gemini_api_key: str = ""
    google_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    xai_api_key: str = ""
    grok_api_key: str = ""
    grok_model: str = "grok-3-mini"
    grok_base_url: str = "https://api.x.ai/v1"

    # Server / Engine
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    max_plan_retries: int = 2
    auto_seed_on_startup: bool = True

    @property
    def resolved_gemini_key(self) -> str:
        return self.gemini_api_key or self.google_api_key

    @property
    def resolved_groq_key(self) -> str:
        if self.groq_api_key:
            return self.groq_api_key
        # Auto-detect Groq keys (gsk_...) accidentally placed in GROK_API_KEY / XAI_API_KEY
        candidate = self.grok_api_key or self.xai_api_key
        if candidate.startswith("gsk_"):
            return candidate
        return ""

    @property
    def resolved_grok_key(self) -> str:
        candidate = self.xai_api_key or self.grok_api_key
        if candidate.startswith("gsk_"):
            return ""
        return candidate

    @property
    def active_llm_provider(self) -> str:
        if self.llm_provider == "local":
            return "local"
        if self.llm_provider == "gemini":
            return "gemini" if self.resolved_gemini_key else "local"
        if self.llm_provider == "groq":
            return "groq" if self.resolved_groq_key else "local"
        if self.llm_provider == "grok":
            if self.resolved_grok_key:
                return "grok"
            if self.resolved_groq_key:
                return "groq"
            return "local"
        # Auto detection: Gemini first, then Groq, then xAI Grok, then local analytical engine
        if self.resolved_gemini_key:
            return "gemini"
        if self.resolved_groq_key:
            return "groq"
        if self.resolved_grok_key:
            return "grok"
        return "local"


@lru_cache
def get_settings() -> Settings:
    return Settings()
