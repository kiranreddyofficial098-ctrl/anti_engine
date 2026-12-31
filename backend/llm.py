"""Multi-provider LangChain LLM factory (Google Gemini, xAI Grok, or Local Analytical mode)."""

from __future__ import annotations

import logging
from typing import Any

from backend.config import get_settings

logger = logging.getLogger(__name__)


def get_llm(temperature: float = 0.1) -> tuple[Any | None, str]:
    """Return (ChatModel | None, provider_label).

    Supports:
    - Google Gemini via `langchain-google-genai`
    - xAI Grok via `https://api.x.ai/v1` (OpenAI-compatible client adapter)
    - Deterministic `local-analytical` mode when no external API key is configured
    """
    settings = get_settings()
    provider = settings.active_llm_provider

    try:
        if provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI

            model = ChatGoogleGenerativeAI(
                model=settings.gemini_model,
                google_api_key=settings.resolved_gemini_key,
                temperature=temperature,
                timeout=12,
                max_retries=1,
            )
            return model, f"gemini:{settings.gemini_model}"

        if provider == "grok":
            from langchain_openai import ChatOpenAI

            model = ChatOpenAI(
                model=settings.grok_model,
                api_key=settings.resolved_grok_key,
                base_url=settings.grok_base_url,
                temperature=temperature,
                timeout=12,
                max_retries=1,
            )
            return model, f"grok:{settings.grok_model}"
    except Exception as exc:
        logger.warning("Failed to initialize %s LLM (%s). Using local-analytical mode.", provider, exc)

    return None, "local-analytical"


def get_llm_status() -> dict[str, Any]:
    settings = get_settings()
    provider = settings.active_llm_provider
    model_name = {
        "gemini": settings.gemini_model,
        "grok": settings.grok_model,
        "local": "deterministic-engine",
    }.get(provider, "deterministic-engine")
    return {
        "provider": provider,
        "model": model_name,
        "configured_keys": {
            "gemini": bool(settings.resolved_gemini_key),
            "grok": bool(settings.resolved_grok_key),
        },
        "label": f"{provider}:{model_name}" if provider != "local" else "local-analytical",
    }
