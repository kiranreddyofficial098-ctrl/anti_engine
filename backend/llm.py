"""Multi-provider LangChain LLM factory (Google Gemini, xAI Grok, or Local Analytical mode)."""

from __future__ import annotations

import logging
from typing import Any

from backend.config import get_settings

logger = logging.getLogger(__name__)


def _build_provider_model(provider: str, temperature: float) -> tuple[Any | None, str | None]:
    settings = get_settings()
    try:
        if provider == "gemini" and settings.resolved_gemini_key:
            from langchain_google_genai import ChatGoogleGenerativeAI

            model = ChatGoogleGenerativeAI(
                model=settings.gemini_model,
                google_api_key=settings.resolved_gemini_key,
                temperature=temperature,
                timeout=30,
                max_retries=1,
            )
            return model, f"gemini:{settings.gemini_model}"

        if provider == "groq" and settings.resolved_groq_key:
            from langchain_openai import ChatOpenAI

            model = ChatOpenAI(
                model=settings.groq_model,
                api_key=settings.resolved_groq_key,
                base_url=settings.groq_base_url,
                temperature=temperature,
                timeout=30,
                max_retries=1,
            )
            return model, f"groq:{settings.groq_model}"

        if provider == "grok" and settings.resolved_grok_key:
            from langchain_openai import ChatOpenAI

            model = ChatOpenAI(
                model=settings.grok_model,
                api_key=settings.resolved_grok_key,
                base_url=settings.grok_base_url,
                temperature=temperature,
                timeout=30,
                max_retries=1,
            )
            return model, f"grok:{settings.grok_model}"
    except Exception as exc:
        logger.warning("Failed to initialize %s LLM (%s).", provider, exc)
    return None, None


def get_llm_candidates(temperature: float = 0.1) -> list[tuple[Any, str]]:
    """Return ordered (ChatModel, label) candidates for automatic provider fallback.

    In `auto` mode, tries Gemini -> Groq -> xAI Grok for all configured keys.
    """
    settings = get_settings()
    if settings.llm_provider == "local":
        return []

    if settings.llm_provider == "gemini":
        order = ["gemini"]
    elif settings.llm_provider == "groq":
        order = ["groq"]
    elif settings.llm_provider == "grok":
        order = ["grok", "groq"]
    else:
        order = ["gemini", "groq", "grok"]

    candidates: list[tuple[Any, str]] = []
    for p in order:
        model, label = _build_provider_model(p, temperature)
        if model is not None and label is not None:
            candidates.append((model, label))
    return candidates


def get_llm(temperature: float = 0.1) -> tuple[Any | None, str]:
    """Return (ChatModel | None, provider_label) for the primary configured provider."""
    candidates = get_llm_candidates(temperature=temperature)
    if candidates:
        return candidates[0]
    return None, "local-analytical"


def get_llm_status() -> dict[str, Any]:
    settings = get_settings()
    provider = settings.active_llm_provider
    model_name = {
        "gemini": settings.gemini_model,
        "groq": settings.groq_model,
        "grok": settings.grok_model,
        "local": "deterministic-engine",
    }.get(provider, "deterministic-engine")
    return {
        "provider": provider,
        "model": model_name,
        "configured_keys": {
            "gemini": bool(settings.resolved_gemini_key),
            "groq": bool(settings.resolved_groq_key),
            "grok": bool(settings.resolved_grok_key),
        },
        "label": f"{provider}:{model_name}" if provider != "local" else "local-analytical",
    }
