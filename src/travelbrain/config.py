"""Application configuration and pluggable LLM loader."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
    max_revisions: int = int(os.getenv("MAX_REVISIONS", "2"))
    http_timeout_seconds: float = float(os.getenv("HTTP_TIMEOUT_SECONDS", "10"))


def get_settings() -> Settings:
    """Read current environment settings."""
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
        max_revisions=int(os.getenv("MAX_REVISIONS", "2")),
        http_timeout_seconds=float(os.getenv("HTTP_TIMEOUT_SECONDS", "10")),
    )


def get_llm(settings: Settings | None = None, temperature: float | None = None):
    """Instantiate the configured free-tier chat model (Gemini or Groq)."""
    cfg = settings or get_settings()

    if cfg.llm_provider == "gemini":
        if not cfg.gemini_api_key or cfg.gemini_api_key == "your_gemini_api_key_here":
            raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs = {
            "model": cfg.gemini_model,
            "google_api_key": cfg.gemini_api_key,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        return ChatGoogleGenerativeAI(**kwargs)

    if cfg.llm_provider == "groq":
        if not cfg.groq_api_key or cfg.groq_api_key == "your_groq_api_key_here":
            raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=cfg.groq_model,
            groq_api_key=cfg.groq_api_key,
            temperature=0.2 if temperature is None else temperature,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {cfg.llm_provider!r}. Use 'gemini' or 'groq'.")
