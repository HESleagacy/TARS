"""
Phase 5 Configuration
=====================
Environment-based settings for the Groq Reasoning Layer.

Reads from environment variables (or .env file via python-dotenv).
All settings have sensible defaults for local development.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Phase 5 configuration loaded from environment variables."""

    # Redis connection URL (reuses shared Redis instance)
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    # Phase 4 Incident API base URL
    PHASE4_API_URL: str = os.getenv("PHASE4_API_URL", "http://localhost:8003")

    # Reasoning API server
    REASONING_API_HOST: str = os.getenv("REASONING_API_HOST", "127.0.0.1")
    REASONING_API_PORT: int = int(os.getenv("REASONING_API_PORT", "8004"))

    # Redis key prefix
    REDIS_KEY_PREFIX: str = "tars:mission"

    # HTTP client timeout for Phase 4 API calls (seconds)
    INCIDENT_CLIENT_TIMEOUT: float = float(
        os.getenv("INCIDENT_CLIENT_TIMEOUT", "30.0")
    )

    # Groq's OpenAI-compatible API; no Google SDK or agent runtime required.
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    GROQ_BASE_URL: str = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    GROQ_TEMPERATURE: float = float(os.getenv("GROQ_TEMPERATURE", "0.1"))
    GROQ_TIMEOUT_SECONDS: float = float(os.getenv("GROQ_TIMEOUT_SECONDS", "30"))
    GROQ_MAX_TOKENS: int = int(os.getenv("GROQ_MAX_TOKENS", "2048"))


settings = Settings()
