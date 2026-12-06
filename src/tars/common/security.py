"""Authentication, internal HTTP headers, and credential-safe diagnostics."""

from __future__ import annotations

import hmac
import logging
import os
import re
import traceback
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request
from starlette.responses import JSONResponse
from starlette.responses import Response


def redact_secrets(value: str) -> str:
    """Redact configured secrets, URL userinfo, and common credential formats."""
    for name, secret in os.environ.items():
        if any(word in name.upper() for word in ("KEY", "PASSWORD", "TOKEN", "SECRET")):
            if len(secret) >= 4:
                value = value.replace(secret, "[REDACTED]")
    value = re.sub(r"([a-z][a-z0-9+.-]*://)[^/\s@]+@", r"\1[REDACTED]@", value, flags=re.I)
    value = re.sub(r"(?i)\b(Bearer|Basic)\s+\S+", r"\1 [REDACTED]", value)
    value = re.sub(
        r"""(?i)(["']?(?:api[_-]?key|password|secret|token|authorization|credential)["']?\s*[:=]\s*)(?:"[^"]*"|'[^']*'|[^\s,;}]+)""",
        r"\1[REDACTED]", value,
    )
    return value


class RedactingFilter(logging.Filter):
    """Sanitize formatted messages and exception text before handler output."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_secrets(record.getMessage())
        record.args = ()
        if record.exc_info:
            record.exc_text = redact_secrets("".join(traceback.format_exception(*record.exc_info)))
            record.exc_info = None
        return True


def internal_headers() -> dict[str, str]:
    """Authenticate inter-service requests with the deployment's API key."""
    key = os.getenv("TARS_API_KEY", "")
    return {"X-API-Key": key} if key else {}


def secure_app(app: FastAPI) -> None:
    """Fail closed for APIs unless authentication is explicitly disabled locally."""
    for handler in logging.getLogger().handlers:
        if not any(isinstance(item, RedactingFilter) for item in handler.filters):
            handler.addFilter(RedactingFilter())

    @app.middleware("http")
    async def authenticate(
        request: Request, call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        required = os.getenv("TARS_REQUIRE_AUTH", "true").lower() not in ("false", "0", "no")
        if required and request.url.path != "/health":
            key = os.getenv("TARS_API_KEY", "")
            if not key:
                return JSONResponse({"detail": "API authentication is not configured"}, status_code=503)
            supplied = request.headers.get("X-API-Key", "")
            if not hmac.compare_digest(supplied.encode(), key.encode()):
                return JSONResponse({"detail": "Invalid API key"}, status_code=401)
        return await call_next(request)
