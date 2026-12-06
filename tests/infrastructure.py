"""Service-test connection settings, isolated from operational Redis databases."""

import os
import socket
from urllib.parse import urlsplit

REDIS_TEST_URL = os.getenv("TEST_REDIS_URL", "redis://localhost:6379/15")
_redis = urlsplit(REDIS_TEST_URL)
if _redis.path != "/15":
    raise ValueError("Service tests require a dedicated Redis DB 15")


def redis_available() -> bool:
    try:
        with socket.create_connection((_redis.hostname or "localhost", _redis.port or 6379), timeout=2):
            return True
    except OSError:
        return False
