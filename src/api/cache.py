"""
Optional Redis caching layer.

Gracefully degrades: if Redis is unavailable, cache_get/cache_set are no-ops
and the API continues to work without caching.
"""

import hashlib
import json
from typing import Any, Optional

from loguru import logger

try:
    import redis as redis_lib
    _REDIS_AVAILABLE = True
except ImportError:
    _REDIS_AVAILABLE = False

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import REDIS_HOST, REDIS_PORT

_client: Optional[Any] = None


def get_redis():
    """Return a connected Redis client or None if unavailable."""
    global _client
    if _client is not None:
        return _client
    if not _REDIS_AVAILABLE:
        return None
    try:
        c = redis_lib.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True, socket_connect_timeout=1)
        c.ping()
        _client = c
        logger.info(f"Redis connected at {REDIS_HOST}:{REDIS_PORT}")
        return _client
    except Exception as e:
        logger.warning(f"Redis unavailable ({e}) — caching disabled")
        return None


def make_key(prefix: str, data: dict) -> str:
    payload = json.dumps(data, sort_keys=True)
    digest = hashlib.md5(payload.encode()).hexdigest()
    return f"{prefix}:{digest}"


def cache_get(client, key: str) -> Optional[dict]:
    if client is None:
        return None
    try:
        val = client.get(key)
        return json.loads(val) if val else None
    except Exception:
        return None


def cache_set(client, key: str, value: dict, ttl_seconds: int = 300) -> None:
    if client is None:
        return
    try:
        client.setex(key, ttl_seconds, json.dumps(value))
    except Exception:
        pass
