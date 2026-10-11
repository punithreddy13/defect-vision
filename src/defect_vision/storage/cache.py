"""Duplicate suppression. A camera sees the same scratch on many frames; the worker should get one alert.

claim(key, value, ttl) stores value under key unless the key is already held. It returns None when the
caller got the key (a new defect) or the value already stored (a repeat of an existing defect)."""

import threading
import time


class MemoryCache:
    """In-process version: fine for one API process, not shared between replicas."""

    def __init__(self):
        self._items: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()

    def claim(self, key: str, value: str, ttl_seconds: int) -> str | None:
        now = time.monotonic()  # monotonic: never jumps when the wall clock changes
        with self._lock:
            held = self._items.get(key)
            if held and held[0] > now:
                return held[1]
            self._items[key] = (now + ttl_seconds, value)
            return None


class RedisCache:
    """Shared version: every API replica sees the same keys, so duplicates are caught across replicas."""

    def __init__(self, url: str):
        import redis

        self._redis = redis.Redis.from_url(url, decode_responses=True)

    def claim(self, key: str, value: str, ttl_seconds: int) -> str | None:
        if self._redis.set(key, value, nx=True, ex=ttl_seconds):
            return None
        return self._redis.get(key) or value


def make_cache(redis_url: str | None):
    return RedisCache(redis_url) if redis_url else MemoryCache()
