import time

from defect_vision.storage.cache import MemoryCache


def test_first_claim_wins_until_it_expires():
    cache = MemoryCache()
    assert cache.claim("k", "first", ttl_seconds=1) is None
    assert cache.claim("k", "second", ttl_seconds=1) == "first"
    cache._items["k"] = (time.monotonic() - 1, "first")  # expire it
    assert cache.claim("k", "third", ttl_seconds=1) is None
