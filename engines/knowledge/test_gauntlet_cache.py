"""Tests for GauntletProblemCache (TTL/LRU/SHA256, memory + Redis-if-present)."""
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)
import time


from engines.knowledge.c2c_cache_manager import (
    problem_hash,
    GauntletProblemCache,
    get_gauntlet_cache,
    reset_gauntlet_cache,
)


def test_problem_hash_stable_and_order_insensitive():
    a = {"prompt": "solve x", "params": {"b": 1, "a": 2}}
    b = {"params": {"a": 2, "b": 1}, "prompt": "solve x"}
    assert problem_hash(a) == problem_hash(b)
    assert len(problem_hash(a)) == 64
    assert problem_hash(a) != problem_hash({"prompt": "other"})


def test_set_get_roundtrip():
    c = GauntletProblemCache(max_size=10, default_ttl=60, backend="memory")
    assert c.backend_name == "memory"
    assert c.set({"q": 1}, {"score": 0.9}, gauntlet_id="g1") is True
    assert c.get({"q": 1}, gauntlet_id="g1") == {"score": 0.9}
    assert c.get({"q": 2}, gauntlet_id="g1") is None


def test_ttl_expiry():
    c = GauntletProblemCache(max_size=10, default_ttl=0.05, backend="memory")
    c.set({"q": 1}, "v")
    time.sleep(0.08)
    assert c.get({"q": 1}) is None


def test_lru_eviction():
    c = GauntletProblemCache(max_size=2, default_ttl=60, backend="memory")
    c.set({"q": 1}, "a")
    c.set({"q": 2}, "b")
    c.set({"q": 3}, "c")
    assert c.get({"q": 1}) is None
    assert c.get({"q": 3}) == "c"


def test_invalidate_and_stats():
    c = GauntletProblemCache(max_size=10, backend="memory")
    c.set({"q": 1}, "v")
    assert c.invalidate({"q": 1}) is True
    assert c.get({"q": 1}) is None
    stats = c.get_stats()
    assert stats["backend"] == "memory"
    assert "redis" in stats


def test_shared_singleton():
    reset_gauntlet_cache()
    c1 = get_gauntlet_cache(backend="memory")
    c2 = get_gauntlet_cache()
    assert c1 is c2
    reset_gauntlet_cache()

