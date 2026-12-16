"""Top-level cache manager: thread-safe TTL/LRU in-memory cache + optional Redis.

Backed by the design of engines/knowledge/c2c_cache_manager.py (CacheEntry,
stats, TTL expiry, persistence) but dependency-free by default.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    from constants import DEFAULT_CACHE_MAX_SIZE, DEFAULT_CACHE_TTL_SECONDS
except ImportError:  # pragma: no cover - direct script use
    from .constants import DEFAULT_CACHE_MAX_SIZE, DEFAULT_CACHE_TTL_SECONDS  # type: ignore

try:
    from exceptions import CacheError
except ImportError:  # pragma: no cover
    try:
        from .exceptions import CacheError  # type: ignore
    except ImportError:
        class CacheError(Exception):  # type: ignore
            pass

logger = logging.getLogger(__name__)

try:
    import redis  # type: ignore
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None  # type: ignore


@dataclass
class CacheEntry:
    key: str
    value: Any
    created_at: float = field(default_factory=time.time)
    ttl_seconds: Optional[float] = None
    access_count: int = 0
    last_accessed: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_expired(self, now: Optional[float] = None) -> bool:
        if self.ttl_seconds is None:
            return False
        now = time.time() if now is None else now
        return (now - self.created_at) > self.ttl_seconds

    def touch(self) -> None:
        self.access_count += 1
        self.last_accessed = time.time()


class InMemoryCache:
    """Thread-safe TTL cache with LRU-ish eviction and hit/miss stats."""

    def __init__(self, max_size: int = DEFAULT_CACHE_MAX_SIZE):
        self.max_size = max(1, int(max_size))
        self._store: Dict[str, CacheEntry] = {}
        self._lock = threading.RLock()
        self.stats = {"hits": 0, "misses": 0, "evictions": 0, "expirations": 0}

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.stats["misses"] += 1
                return default
            if entry.is_expired():
                del self._store[key]
                self.stats["expirations"] += 1
                self.stats["misses"] += 1
                return default
            entry.touch()
            self.stats["hits"] += 1
            return entry.value

    def set(self, key: str, value: Any, ttl_seconds: Optional[float] = None,
            metadata: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            if len(self._store) >= self.max_size and key not in self._store:
                self._evict_one()
            self._store[key] = CacheEntry(
                key=key, value=value, ttl_seconds=ttl_seconds,
                metadata=metadata or {},
            )

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._store.pop(key, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def purge_expired(self) -> int:
        with self._lock:
            expired = [k for k, e in self._store.items() if e.is_expired()]
            for k in expired:
                del self._store[k]
            self.stats["expirations"] += len(expired)
            return len(expired)

    def keys(self) -> List[str]:
        with self._lock:
            self.purge_expired()
            return list(self._store.keys())

    def _evict_one(self) -> None:
        # Evict least-recently-used (lowest access_count, oldest access).
        victim = min(
            self._store.values(),
            key=lambda e: (e.access_count, e.last_accessed or e.created_at),
        )
        del self._store[victim.key]
        self.stats["evictions"] += 1

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {**self.stats, "size": len(self._store), "max_size": self.max_size}


class CacheManager:
    """Namespace-aware cache manager with optional Redis backing + file persistence."""

    def __init__(self, max_size: int = DEFAULT_CACHE_MAX_SIZE,
                 default_ttl: float = DEFAULT_CACHE_TTL_SECONDS,
                 namespace: str = "default",
                 persistence_path: Optional[str] = None,
                 enable_redis: bool = False,
                 redis_kwargs: Optional[Dict[str, Any]] = None):
        self.max_size = max_size
        self.default_ttl = default_ttl
        self.namespace = namespace
        self.persistence_path = persistence_path
        self._caches: Dict[str, InMemoryCache] = {}
        self._lock = threading.RLock()
        self._redis = None
        if enable_redis:
            if not REDIS_AVAILABLE:
                raise CacheError("redis package not available; pip install redis")
            try:
                self._redis = redis.Redis(**(redis_kwargs or {}))  # type: ignore
                self._redis.ping()
            except Exception as exc:
                raise CacheError(f"cannot connect to redis: {exc}") from exc
        if persistence_path:
            self._load()

    # -- internal --
    def _cache(self, namespace: Optional[str] = None) -> InMemoryCache:
        ns = namespace or self.namespace
        with self._lock:
            cache = self._caches.get(ns)
            if cache is None:
                cache = InMemoryCache(max_size=self.max_size)
                self._caches[ns] = cache
            return cache

    def _full_key(self, key: str, namespace: Optional[str] = None) -> str:
        return f"{namespace or self.namespace}:{key}"

    # -- public API --
    def get(self, key: str, namespace: Optional[str] = None, default: Any = None) -> Any:
        if self._redis is not None:
            try:
                raw = self._redis.get(self._full_key(key, namespace))
                if raw is not None:
                    return json.loads(raw)
            except Exception as exc:  # fall back to memory
                logger.debug("redis get failed, using memory: %s", exc)
        return self._cache(namespace).get(key, default)

    def set(self, key: str, value: Any, namespace: Optional[str] = None,
            ttl_seconds: Optional[float] = None) -> None:
        ttl = self.default_ttl if ttl_seconds is None else ttl_seconds
        self._cache(namespace).set(key, value, ttl_seconds=ttl)
        if self._redis is not None:
            try:
                payload = json.dumps(value, default=str)
                fk = self._full_key(key, namespace)
                if ttl:
                    self._redis.setex(fk, int(ttl), payload)
                else:
                    self._redis.set(fk, payload)
            except Exception as exc:
                logger.debug("redis set failed: %s", exc)

    def get_or_compute(self, key: str, compute: Callable[[], Any],
                       namespace: Optional[str] = None,
                       ttl_seconds: Optional[float] = None) -> Any:
        sentinel = object()
        val = self.get(key, namespace=namespace, default=sentinel)
        if val is not sentinel:
            return val
        val = compute()
        self.set(key, val, namespace=namespace, ttl_seconds=ttl_seconds)
        return val

    def delete(self, key: str, namespace: Optional[str] = None) -> bool:
        ok = self._cache(namespace).delete(key)
        if self._redis is not None:
            try:
                self._redis.delete(self._full_key(key, namespace))
            except Exception:
                pass
        return ok

    def clear(self, namespace: Optional[str] = None) -> None:
        if namespace:
            self._cache(namespace).clear()
        else:
            for c in self._caches.values():
                c.clear()

    def invalidate_prefix(self, prefix: str, namespace: Optional[str] = None) -> int:
        cache = self._cache(namespace)
        doomed = [k for k in cache.keys() if k.startswith(prefix)]
        for k in doomed:
            cache.delete(k)
        return len(doomed)

    def get_stats(self, namespace: Optional[str] = None) -> Dict[str, Any]:
        if namespace:
            return self._cache(namespace).get_stats()
        total = {"hits": 0, "misses": 0, "evictions": 0, "expirations": 0, "size": 0}
        for c in self._caches.values():
            s = c.get_stats()
            for k in ("hits", "misses", "evictions", "expirations", "size"):
                total[k] += s.get(k, 0)
        total["namespaces"] = list(self._caches.keys())
        return total

    # -- persistence (JSON; values must be JSON-serializable) --
    def save(self, path: Optional[str] = None) -> str:
        target = Path(path or self.persistence_path or ".cache_manager.json")
        data = {ns: {k: {"value": e.value, "created_at": e.created_at,
                         "ttl_seconds": e.ttl_seconds, "metadata": e.metadata}
                     for k, e in c._store.items() if not e.is_expired()}
                for ns, c in self._caches.items()}
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(data, default=str), encoding="utf-8")
        tmp.replace(target)
        return str(target)

    def _load(self) -> None:
        try:
            path = Path(self.persistence_path)  # type: ignore[arg-type]
            if not path.exists():
                return
            data = json.loads(path.read_text(encoding="utf-8"))
            for ns, entries in data.items():
                cache = self._cache(ns)
                for k, e in entries.items():
                    try:
                        cache.set(k, e.get("value"), ttl_seconds=e.get("ttl_seconds"),
                                  metadata=e.get("metadata") or {})
                    except Exception:
                        continue
        except Exception as exc:
            logger.warning("cache load failed: %s", exc)


__all__ = ["CacheEntry", "InMemoryCache", "CacheManager", "REDIS_AVAILABLE"]
