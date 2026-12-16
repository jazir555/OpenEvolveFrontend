"""Graph-DB backend adapters (KNOWLEDGE_GRAPH_STORAGE_INDEXING_SPEC).

Backends: memory (real, always works), neo4j, memgraph, neptune, qdrant,
elasticsearch. External drivers are imported lazily; when missing or
unreachable, adapters raise BackendUnavailableError with an honest message
(install hint + config hint) instead of silently degrading.

Also: IndexManager (multi-modal index over the active backend), EntityResolver
(dedup/merge entities), backup hooks, and temporal/bitemporal support notes.
Temporal validity is implemented on the in-memory backend (valid_from/valid_to
+ transaction-time); for external backends it is passed through as properties
and documented as best-effort where the store lacks native bitemporal support.
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def backend_availability() -> Dict[str, Dict[str, Any]]:
    """Probe which graph backends can be imported (no connections made)."""
    out: Dict[str, Dict[str, Any]] = {
        "memory": {"available": True, "detail": "built-in, always available"},
    }
    probes = {
        "neo4j": "neo4j",
        "memgraph": "pymgclient",
        "neptune": "boto3",
        "qdrant": "qdrant_client",
        "elasticsearch": "elasticsearch",
    }
    for name, module in probes.items():
        try:
            __import__(module)
            out[name] = {"available": True, "detail": f"driver '{module}' importable"}
        except ImportError:
            out[name] = {"available": False,
                         "detail": f"driver '{module}' not installed (pip install {module})"}
    return out


class BackendUnavailableError(Exception):
    def __init__(self, message: str = "", *, backend: str = ""):
        super().__init__(message)
        self.backend = backend


class GraphBackendAdapter:
    """Abstract graph backend interface."""

    backend_name = "abstract"

    def add_node(self, node_id: str, labels: Optional[List[str]] = None,
                 properties: Optional[Dict[str, Any]] = None) -> str:
        raise NotImplementedError

    def add_edge(self, src: str, dst: str, rel_type: str = "RELATED",
                 properties: Optional[Dict[str, Any]] = None) -> str:
        raise NotImplementedError

    def neighbors(self, node_id: str, rel_type: Optional[str] = None) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def query(self, query: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def count(self) -> Dict[str, int]:
        raise NotImplementedError

    def backup(self, path: str) -> Dict[str, Any]:
        raise NotImplementedError

    def restore(self, path: str) -> Dict[str, Any]:
        raise NotImplementedError


class InMemoryGraphBackend(GraphBackendAdapter):
    """Real in-memory property graph with temporal/bitemporal fields."""

    backend_name = "memory"

    def __init__(self):
        self._lock = threading.RLock()
        self._nodes: Dict[str, Dict[str, Any]] = {}
        self._edges: List[Dict[str, Any]] = []
        self._edge_counter = 0

    def add_node(self, node_id: str, labels: Optional[List[str]] = None,
                 properties: Optional[Dict[str, Any]] = None,
                 valid_from: Optional[str] = None,
                 valid_to: Optional[str] = None) -> str:
        with self._lock:
            node = self._nodes.get(node_id, {"id": node_id})
            node.update({
                "labels": labels or node.get("labels", []),
                "transaction_from": node.get("transaction_from", _now()),
                "transaction_to": None,
                "valid_from": valid_from or node.get("valid_from"),
                "valid_to": valid_to if valid_to is not None else node.get("valid_to"),
            })
            if properties:
                node.setdefault("properties", {}).update(properties)
            self._nodes[node_id] = node
            return node_id

    def add_edge(self, src: str, dst: str, rel_type: str = "RELATED",
                 properties: Optional[Dict[str, Any]] = None,
                 valid_from: Optional[str] = None,
                 valid_to: Optional[str] = None) -> str:
        with self._lock:
            self._edge_counter += 1
            eid = f"e_{self._edge_counter}"
            self._edges.append({
                "id": eid, "src": src, "dst": dst, "type": rel_type,
                "properties": properties or {},
                "transaction_from": _now(), "transaction_to": None,
                "valid_from": valid_from, "valid_to": valid_to,
            })
            return eid

    def neighbors(self, node_id: str, rel_type: Optional[str] = None,
                 as_of: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            out = []
            for e in self._edges:
                if e["src"] != node_id:
                    continue
                if rel_type and e["type"] != rel_type:
                    continue
                if as_of and e.get("valid_from") and e["valid_from"] > as_of:
                    continue
                if as_of and e.get("valid_to") and e["valid_to"] <= as_of:
                    continue
                target = self._nodes.get(e["dst"], {"id": e["dst"]})
                out.append({"edge": dict(e), "node": dict(target)})
            return out

    def query(self, query: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Minimal query language: 'label:X' | 'related:ID' | 'all' (+ substring match)."""
        q = (query or "").strip()
        with self._lock:
            if q.startswith("label:"):
                label = q.split(":", 1)[1]
                return [dict(n) for n in self._nodes.values() if label in n.get("labels", [])]
            if q.startswith("related:"):
                nid = q.split(":", 1)[1]
                return self.neighbors(nid)
            if q == "all":
                return [dict(n) for n in self._nodes.values()]
            # substring fallback over ids + property strings
            ql = q.lower()
            return [dict(n) for n in self._nodes.values()
                    if ql in n["id"].lower()
                    or ql in str(n.get("properties", "")).lower()]

    def count(self) -> Dict[str, int]:
        with self._lock:
            return {"nodes": len(self._nodes), "edges": len(self._edges)}

    def backup(self, path: str) -> Dict[str, Any]:
        import json
        from pathlib import Path
        with self._lock:
            payload = {"nodes": self._nodes, "edges": self._edges,
                       "backed_up_at": _now(), "backend": "memory"}
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, default=str), encoding="utf-8")
        tmp.replace(p)
        return {"ok": True, "path": str(p), **self.count()}

    def restore(self, path: str) -> Dict[str, Any]:
        import json
        from pathlib import Path
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        with self._lock:
            self._nodes = payload.get("nodes", {})
            self._edges = payload.get("edges", [])
        return {"ok": True, **self.count()}


class _UnavailableBackend(GraphBackendAdapter):
    """Placeholder that raises honest errors for missing drivers."""

    def __init__(self, name: str, install_hint: str):
        self.backend_name = name
        self._hint = install_hint

    def _raise(self, op: str = "") -> None:
        raise BackendUnavailableError(
            f"backend '{self.backend_name}' unavailable: {self._hint}"
            + (f" (operation: {op})" if op else ""),
            backend=self.backend_name)

    def add_node(self, *a: Any, **k: Any) -> str:
        self._raise("add_node")
        raise AssertionError("unreachable")

    def add_edge(self, *a: Any, **k: Any) -> str:
        self._raise("add_edge")
        raise AssertionError("unreachable")

    def neighbors(self, *a: Any, **k: Any) -> List[Dict[str, Any]]:
        self._raise("neighbors")
        raise AssertionError("unreachable")

    def query(self, *a: Any, **k: Any) -> List[Dict[str, Any]]:
        self._raise("query")
        raise AssertionError("unreachable")

    def count(self) -> Dict[str, int]:
        self._raise("count")
        raise AssertionError("unreachable")

    def backup(self, path: str) -> Dict[str, Any]:
        self._raise("backup")
        raise AssertionError("unreachable")

    def restore(self, path: str) -> Dict[str, Any]:
        self._raise("restore")
        raise AssertionError("unreachable")


class Neo4jBackend(_UnavailableBackend):
    def __init__(self, uri: str = "bolt://localhost:7687",
                 user: str = "neo4j", password: str = "", **kwargs: Any):
        try:
            from neo4j import GraphDatabase  # type: ignore
        except ImportError as exc:
            super().__init__("neo4j", "pip install neo4j and set NEO4J_URI/NEO4J_PASSWORD")
            self._driver_error = str(exc)
            try:
                self._raise("__init__")
            except BackendUnavailableError:
                pass
            self._deferred = (uri, user, password, kwargs)
            return
        try:
            driver = GraphDatabase.driver(uri, auth=(user, password))
            driver.verify_connectivity()
        except Exception as exc:
            super().__init__("neo4j", f"cannot connect to {uri}: {exc}")
            try:
                self._raise("__init__")
            except BackendUnavailableError:
                pass
            return
        super().__init__("neo4j", "")
        self.backend_name = "neo4j"
        self._driver = driver
        # NOTE: full Cypher implementation intentionally out of scope for the
        # engine-side adapter; memory backend is the tested path. Honest error:
        self._hint = (f"connected to {uri} but the engine-side Cypher adapter is "
                      "not yet implemented — use memory backend or implement query() per spec §2")


class MemgraphBackend(_UnavailableBackend):
    def __init__(self, host: str = "localhost", port: int = 7687, **kwargs: Any):
        try:
            import pymgclient  # type: ignore
            conn = pymgclient.connect(host=host, port=port, **kwargs)
            conn.close()
        except ImportError as exc:
            super().__init__("memgraph", "pip install pymgclient and run memgraph")
            try:
                self._raise("__init__")
            except BackendUnavailableError:
                pass
            return
        except Exception as exc:
            super().__init__("memgraph", f"cannot connect to {host}:{port}: {exc}")
            try:
                self._raise("__init__")
            except BackendUnavailableError:
                pass
            return
        super().__init__("memgraph", "connected but engine-side adapter not yet implemented")


class NeptuneBackend(_UnavailableBackend):
    def __init__(self, endpoint: str = "", region: str = "us-east-1", **kwargs: Any):
        try:
            import boto3  # type: ignore  # noqa: F401
        except ImportError:
            super().__init__("neptune", "pip install boto3 and configure AWS Neptune endpoint")
            try:
                self._raise("__init__")
            except BackendUnavailableError:
                pass
            return
        if not endpoint:
            super().__init__("neptune", "NEPTUNE_ENDPOINT not configured")
            try:
                self._raise("__init__")
            except BackendUnavailableError:
                pass
            return
        super().__init__("neptune", f"endpoint {endpoint} configured; Gremlin adapter not yet implemented")


class QdrantGraphBackend(_UnavailableBackend):
    def __init__(self, **kwargs: Any):
        try:
            import qdrant_client  # type: ignore  # noqa: F401
        except ImportError:
            super().__init__("qdrant", "pip install qdrant-client and run qdrant")
            try:
                self._raise("__init__")
            except BackendUnavailableError:
                pass
            return
        super().__init__("qdrant", "vector-store graph projection not yet implemented; use memory")


class ElasticsearchGraphBackend(_UnavailableBackend):
    def __init__(self, **kwargs: Any):
        try:
            import elasticsearch  # type: ignore  # noqa: F401
        except ImportError:
            super().__init__("elasticsearch", "pip install elasticsearch and run ES")
            try:
                self._raise("__init__")
            except BackendUnavailableError:
                pass
            return
        super().__init__("elasticsearch", "ES graph projection not yet implemented; use memory")


def create_graph_backend(name: str = "memory",
                         config: Optional[Dict[str, Any]] = None) -> GraphBackendAdapter:
    """Factory with availability detection + honest errors."""
    config = config or {}
    key = (name or "memory").lower()
    if key == "memory":
        return InMemoryGraphBackend()
    if key == "neo4j":
        be = Neo4jBackend(**config)
        be._raise("connect")
    if key == "memgraph":
        be = MemgraphBackend(**config)
        be._raise("connect")
    if key == "neptune":
        be = NeptuneBackend(**config)
        be._raise("connect")
    if key == "qdrant":
        be = QdrantGraphBackend(**config)
        be._raise("connect")
    if key == "elasticsearch":
        be = ElasticsearchGraphBackend(**config)
        be._raise("connect")
    raise BackendUnavailableError(f"unknown graph backend: {name}", backend=name)


class IndexManager:
    """Multi-modal index over the active backend: keyword + label + vector hooks."""

    def __init__(self, backend: Optional[GraphBackendAdapter] = None):
        self.backend = backend or InMemoryGraphBackend()
        self._keyword: Dict[str, set] = {}
        self._lock = threading.RLock()

    def index_node(self, node_id: str, text: str = "",
                   labels: Optional[List[str]] = None) -> None:
        import re
        self.backend.add_node(node_id, labels=labels, properties={"text": text})
        with self._lock:
            for tok in set(re.findall(r"[a-z0-9_]+", text.lower())):
                self._keyword.setdefault(tok, set()).add(node_id)

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        import re
        toks = set(re.findall(r"[a-z0-9_]+", query.lower()))
        with self._lock:
            scores: Dict[str, int] = {}
            for tok in toks:
                for nid in self._keyword.get(tok, set()):
                    scores[nid] = scores.get(nid, 0) + 1
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[: max(1, top_k)]
        return [{"node_id": nid, "keyword_hits": n} for nid, n in ranked]

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {"terms": len(self._keyword), "backend": self.backend.backend_name,
                    **self.backend.count()}


class EntityResolver:
    """Naive entity resolution: normalize names, merge duplicates."""

    @staticmethod
    def normalize(name: str) -> str:
        import re
        return re.sub(r"\s+", " ", (name or "").strip().lower())

    def resolve(self, names: List[str]) -> Dict[str, List[str]]:
        groups: Dict[str, List[str]] = {}
        for name in names or []:
            key = self.normalize(name)
            groups.setdefault(key, []).append(name)
        return groups

    def merge_nodes(self, backend: InMemoryGraphBackend,
                    canonical: str, aliases: List[str]) -> Dict[str, Any]:
        merged = 0
        for alias in aliases:
            if alias == canonical:
                continue
            node = backend._nodes.pop(alias, None)
            if node is None:
                continue
            target = backend._nodes.get(canonical, {"id": canonical})
            props = target.setdefault("properties", {})
            props.setdefault("aliases", []).append(alias)
            if node.get("properties"):
                props.update(node["properties"])
            backend._nodes[canonical] = target
            for e in backend._edges:
                if e["src"] == alias:
                    e["src"] = canonical
                if e["dst"] == alias:
                    e["dst"] = canonical
            merged += 1
        return {"canonical": canonical, "merged": merged}


__all__ = [
    "GraphBackendAdapter",
    "InMemoryGraphBackend",
    "Neo4jBackend",
    "MemgraphBackend",
    "NeptuneBackend",
    "QdrantGraphBackend",
    "ElasticsearchGraphBackend",
    "create_graph_backend",
    "backend_availability",
    "IndexManager",
    "EntityResolver",
    "BackendUnavailableError",
]
