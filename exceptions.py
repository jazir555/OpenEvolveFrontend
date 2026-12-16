"""OpenEvolve top-level exception hierarchy.

Shared base errors so engines, knowledge layer, and quality gates can
raise/catch consistently without circular imports. Mirrors the spirit of
openevolve/unified patterns but dependency-free.
"""
from __future__ import annotations


class OpenEvolveError(Exception):
    """Base class for all OpenEvolve errors."""

    def __init__(self, message: str = "", *, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict:
        return {
            "error": type(self).__name__,
            "message": self.message,
            "details": self.details,
        }


class ConfigurationError(OpenEvolveError):
    """Invalid or missing configuration."""


class ValidationError(OpenEvolveError):
    """Input validation failed."""


class NotFoundError(OpenEvolveError):
    """Requested entity was not found."""


class StorageError(OpenEvolveError):
    """Persistent storage failure."""


class CacheError(OpenEvolveError):
    """Cache operation failure."""


class EmbeddingError(OpenEvolveError):
    """Embedding generation failure."""


class VectorStoreError(OpenEvolveError):
    """Vector-store backend failure."""


class KnowledgeError(OpenEvolveError):
    """Knowledge extraction / artifact failure."""


class KnowledgeEngineError(KnowledgeError):
    """Knowledge engine orchestration failure."""


class QualityGateError(OpenEvolveError):
    """Quality gate assessment failure."""


class BackendUnavailableError(OpenEvolveError):
    """A pluggable backend (graph DB, vector DB, cloud) is unavailable."""

    def __init__(self, message: str = "", *, backend: str = "", details: dict | None = None):
        super().__init__(message, details=details)
        self.backend = backend


class TimeoutError_(OpenEvolveError):
    """Operation timed out (named to avoid shadowing builtin)."""


__all__ = [
    "OpenEvolveError",
    "ConfigurationError",
    "ValidationError",
    "NotFoundError",
    "StorageError",
    "CacheError",
    "EmbeddingError",
    "VectorStoreError",
    "KnowledgeError",
    "KnowledgeEngineError",
    "QualityGateError",
    "BackendUnavailableError",
    "TimeoutError_",
]
