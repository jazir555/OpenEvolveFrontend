"""OpenEvolve shared constants (top-level, dependency-free)."""
from __future__ import annotations

# --- Quality thresholds (mirror ICR_CONFIGURATION_AND_SETUP_GUIDE §10.4) ---
QUALITY_LEVELS = ("minimal", "standard", "high", "exceptional")
QUALITY_THRESHOLDS = {
    "minimal": 0.40,
    "standard": 0.60,
    "high": 0.75,
    "exceptional": 0.90,
}
CONTENT_TYPES = ("code", "text", "plan", "design", "general")

# --- Knowledge artifact types (Layer 2 adapter, KE_REQUIREMENTS §5.2) ---
ARTIFACT_TYPES = (
    "solution_pattern",
    "problem_solution_mapping",
    "critique_insight",
    "team_performance",
    "gauntlet_effectiveness",
    "failure_learning",
    "resource_utilization",
    "dependency_analysis",
    "integration_pattern",
)

# --- Storage / cache ---
DEFAULT_CACHE_TTL_SECONDS = 3600
DEFAULT_CACHE_MAX_SIZE = 1000
DEFAULT_STORAGE_DIR = ".openevolve_storage"
DEFAULT_NAMESPACE = "default"

# --- Embeddings ---
DEFAULT_EMBEDDING_DIM = 384
EMBEDDING_MODEL_DEFAULT = "all-MiniLM-L6-v2"
VECTOR_BACKENDS = ("memory", "qdrant", "elasticsearch", "chroma")

# --- Graph backends (KNOWLEDGE_GRAPH_STORAGE_INDEXING_SPEC) ---
GRAPH_BACKENDS = ("memory", "neo4j", "memgraph", "neptune", "qdrant", "elasticsearch")

# --- Limits ---
MAX_PATTERNS_DEFAULT = 500
MIN_PATTERNS_FOR_ADAPTATION = 5
MAX_CONTENT_LENGTH = 1_000_000

__all__ = [
    "QUALITY_LEVELS",
    "QUALITY_THRESHOLDS",
    "CONTENT_TYPES",
    "ARTIFACT_TYPES",
    "DEFAULT_CACHE_TTL_SECONDS",
    "DEFAULT_CACHE_MAX_SIZE",
    "DEFAULT_STORAGE_DIR",
    "DEFAULT_NAMESPACE",
    "DEFAULT_EMBEDDING_DIM",
    "EMBEDDING_MODEL_DEFAULT",
    "VECTOR_BACKENDS",
    "GRAPH_BACKENDS",
    "MAX_PATTERNS_DEFAULT",
    "MIN_PATTERNS_FOR_ADAPTATION",
    "MAX_CONTENT_LENGTH",
]
