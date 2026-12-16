"""Knowledge Engine Layer 2: new components per KNOWLEDGE_ENGINE_REQUIREMENTS §5.2/§7.

Submodules (all dependency-light, optional heavy libs guarded):
- knowledge_artifact_adapter: 9 artifact types bridge
- solution_pattern_miner_adapter: ML clustering adapter (reuses engines/solutions logic)
- workflow_knowledge_extractor: Stages 0/3/5 extraction + build_knowledge_base_update
- team_performance_tracker: team metrics + GauntletEffectivenessAnalyzer
- learning_hooks: DecomposerUpdater / GauntletUpdater / FailureModelTrainer
- embedding_orchestrator: artifact-specific embeddings (hash/TF-IDF fallback)
- collection_manager: multi-collection manager + auto-dedup + workflow hooks
- knowledge_api: generateKnowledge/synthesize/deepResearch/verifyFact + vector-store orchestration
- kg_backends: graph-DB adapters (Neo4j/Memgraph/Neptune/Qdrant/ES) + in-memory path
"""
from __future__ import annotations

from .knowledge_artifact_adapter import KnowledgeArtifactAdapter, ARTIFACT_TYPES
from .solution_pattern_miner_adapter import SolutionPatternMiner
from .workflow_knowledge_extractor import WorkflowKnowledgeExtractor
from .team_performance_tracker import TeamPerformanceTracker, GauntletEffectivenessAnalyzer
from .learning_hooks import DecomposerUpdater, GauntletUpdater, FailureModelTrainer
from .embedding_orchestrator import EmbeddingOrchestrator
from .collection_manager import CollectionManager
from .knowledge_api import KnowledgeAPIBacking
from .kg_backends import (
    GraphBackendAdapter,
    InMemoryGraphBackend,
    IndexManager,
    EntityResolver,
    create_graph_backend,
    backend_availability,
    BackendUnavailableError,
)

__all__ = [
    "KnowledgeArtifactAdapter",
    "ARTIFACT_TYPES",
    "SolutionPatternMiner",
    "WorkflowKnowledgeExtractor",
    "TeamPerformanceTracker",
    "GauntletEffectivenessAnalyzer",
    "DecomposerUpdater",
    "GauntletUpdater",
    "FailureModelTrainer",
    "EmbeddingOrchestrator",
    "CollectionManager",
    "KnowledgeAPIBacking",
    "GraphBackendAdapter",
    "InMemoryGraphBackend",
    "IndexManager",
    "EntityResolver",
    "create_graph_backend",
    "backend_availability",
    "BackendUnavailableError",
]


def wire_into_engine(engine: object) -> object:
    """Attach Layer-2 managers to a KnowledgeEngine facade instance (non-breaking).

    Adds lazily-created attributes: artifact_adapter, pattern_miner,
    workflow_extractor, team_tracker, collection_manager, knowledge_api,
    embedding_orchestrator. Safe to call multiple times.
    """
    from .knowledge_artifact_adapter import KnowledgeArtifactAdapter as _A
    from .solution_pattern_miner_adapter import SolutionPatternMiner as _M
    from .workflow_knowledge_extractor import WorkflowKnowledgeExtractor as _W
    from .team_performance_tracker import TeamPerformanceTracker as _T
    from .collection_manager import CollectionManager as _C
    from .knowledge_api import KnowledgeAPIBacking as _K
    from .embedding_orchestrator import EmbeddingOrchestrator as _E

    if getattr(engine, "_layer2_wired", False):
        return engine
    engine.artifact_adapter = getattr(engine, "artifact_adapter", None) or _A()
    engine.pattern_miner = getattr(engine, "pattern_miner", None) or _M()
    engine.workflow_extractor = getattr(engine, "workflow_extractor", None) or _W()
    engine.team_tracker = getattr(engine, "team_tracker", None) or _T()
    engine.collection_manager = getattr(engine, "collection_manager", None) or _C()
    engine.embedding_orchestrator = getattr(engine, "embedding_orchestrator", None) or _E()
    engine.knowledge_api = getattr(engine, "knowledge_api", None) or _K(
        collection_manager=engine.collection_manager,
        embedding_orchestrator=engine.embedding_orchestrator,
    )
    engine._layer2_wired = True
    return engine
