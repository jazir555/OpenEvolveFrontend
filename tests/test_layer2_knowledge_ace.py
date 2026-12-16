"""Engine-side tests for the implementation-agent scope (no HTTP/service layer).

Covers: top-level modules (exceptions/constants/helpers/cache/storage/
persistent/quality_gate), knowledge_engine.layer2 (adapter/miner/extractor/
team/hooks/embeddings/collections/api/kg_backends), ACE Stage 6 wiring,
and KnowledgeEngine facade wiring. All dependency-light; skips nothing.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "engines" / "other"))


# --- top-level modules -----------------------------------------------------

class TestTopLevelModules:
    def test_exceptions_hierarchy(self):
        from exceptions import (OpenEvolveError, StorageError, CacheError,
                                BackendUnavailableError, QualityGateError)
        assert issubclass(StorageError, OpenEvolveError)
        assert issubclass(BackendUnavailableError, OpenEvolveError)
        err = BackendUnavailableError("nope", backend="neo4j")
        assert err.backend == "neo4j"
        assert QualityGateError("q").to_dict()["error"] == "QualityGateError"

    def test_constants(self):
        import constants
        assert "solution_pattern" in constants.ARTIFACT_TYPES
        assert len(constants.ARTIFACT_TYPES) == 9
        assert constants.QUALITY_THRESHOLDS["standard"] == 0.60

    def test_helpers_real_logic(self):
        import helpers
        assert helpers.cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
        assert helpers.cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
        assert len(helpers.chunk_text("abcdef", max_chars=4, overlap=1)) >= 2
        assert 0.0 <= helpers.keyword_score("trucks move", "trucks haul") <= 1.0

    def test_cache_manager_ttl_and_stats(self):
        import time
        from cache_manager import CacheManager
        cm = CacheManager(default_ttl=0.05)
        cm.set("k", "v")
        assert cm.get("k") == "v"
        time.sleep(0.07)
        assert cm.get("k") is None
        assert cm.get_or_compute("c", lambda: 42) == 42
        assert cm.get("c") == 42
        stats = cm.get_stats()
        assert stats["hits"] >= 1 and stats["misses"] >= 1

    def test_storage_and_persistent(self, tmp_path):
        from storage_manager import StorageManager
        sm = StorageManager(base_dir=str(tmp_path / "sm"), backend="memory")
        aid = sm.add("general", {"type": "solution_pattern", "content": {"a": 1}})
        assert sm.get("general", aid)["type"] == "solution_pattern"
        assert sm.update("general", aid, {"tags": ["t"]})
        assert len(sm.list("general", artifact_type="solution_pattern")) == 1
        assert sm.delete("general", aid)
        assert sm.get("general", aid) is None

        from persistent_storage import ArtifactStore
        store = ArtifactStore(persist_path=str(tmp_path / "a.jsonl"))
        aid2 = store.add({"type": "critique_insight", "content": "x"})
        assert store.get(aid2) is not None
        store2 = ArtifactStore(persist_path=str(tmp_path / "a.jsonl"))
        assert store2.get(aid2)["type"] == "critique_insight"

    def test_quality_gate_with_icr(self):
        from quality_gate_engine import QualityGateEngine
        eng = QualityGateEngine(enable_icr=True)
        a = eng.assess_quality("def f():\n    return 1\n", content_type="code",
                               quality_level="standard")
        assert 0.0 <= a.score <= 1.0
        assert isinstance(a.passed, bool)
        assert a.predicted_pass_probability is None  # no history yet
        assert hasattr(eng, "icr_patterns") and hasattr(eng, "adaptive_thresholds")
        assert hasattr(eng, "_assess_with_icr")
        for i in range(6):
            eng.store_icr_pattern(
                {"score": 0.8, "passed": True}, report=f"r{i}",
                solution_context={"content_type": "code", "quality_level": "standard"})
        stats = eng.get_icr_statistics()
        assert stats["total_patterns"] == 6
        assert "code:standard" in stats["adaptive_thresholds"]
        a2 = eng.assess_quality("def f():\n    return 1\n", content_type="code",
                                quality_level="standard")
        assert a2.icr_adjusted is True
        assert a2.predicted_pass_probability is not None
        assert eng.clear_icr_patterns() == 6


# --- layer 2 ---------------------------------------------------------------

class TestLayer2:
    def test_adapter_nine_types(self):
        from knowledge_engine.layer2 import KnowledgeArtifactAdapter, ARTIFACT_TYPES
        assert len(ARTIFACT_TYPES) == 9
        ad = KnowledgeArtifactAdapter()
        arts = ad.extract_artifacts_from_workflow({
            "problem_statement": "route packages",
            "solutions": {"s1": {"content": "use trucks", "score": 0.8}},
            "critiques": [{"issue": "late"}],
            "team": {"n": 1},
            "gauntlet": {"pass": True},
            "failures": [{"error": "flat"}],
            "resources": {"cpu": 1},
            "dependencies": {"a": 1},
        })
        assert {a["type"] for a in arts} == set(ARTIFACT_TYPES)
        with pytest.raises(ValueError):
            ad.make_artifact("nope", {})

    def test_miner_real_clusters(self):
        from knowledge_engine.layer2 import SolutionPatternMiner
        m = SolutionPatternMiner(n_clusters=2)
        sols = [
            {"content": "trucks move boxes along highway routes", "score": 0.9},
            {"content": "trucks deliver boxes on highway routes fast", "score": 0.8},
            {"content": "bake bread with oven heat slowly", "score": 0.4},
        ]
        patterns = m.extract_solution_patterns(sols)
        assert len(patterns) >= 1
        assert all(p["support"] >= 1 for p in patterns)
        assert m.extract_solution_patterns([]) == []

    def test_extractor_stages_and_update(self):
        from knowledge_engine.layer2 import WorkflowKnowledgeExtractor
        w = WorkflowKnowledgeExtractor()
        assert len(w.extract_from_stage_0({"problem_statement": "p", "domain": "d"})) >= 1
        s3 = w.extract_from_stage_3(
            {"a": {"content": "trucks", "score": 0.9}}, [{"issue": "x"}],
            [{"passed": True}], workflow_id="w")
        assert any(a["type"] == "solution_pattern" for a in s3)
        s5 = w.extract_from_stage_5([{"error": "boom", "fix": "retry"}], workflow_id="w")
        assert s5 and s5[0]["type"] == "failure_learning"
        upd = w.build_knowledge_base_update(s3 + s5)
        assert upd["artifact_count"] == len(s3 + s5)
        assert "decomposer_update" in upd and "gauntlet_update" in upd
        full = w.extract({"problem_statement": "p", "final_solution": "trucks",
                          "workflow_id": "w"})
        assert full["stored_artifacts"] >= 1 and full["knowledge"]["artifact_count"] >= 1

    def test_team_and_gauntlet(self):
        from knowledge_engine.layer2 import TeamPerformanceTracker, GauntletEffectivenessAnalyzer
        t = TeamPerformanceTracker().extract_team_metrics(
            [{"team_id": "t1", "solutions": [{"score": 0.9}], "domain": "web"}])
        assert t[0]["content"]["success_rate"] == 1.0
        g = GauntletEffectivenessAnalyzer().extract_gauntlet_metrics(
            [{"gauntlet_results": [{"gauntlet_id": "g1", "findings": ["f"],
                                   "confirmed": True}]}])
        assert g[0]["content"]["flaw_detection_rate"] == 1.0

    def test_learning_hooks(self):
        from knowledge_engine.layer2 import (DecomposerUpdater, GauntletUpdater,
                                             FailureModelTrainer, WorkflowKnowledgeExtractor)
        w = WorkflowKnowledgeExtractor()
        res = w.extract({"problem_statement": "p", "final_solution": "x",
                         "solutions": {"a": {"content": "x trucks", "score": 0.9}}})
        upd = w.build_knowledge_base_update(res["artifacts"])
        assert DecomposerUpdater().build_update(upd)["pattern_count"] >= 0
        assert "deltas" in GauntletUpdater().build_update(upd)
        assert "rows" in FailureModelTrainer().build_training_rows(upd)

    def test_embeddings_artifact_specific(self):
        from knowledge_engine.layer2 import EmbeddingOrchestrator
        emb = EmbeddingOrchestrator()
        v1 = emb.embed("hello world", artifact_type="solution_pattern")
        v1b = emb.embed("hello world", artifact_type="solution_pattern")
        v2 = emb.embed("hello world", artifact_type="critique_insight")
        assert v1 == v1b and v1 != v2 and len(v1) == emb.dim
        res = emb.search("hello", [{"type": "general", "content": "hello world"},
                                   {"type": "general", "content": "unrelated zebras"}])
        assert res[0]["artifact"]["content"] == "hello world"

    def test_collections_dedup_and_hook(self):
        from knowledge_engine.layer2 import CollectionManager
        cm = CollectionManager()
        art = {"id": "x1", "type": "solution_pattern", "content": {"k": 1}}
        assert cm.store(art)["stored"] is True
        assert cm.store(dict(art))["duplicate"] is True  # auto-dedup
        fired = []
        cm.register_hook("on_workflow_complete", lambda p: fired.append(p))
        out = cm.on_workflow_complete({"problem_statement": "p", "workflow_id": "w"})
        assert out["extracted"] >= 1 and fired

    def test_knowledge_api_operations(self):
        from knowledge_engine.layer2 import CollectionManager, KnowledgeAPIBacking
        api = KnowledgeAPIBacking(collection_manager=CollectionManager())
        api.ingest({"id": "a1", "type": "solution_pattern",
                    "content": "trucks move boxes"})
        api.ingest({"id": "a2", "type": "critique_insight",
                    "content": "trucks need fuel"})
        gen = api.generateKnowledge("trucks")
        assert gen["ok"] and gen["artifact"]["id"]
        syn = api.synthesize(["a1", "a2"])
        assert syn["ok"] and len(syn["artifact"]["content"]["sources"]) == 2
        assert api.synthesize(["a1"])["ok"] is False
        assert api.deepResearch("trucks")["finding_count"] >= 1
        v = api.verifyFact("trucks move boxes")
        assert v["ok"] and v["verdict"] in ("supported", "partially_supported",
                                            "unverified", "unknown")
        assert api.verifyFact("")["ok"] is False

    def test_kg_backends(self):
        from knowledge_engine.layer2 import (create_graph_backend, backend_availability,
                                             IndexManager, EntityResolver,
                                             BackendUnavailableError)
        assert backend_availability()["memory"]["available"] is True
        be = create_graph_backend("memory")
        be.add_node("n1", labels=["Doc"], properties={"text": "hi"})
        be.add_edge("n1", "n2", "LINKS")
        assert be.count() == {"nodes": 1, "edges": 1}
        assert be.query("label:Doc")
        # temporal: validity-windowed edge filtered by as_of
        be.add_edge("n1", "n3", "OLD", valid_from="2020-01-01T00:00:00+00:00",
                    valid_to="2020-06-01T00:00:00+00:00")
        assert len(be.neighbors("n1", as_of="2021-01-01T00:00:00+00:00")) == 1
        idx = IndexManager(be)
        idx.index_node("n9", "alpha beta docs", labels=["Doc"])
        assert idx.search("alpha")[0]["node_id"] == "n9"
        assert EntityResolver().resolve([" Acme ", "acme", "Beta"])["acme"] == [" Acme ", "acme"]
        with pytest.raises(BackendUnavailableError):
            create_graph_backend("neo4j")
        with pytest.raises(BackendUnavailableError):
            create_graph_backend("definitely_not_a_backend")


# --- ACE + facade ----------------------------------------------------------

class TestACEAndFacade:
    def test_ace_uses_real_extraction(self):
        from ace_stage6_integration import ACEStage6Integration
        ace = ACEStage6Integration()
        assert ace.extractor is not None  # genuinely importable, not unavailable
        out = ace.process({"problem_statement": "p", "final_solution": "trucks",
                           "domain": "d", "workflow_id": "w"})
        assert out["result"] == "processed"
        assert out.get("stored_artifacts", 0) >= 1
        # unavailable only when genuinely unimportable
        broken = ACEStage6Integration(extractor=None)
        broken.extractor = None
        out2 = broken.process({"a": 1})
        assert out2 == {"result": "unavailable", "data": {"a": 1}}

    def test_facade_wiring(self):
        from knowledge_engine.layer2 import wire_into_engine

        class Fake:
            pass

        f = wire_into_engine(Fake())
        for attr in ("artifact_adapter", "pattern_miner", "workflow_extractor",
                     "team_tracker", "collection_manager", "knowledge_api",
                     "embedding_orchestrator"):
            assert getattr(f, attr, None) is not None
        assert f._layer2_wired is True
        assert wire_into_engine(f) is f  # idempotent
