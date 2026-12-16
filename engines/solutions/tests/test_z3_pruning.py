"""Tests for Z3 phases 2-4 engine-side helpers."""
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)


from engines.solutions.z3_pruning import (
    prune_branch,
    check_decomposition_consistency,
    z3_model_to_initial_params,
    lemmas_to_lean_skeleton,
    build_handoff,
)


def test_prune_contradiction():
    d = prune_branch(["x > 5", "x < 3"])
    assert d.prune is True
    assert d.backend in ("z3", "heuristic")


def test_no_prune_consistent():
    d = prune_branch(["x > 1", "x < 10"])
    assert d.prune is False


def test_unknown_never_prunes():
    d = prune_branch(["unparseable gibberish @@@"])
    assert d.prune is False


def test_cycle_detection():
    subs = [{"id": "a", "depends_on": ["b"], "requires": []},
            {"id": "b", "depends_on": ["a"], "requires": []}]
    d = check_decomposition_consistency(subs)
    assert d.prune is True and "cyclic" in d.reason


def test_handoff_helpers():
    params = z3_model_to_initial_params({"x": "3.5", "y": "abc"},
                                        {"x": [0.0, 3.0]})
    assert params["x"] == 3.0 and "y" not in params
    skel = lemmas_to_lean_skeleton(["a > b"], "my_thm")
    assert "my_thm" in skel and "lemma_0" in skel
    ho = build_handoff({"x": "1"}, ["l1"])
    assert ho["lemma_count"] == 1 and "lean_skeleton" in ho

