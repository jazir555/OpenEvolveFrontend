"""Tests for SOP safety/determinism layers."""
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)


from engines.sop.sop_safety_layers import (
    ChemDBHook,
    StoichiometryCheck,
    LagrangeBiasFilter,
    SafetyLayerPipeline,
    _parse_compound,
)


def test_compound_parser():
    assert _parse_compound("H2SO4") == {"H": 2, "S": 1, "O": 4}
    assert _parse_compound("Ca(OH)2") == {"Ca": 1, "O": 2, "H": 2}


def test_balanced_reaction_passes():
    r = StoichiometryCheck().check_reaction({"H2": 1, "O2": 0.5}, {"H2O": 1})
    assert r.passed


def test_unbalanced_reaction_fails():
    r = StoichiometryCheck().check_reaction({"H2": 1}, {"H2O": 1})
    assert not r.passed and any("unbalanced" in f for f in r.findings)


def test_incompatible_chemicals_flagged():
    res = ChemDBHook().check({"chemicals": [{"name": "sulfuric_acid"},
                                            {"name": "sodium_hydroxide"}]})
    assert not res.passed


def test_bias_filter():
    r = LagrangeBiasFilter().check_text("This obviously always works.")
    assert not r.passed


def test_pipeline_blocks_on_chemical_risk():
    sop = {"title": "t", "steps": ["mix"],
           "chemicals": [{"name": "sulfuric_acid"}, {"name": "acetone"}],
           "equipment": [{"name": "laser cutter"}],
           "reactions": [{"reactants": {"H2": 2, "O2": 1},
                          "products": {"H2O": 2}}],
           "quantities": [{"name": "v", "unit": "m"}],
           "compliance_docs": ["sds_on_file", "training_records", "signage",
                               "waste_disposal_plan"]}
    out = SafetyLayerPipeline().run(sop)
    assert "chemical_safety" in out["blocking_layers"] or not out["passed"]

