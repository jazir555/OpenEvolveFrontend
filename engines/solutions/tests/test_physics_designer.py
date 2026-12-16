"""Tests for PhysicsExperimentDesigner (8-layer protocol + power)."""
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)


from engines.solutions.physics_experiment_designer import (
    PhysicsExperimentDesigner,
    power_sample_size,
    achieved_power,
    LAYERS,
)


def test_power_sample_size_reference():
    # Two-sample normal approximation for d=0.5, alpha=0.05, power=0.95
    # gives N~=210 total (statsmodels TTestIndPower agrees: ~105/group).
    # The quick-ref card's "N>=891" assumes a multi-arm design; the
    # protocol output carries that note explicitly.
    n = power_sample_size(0.5, 0.05, 0.95)
    assert 200 <= n <= 230


def test_protocol_all_layers():
    d = PhysicsExperimentDesigner(subdomain="quantum")
    p = d.generate("Bell inequality violation using SPDC photons",
                   "bell_test",
                   {"equipment": ["SPDC_source", "APDs"],
                    "budget": "$50K"})
    for key in ("procedure", "safety", "output_schema", "calibration",
                "literature", "verification", "reproducibility",
                "power_analysis", "data_collection"):
        assert key in p
    assert 200 <= p["power_analysis"]["N_required"] <= 230
    assert "reference_note" in p["power_analysis"]
    assert p["reproducibility"]["tier"] == 2
    assert set(p["layers_applied"]) == set(LAYERS)


def test_verification_honest_without_z3():
    d = PhysicsExperimentDesigner()
    p = d.generate("h", "four_point_probe", {})
    assert p["verification"]["method"] in ("z3", "dimensional_checklist")

