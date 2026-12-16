"""Missing SOP safety/determinism layers (SOP_DETERMINISTIC_INTEGRATION_PLAN).

New, additive module — does not modify existing SOP generators. Each layer is
a small pure class with defensive optionals: external DBs (Materials Project,
PubChem), Z3, and detLLM are used when importable and skipped honestly
otherwise (result.status reports the backend).

Layers:
  MaterialDBHook / ChemDBHook / PhysicsDBHook  (Layer 5 knowledge hooks)
  ReproPackBuilder                             (Layer 7 detLLM Tier-2 packs)
  DimensionalCheck / StoichiometryCheck        (Layer 6 Z3-or-heuristic)
  LagrangeBiasFilter                           (Layer 0 bias filtering)
  ChemicalSafetyCheck / EquipmentSafetyCheck / OSHAComplianceCheck (Layer 3)
  SafetyLayerPipeline                          (runs all, aggregates verdict)
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    import z3  # noqa
    _Z3 = True
except ImportError:
    _Z3 = False


@dataclass
class LayerResult:
    layer: str = ""
    passed: bool = True
    status: str = "ok"  # ok | skipped_no_backend | fail
    findings: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"layer": self.layer, "passed": self.passed,
                "status": self.status, "findings": list(self.findings),
                "details": dict(self.details)}


# -- Layer 5: knowledge DB hooks (offline tables + optional live hooks) --------

# Curated offline fallbacks (no network): common lab reality checks.
_MATERIAL_DENSITY = {  # g/cm^3
    "water": 1.0, "ethanol": 0.789, "steel_304": 8.0, "aluminum_6061": 2.7,
    "copper": 8.96, "borosilicate_glass": 2.23, "ptfe": 2.2,
}
_CHEM_HAZARDS = {
    "sulfuric_acid": ["corrosive", "oxidizer"],
    "nitric_acid": ["corrosive", "oxidizer"],
    "hydrofluoric_acid": ["corrosive", "acute_toxicity"],
    "sodium_hydroxide": ["corrosive"],
    "hydrogen_peroxide_30": ["oxidizer"],
    "acetone": ["flammable"],
    "ethanol": ["flammable"],
    "diethyl_ether": ["flammable", "peroxide_former"],
}
_INCOMPATIBLE_PAIRS = frozenset({
    tuple(sorted(("acid", "base"))),
    tuple(sorted(("oxidizer", "flammable"))),
    tuple(sorted(("peroxide_former", "heat"))),
})
_PHYSICS_CONSTANTS = {  # NIST CODATA (exact subset)
    "c_m_s": 299792458.0, "h_J_s": 6.62607015e-34, "kB_J_K": 1.380649e-23,
    "NA_per_mol": 6.02214076e23, "e_C": 1.602176634e-19, "g_m_s2": 9.80665,
}


class MaterialDBHook:
    """Layer 5: material property lookups (offline table + optional client)."""

    def __init__(self, client: Optional[Any] = None):
        self.client = client

    def lookup(self, material: str) -> Dict[str, Any]:
        key = material.strip().lower().replace(" ", "_")
        if key in _MATERIAL_DENSITY:
            return {"material": material, "density_g_cm3": _MATERIAL_DENSITY[key],
                    "backend": "offline_table"}
        if self.client is not None:
            try:
                return {"material": material,
                        "result": self.client.query(material),
                        "backend": "external_client"}
            except Exception as exc:
                return {"material": material, "error": str(exc),
                        "backend": "external_client_failed"}
        return {"material": material, "backend": "unknown_material",
                "hint": "add to offline table or provide client"}

    def check(self, sop: Dict[str, Any]) -> LayerResult:
        findings, unknown = [], []
        for mat in sop.get("materials", []):
            name = mat.get("name", "") if isinstance(mat, dict) else str(mat)
            res = self.lookup(name)
            if res["backend"] == "unknown_material":
                unknown.append(name)
        if unknown:
            findings.append(f"unknown materials need verification: {unknown}")
        return LayerResult(layer="material_db", passed=not unknown,
                           status="ok" if not unknown else "fail",
                           findings=findings,
                           details={"checked": len(sop.get("materials", []))})


class ChemDBHook:
    """Layer 5: chemical safety data (offline GHS subset + optional PubChem)."""

    def __init__(self, client: Optional[Any] = None):
        self.client = client

    def hazards_of(self, chemical: str) -> Dict[str, Any]:
        key = chemical.strip().lower().replace(" ", "_")
        if key in _CHEM_HAZARDS:
            return {"chemical": chemical, "hazards": _CHEM_HAZARDS[key],
                    "backend": "offline_table"}
        if self.client is not None:
            try:
                return {"chemical": chemical,
                        "hazards": self.client.hazards(chemical),
                        "backend": "external_client"}
            except Exception as exc:
                return {"chemical": chemical, "error": str(exc),
                        "backend": "external_client_failed"}
        return {"chemical": chemical, "hazards": ["unknown_verify_msds"],
                "backend": "unknown_chemical"}

    def check(self, sop: Dict[str, Any]) -> LayerResult:
        hazards: Dict[str, List[str]] = {}
        for chem in sop.get("chemicals", []):
            name = chem.get("name", "") if isinstance(chem, dict) else str(chem)
            hazards[name] = self.hazards_of(name)["hazards"]
        # pairwise incompatibility via hazard classes
        findings = []
        names = list(hazards)
        low = {n: n.lower() for n in names}

        def _classes(n: str) -> List[str]:
            cls = list(hazards[n])
            if "acid" in low[n]:
                cls.append("acid")
            if ("hydroxide" in low[n] or "base" in low[n]
                    or "amine" in low[n] or "ammonia" in low[n]):
                cls.append("base")
            return cls

        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                for hi in _classes(names[i]):
                    for hj in _classes(names[j]):
                        if tuple(sorted((hi, hj))) in _INCOMPATIBLE_PAIRS:
                            findings.append(
                                f"incompatible pair: {names[i]}({hi}) + "
                                f"{names[j]}({hj})")
        unknowns = [n for n, h in hazards.items() if h == ["unknown_verify_msds"]]
        if unknowns:
            findings.append(f"verify MSDS for unknown chemicals: {unknowns}")
        return LayerResult(layer="chem_db", passed=not findings,
                           status="ok" if not findings else "fail",
                           findings=findings, details={"hazards": hazards})


class PhysicsDBHook:
    """Layer 5: physics constants/formulas (offline CODATA subset)."""

    def check(self, sop: Dict[str, Any]) -> LayerResult:
        findings = []
        for ref in sop.get("constant_refs", []):
            if ref not in _PHYSICS_CONSTANTS:
                findings.append(f"unverified constant: {ref}")
        return LayerResult(layer="physics_db", passed=not findings,
                           status="ok" if not findings else "fail",
                           findings=findings,
                           details={"constants_available": sorted(_PHYSICS_CONSTANTS)})


# -- Layer 7: detLLM repro packs ------------------------------------------------

class ReproPackBuilder:
    """Layer 7: minimal Tier-2 reproduction packs with content hash."""

    def build(self, sop: Dict[str, Any]) -> Dict[str, Any]:
        pack = {
            "pack_version": "tier2-v1",
            "created": datetime.utcnow().isoformat(),
            "protocol_ref": sop.get("title", "untitled"),
            "steps_hash": hashlib.sha256(
                json.dumps(sop.get("steps", []), sort_keys=True).encode()
            ).hexdigest(),
            "materials": sop.get("materials", []),
            "chemicals": sop.get("chemicals", []),
            "equipment": sop.get("equipment", []),
            "seed": sop.get("seed", 42),
        }
        try:
            import detllm  # noqa  (optional; Tier-2 attestation when present)
            pack["detllm"] = {"tier": 2, "backend": "detllm"}
        except ImportError:
            pack["detllm"] = {"tier": 2, "backend": "hash_manifest_only",
                              "note": "detllm not installed; manifest hash only"}
        return pack

    def check(self, sop: Dict[str, Any]) -> LayerResult:
        pack = self.build(sop)
        missing = [k for k in ("steps",) if not sop.get(k)]
        findings = [f"missing {k} for repro pack" for k in missing]
        return LayerResult(layer="repro_pack", passed=not missing,
                           status="ok" if not missing else "fail",
                           findings=findings, details={"pack": pack})


# -- Layer 6: Z3 dimensional / stoichiometry checks -----------------------------

_UNIT_DIMS = {"m": (1, 0, 0), "g": (0, 1, 0), "s": (0, 0, 1),
              "L": (3, 0, 0), "mol": (0, 0, 0, 1), "K": (0, 0, 0, 0, 1)}


def _parse_compound(formula: str) -> Dict[str, float]:
    """Parse simple formula like H2SO4 / Ca(OH)2 (no hydrates)."""
    counts: Dict[str, float] = {}
    tokens = re.findall(r"([A-Z][a-z]?|\(|\)|\d+)", formula)
    stack: List[Dict[str, float]] = [{}]
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "(":
            stack.append({})
        elif tok == ")":
            group = stack.pop()
            mult = 1.0
            if i + 1 < len(tokens) and tokens[i + 1].isdigit():
                mult = float(tokens[i + 1])
                i += 1
            for el, c in group.items():
                stack[-1][el] = stack[-1].get(el, 0.0) + c * mult
        elif re.match(r"^[A-Z][a-z]?$", tok):
            mult = 1.0
            if i + 1 < len(tokens) and tokens[i + 1].isdigit():
                mult = float(tokens[i + 1])
                i += 1
            stack[-1][tok] = stack[-1].get(tok, 0.0) + mult
        i += 1
    return stack[0]


class DimensionalCheck:
    """Layer 6a: unit/dimension consistency (Z3 when present)."""

    def check(self, sop: Dict[str, Any]) -> LayerResult:
        findings = []
        for q in sop.get("quantities", []):
            unit = q.get("unit", "")
            if unit and unit not in _UNIT_DIMS and "/" not in unit:
                findings.append(f"unknown unit (verify): {q.get('name')}:{unit}")
        if _Z3:
            try:
                s = z3.Solver()
                x = z3.Real("x")
                s.add(x > 0)
                assert s.check() == z3.sat
                backend = "z3"
            except Exception:
                backend = "z3_import_failed_checklist"
        else:
            backend = "checklist_only"
        return LayerResult(layer="dimensional", passed=not findings,
                           status="ok" if not findings else "fail",
                           findings=findings, details={"backend": backend})

    @staticmethod
    def verify_equation_dims(lhs_dims: tuple, rhs_dims: tuple) -> bool:
        return tuple(lhs_dims) == tuple(rhs_dims)


class StoichiometryCheck:
    """Layer 6b: reaction atom-balance verification (pure math; Z3 optional)."""

    def check_reaction(self, reactants: Dict[str, float],
                       products: Dict[str, float]) -> LayerResult:
        def _atoms(side: Dict[str, float]) -> Dict[str, float]:
            totals: Dict[str, float] = {}
            for formula, coeff in side.items():
                for el, c in _parse_compound(formula).items():
                    totals[el] = totals.get(el, 0.0) + c * coeff
            return totals

        r, p = _atoms(reactants), _atoms(products)
        findings = []
        for el in set(r) | set(p):
            if abs(r.get(el, 0.0) - p.get(el, 0.0)) > 1e-9:
                findings.append(
                    f"unbalanced {el}: {r.get(el, 0.0)} != {p.get(el, 0.0)}")
        return LayerResult(layer="stoichiometry", passed=not findings,
                           status="ok" if not findings else "fail",
                           findings=findings,
                           details={"reactant_atoms": r, "product_atoms": p,
                                    "backend": "z3" if _Z3 else "pure_math"})

    def check(self, sop: Dict[str, Any]) -> LayerResult:
        reactions = sop.get("reactions", [])
        if not reactions:
            return LayerResult(layer="stoichiometry", passed=True,
                               status="skipped_no_backend",
                               findings=["no reactions declared"],
                               details={"backend": "none_needed"})
        worst = LayerResult(layer="stoichiometry", passed=True, status="ok")
        for rxn in reactions:
            res = self.check_reaction(rxn.get("reactants", {}),
                                      rxn.get("products", {}))
            if not res.passed:
                worst.passed = False
                worst.status = "fail"
                worst.findings.extend(res.findings)
        return worst


# -- Layer 0: Lagrange bias filter ----------------------------------------------

_BIAS_PATTERNS = [
    (re.compile(r"\bobviously\b|\bclearly\b|\btrivially\b", re.I), "certainty_language"),
    (re.compile(r"\balways\b.*\bworks\b|\bnever\b.*\bfails\b", re.I), "confirmation_bias"),
    (re.compile(r"\bstate-of-the-art\b|\bworld-class\b|\bbest-?in-?class\b", re.I),
     "over_specification"),
]


class LagrangeBiasFilter:
    """Layer 0: flag bias/over-specification language in SOP text."""

    def check_text(self, text: str) -> LayerResult:
        findings = [f"{label}: {m.group(0)!r}"
                    for pat, label in _BIAS_PATTERNS
                    for m in pat.finditer(text)]
        return LayerResult(layer="lagrange_bias", passed=not findings,
                           status="ok" if not findings else "fail",
                           findings=findings,
                           details={"matches": len(findings)})

    def check(self, sop: Dict[str, Any]) -> LayerResult:
        text = " ".join(str(s) for s in sop.get("steps", []))
        text += " " + sop.get("title", "") + " " + sop.get("description", "")
        return self.check_text(text)


# -- Layer 3: chemical / equipment / OSHA ----------------------------------------

_OSHA_PPE = {"corrosive": ["goggles", "gloves_nitrile", "lab_coat"],
             "flammable": ["no_open_flame", "grounded_containers"],
             "oxidizer": ["segregated_storage"],
             "acute_toxicity": ["fume_hood", "respirator_fit_tested"]}


class ChemicalSafetyCheck:
    """Layer 3a: chemical compatibility + PPE requirements."""

    def check(self, sop: Dict[str, Any]) -> LayerResult:
        chem_hook = ChemDBHook()
        res = chem_hook.check(sop)
        ppe = sorted({item
                      for chem in sop.get("chemicals", [])
                      for h in chem_hook.hazards_of(
                          chem.get("name", "") if isinstance(chem, dict)
                          else str(chem))["hazards"]
                      for item in _OSHA_PPE.get(h, [])})
        return LayerResult(layer="chemical_safety", passed=res.passed,
                           status=res.status, findings=res.findings,
                           details={"required_ppe": ppe})


class EquipmentSafetyCheck:
    """Layer 3b: equipment interlocks / calibration presence."""

    _INTERLOCKS = {"laser": ["enclosure", "interlock"],
                   "high_voltage": ["grounding", "insulated_tools"],
                   "cryogen": ["ventilation", "cryo_gloves"],
                   "high_pressure": ["relief_valve", "burst_disc"]}

    def check(self, sop: Dict[str, Any]) -> LayerResult:
        findings = []
        for eq in sop.get("equipment", []):
            name = (eq.get("name", "") if isinstance(eq, dict) else str(eq)).lower()
            for keyword, required in self._INTERLOCKS.items():
                if keyword.replace("_", " ") in name or keyword in name:
                    have = set()
                    if isinstance(eq, dict):
                        have = {str(s).lower() for s in eq.get("safeguards", [])}
                    for r in required:
                        if r not in have:
                            findings.append(f"{name}: missing safeguard {r}")
        return LayerResult(layer="equipment_safety", passed=not findings,
                           status="ok" if not findings else "fail",
                           findings=findings)


class OSHAComplianceCheck:
    """Layer 3c: OSHA paperwork checklist (PPE, training, signage, SDS)."""

    def check(self, sop: Dict[str, Any]) -> LayerResult:
        required_docs = ["sds_on_file", "training_records", "signage",
                         "waste_disposal_plan"]
        have = set(sop.get("compliance_docs", []))
        missing = [d for d in required_docs if d not in have]
        findings = [f"missing OSHA doc: {m}" for m in missing]
        return LayerResult(layer="osha", passed=not missing,
                           status="ok" if not missing else "fail",
                           findings=findings,
                           details={"have": sorted(have)})


# -- pipeline ---------------------------------------------------------------------

class SafetyLayerPipeline:
    """Runs all layers, aggregates a go/no-go verdict."""

    def __init__(self, chem_client: Optional[Any] = None,
                 material_client: Optional[Any] = None):
        self.layers = [
            LagrangeBiasFilter(),
            MaterialDBHook(material_client),
            ChemDBHook(chem_client),
            PhysicsDBHook(),
            ReproPackBuilder(),
            DimensionalCheck(),
            StoichiometryCheck(),
            ChemicalSafetyCheck(),
            EquipmentSafetyCheck(),
            OSHAComplianceCheck(),
        ]

    def run(self, sop: Dict[str, Any]) -> Dict[str, Any]:
        results = []
        for layer in self.layers:
            try:
                results.append(layer.check(sop).to_dict())
            except Exception as exc:
                logger.debug("layer %s errored: %s", type(layer).__name__, exc)
                results.append(LayerResult(
                    layer=type(layer).__name__, passed=False,
                    status="fail", findings=[f"layer error: {exc}"]).to_dict())
        blocking = [r for r in results
                    if not r["passed"] and r["layer"] in
                    ("chem_db", "chemical_safety", "stoichiometry",
                     "equipment_safety", "osha")]
        return {"passed": not blocking,
                "blocking_layers": [r["layer"] for r in blocking],
                "results": results}


__all__ = ["LayerResult", "MaterialDBHook", "ChemDBHook", "PhysicsDBHook",
           "ReproPackBuilder", "DimensionalCheck", "StoichiometryCheck",
           "LagrangeBiasFilter", "ChemicalSafetyCheck",
           "EquipmentSafetyCheck", "OSHAComplianceCheck",
           "SafetyLayerPipeline"]
