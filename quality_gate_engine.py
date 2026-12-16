"""Top-level QualityGateEngine with ICR pattern learning + adaptive thresholds.

Implements ICR_CONFIGURATION_AND_SETUP_GUIDE §3.2/§4.2/§7.1/§10 and
ADDITIONAL_INTEGRATION_OPPORTUNITIES §1:

- ``icr_patterns``: historical pass/fail patterns keyed by content signature
- ``adaptive_thresholds``: per (content_type, quality_level) learned thresholds
- ``_assess_with_icr()``: predicts pass probability from history, adjusts thresholds
- ``store_icr_pattern() / adapt_threshold() / get_icr_statistics() /
  clear_icr_patterns()``: management API used by the ICR guide examples
- ``assess_quality()``: real multi-signal rule-based assessment (structure,
  length, markers) fused with ICR prediction. No LLM required.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

try:
    from constants import QUALITY_THRESHOLDS, QUALITY_LEVELS, CONTENT_TYPES
except ImportError:  # pragma: no cover
    try:
        from .constants import QUALITY_THRESHOLDS, QUALITY_LEVELS, CONTENT_TYPES  # type: ignore
    except ImportError:
        QUALITY_THRESHOLDS = {"minimal": 0.4, "standard": 0.6, "high": 0.75, "exceptional": 0.9}
        QUALITY_LEVELS = ("minimal", "standard", "high", "exceptional")
        CONTENT_TYPES = ("code", "text", "plan", "design", "general")

try:
    from exceptions import QualityGateError, ValidationError
except ImportError:  # pragma: no cover
    try:
        from .exceptions import QualityGateError, ValidationError  # type: ignore
    except ImportError:
        class QualityGateError(Exception):  # type: ignore
            pass

        class ValidationError(QualityGateError):  # type: ignore
            pass

try:
    from helpers import clamp, utcnow_iso
except ImportError:  # pragma: no cover
    try:
        from .helpers import clamp, utcnow_iso  # type: ignore
    except ImportError:
        def clamp(v, lo=0.0, hi=1.0):  # type: ignore
            return max(lo, min(hi, v))
        from datetime import datetime as _dt, timezone as _tz
        def utcnow_iso() -> str:  # type: ignore
            return _dt.now(_tz.utc).isoformat()

logger = logging.getLogger(__name__)


class QualityLevel(str, Enum):
    MINIMAL = "minimal"
    STANDARD = "standard"
    HIGH = "high"
    EXCEPTIONAL = "exceptional"


@dataclass
class QualityThreshold:
    level: str = "standard"
    threshold: float = 0.60
    content_type: str = "general"


@dataclass
class QualityAssessment:
    score: float
    passed: bool
    level: str
    content_type: str
    signals: Dict[str, float] = field(default_factory=dict)
    icr_adjusted: bool = False
    predicted_pass_probability: Optional[float] = None
    threshold_used: float = 0.60

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "passed": self.passed,
            "level": self.level,
            "content_type": self.content_type,
            "signals": self.signals,
            "icr_adjusted": self.icr_adjusted,
            "predicted_pass_probability": self.predicted_pass_probability,
            "threshold_used": self.threshold_used,
        }


_CODE_MARKERS = ("def ", "class ", "import ", "return", "{", "}", ";", "function", "=>")
_STRUCTURE_MARKERS = ("#", "##", "-", "*", "1.", "```")


def _rule_score(content: str, content_type: str) -> Dict[str, float]:
    """Compute interpretable quality signals in [0,1]."""
    text = content or ""
    length = len(text)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    n_lines = len(lines)

    # Length signal: saturates around 2000 chars.
    length_sig = clamp(length / 2000.0)

    # Structure signal: headings/lists/code fences or code markers.
    if content_type == "code":
        hits = sum(1 for m in _CODE_MARKERS if m in text)
        struct_sig = clamp(hits / 4.0)
    else:
        hits = sum(1 for m in _STRUCTURE_MARKERS if m in text)
        struct_sig = clamp((hits / 3.0 + min(n_lines / 20.0, 1.0)) / 2.0)

    # Density signal: unique-token ratio (penalizes trivial repetition).
    tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    if tokens:
        density_sig = clamp(len(set(tokens)) / max(len(tokens), 1) * 2.0)
    else:
        density_sig = 0.0

    # Penalty for emptiness / extreme shortness.
    if length < 20:
        length_sig *= 0.2
    return {"length": length_sig, "structure": struct_sig, "density": density_sig}


def _combine(signals: Dict[str, float], content_type: str) -> float:
    if content_type == "code":
        w = {"length": 0.25, "structure": 0.50, "density": 0.25}
    else:
        w = {"length": 0.35, "structure": 0.40, "density": 0.25}
    return clamp(sum(signals[k] * w[k] for k in w))


class QualityGateEngine:
    """Quality gate with ICR pattern learning and adaptive thresholds."""

    def __init__(self, threshold_manager: Any = None, enable_icr: bool = True,
                 max_patterns: int = 500, min_patterns_for_adaptation: int = 5):
        self.threshold_manager = threshold_manager
        self.enable_icr = bool(enable_icr)
        self.max_patterns = max(1, int(max_patterns))
        self.min_patterns_for_adaptation = max(1, int(min_patterns_for_adaptation))
        self.icr_patterns: Dict[str, Dict[str, Any]] = {}
        self.adaptive_thresholds: Dict[str, float] = {}
        self._lock = threading.RLock()
        self._assessments = 0

    # -- thresholds --
    def _base_threshold(self, quality_level: str) -> float:
        if self.threshold_manager is not None:
            try:
                t = self.threshold_manager.get_threshold(quality_level)
                if isinstance(t, (int, float)):
                    return float(t)
            except Exception:
                pass
        key = (quality_level or "standard").lower()
        return float(QUALITY_THRESHOLDS.get(key, 0.60))

    def _adaptive_key(self, content_type: str, quality_level: str) -> str:
        return f"{content_type}:{quality_level}"

    def adapt_threshold(self, threshold: float, content_type: str = "general",
                        quality_level: str = "standard",
                        complexity_score: Optional[float] = None) -> float:
        """Adjust a threshold using learned ICR history (guide §7.1 pattern)."""
        key = self._adaptive_key(content_type, quality_level)
        with self._lock:
            learned = self.adaptive_thresholds.get(key)
        if learned is None or not self.enable_icr:
            base = float(threshold)
        else:
            # Blend base with learned threshold (trust grows with pattern count).
            n = len(self.icr_patterns)
            alpha = clamp(n / 50.0, 0.1, 0.6)
            base = (1 - alpha) * float(threshold) + alpha * learned
        if complexity_score is not None:
            try:
                c = clamp(float(complexity_score) / 10.0)
                base += (c - 0.5) * 0.10  # harder content -> slightly higher bar
            except (TypeError, ValueError):
                pass
        return clamp(base, 0.05, 0.99)

    # -- ICR --
    @staticmethod
    def _pattern_key(content: str, content_type: str, quality_level: str) -> str:
        h = hashlib.sha256(f"{content_type}:{quality_level}:{content[:2000]}".encode()).hexdigest()
        return h[:16]

    def store_icr_pattern(self, assessments: Any, report: Any = None,
                          solution_context: Optional[Dict[str, Any]] = None) -> str:
        """Persist one assessment outcome as an ICR pattern; update adaptive thresholds."""
        ctx = solution_context or {}
        content_type = str(ctx.get("content_type", "general"))
        quality_level = str(ctx.get("quality_level", "standard"))
        if isinstance(assessments, QualityAssessment):
            score, passed = assessments.score, assessments.passed
        elif isinstance(assessments, dict):
            score = float(assessments.get("score", 0.0))
            passed = bool(assessments.get("passed", score >= 0.6))
        else:
            score, passed = 0.0, False
        key = self._pattern_key(str(report or score), content_type, quality_level)
        with self._lock:
            self.icr_patterns[key] = {
                "score": score,
                "passed": passed,
                "content_type": content_type,
                "quality_level": quality_level,
                "timestamp": utcnow_iso(),
                "context": ctx,
            }
            # Evict oldest if over capacity.
            while len(self.icr_patterns) > self.max_patterns:
                oldest = next(iter(self.icr_patterns))
                del self.icr_patterns[oldest]
            # Recompute adaptive threshold for this bucket.
            bucket = [p for p in self.icr_patterns.values()
                      if p["content_type"] == content_type and p["quality_level"] == quality_level]
            if len(bucket) >= self.min_patterns_for_adaptation:
                passes = [p["score"] for p in bucket if p["passed"]]
                base = self._base_threshold(quality_level)
                if passes:
                    # Target: threshold that ~80% of historical passes clear.
                    passes_sorted = sorted(passes)
                    idx = max(0, int(len(passes_sorted) * 0.2) - 1)
                    learned = clamp((passes_sorted[idx] + base) / 2.0, 0.05, 0.99)
                else:
                    learned = clamp(base + 0.05, 0.05, 0.99)  # nothing passes -> raise bar slightly
                self.adaptive_thresholds[self._adaptive_key(content_type, quality_level)] = learned
        return key

    def _assess_with_icr(self, content: str, thresholds: QualityThreshold) -> Dict[str, Any]:
        """Predict pass probability from historical ICR patterns for this bucket."""
        with self._lock:
            bucket = [p for p in self.icr_patterns.values()
                      if p["content_type"] == thresholds.content_type
                      and p["quality_level"] == thresholds.level]
            learned = self.adaptive_thresholds.get(
                self._adaptive_key(thresholds.content_type, thresholds.level))
        if len(bucket) < self.min_patterns_for_adaptation:
            return {"predicted_probability": None, "adjusted_threshold": thresholds.threshold,
                    "patterns_used": len(bucket), "confident": False}
        # Similarity-weighted: patterns whose context length is close count more.
        weights, passes = [], []
        for p in bucket:
            ctx_len = len(str(p.get("context", {})))
            w = 1.0 / (1.0 + abs(len(content) - ctx_len * 20) / 2000.0)
            weights.append(w)
            passes.append(1.0 if p["passed"] else 0.0)
        prob = sum(w * x for w, x in zip(weights, passes)) / max(sum(weights), 1e-9)
        adjusted = self.adapt_threshold(thresholds.threshold, thresholds.content_type,
                                        thresholds.level)
        _ = learned  # recorded in stats; threshold blend handled in adapt_threshold
        return {"predicted_probability": clamp(prob), "adjusted_threshold": adjusted,
                "patterns_used": len(bucket), "confident": True}

    # -- main API --
    def assess_quality(self, content: str, content_type: str = "general",
                       quality_level: str = "standard",
                       complexity_score: Optional[float] = None) -> QualityAssessment:
        if not isinstance(content, str):
            raise ValidationError("content must be a string")
        content_type = (content_type or "general").lower()
        quality_level = (quality_level or "standard").lower()
        if quality_level not in QUALITY_LEVELS:
            quality_level = "standard"
        signals = _rule_score(content, content_type)
        score = _combine(signals, content_type)
        threshold = self._base_threshold(quality_level)
        icr_used = False
        pred: Optional[float] = None
        if self.enable_icr:
            icr = self._assess_with_icr(
                content, QualityThreshold(level=quality_level, threshold=threshold,
                                         content_type=content_type))
            pred = icr["predicted_probability"]
            if icr["confident"]:
                threshold = icr["adjusted_threshold"]
                icr_used = True
                # Fuse rule score with ICR prediction (rules dominate until lots of data).
                n = icr["patterns_used"]
                alpha = clamp(n / 100.0, 0.05, 0.35)
                score = clamp((1 - alpha) * score + alpha * float(pred or 0.0))
        passed = score >= threshold
        with self._lock:
            self._assessments += 1
        return QualityAssessment(score=round(score, 4), passed=passed, level=quality_level,
                                 content_type=content_type, signals=signals,
                                 icr_adjusted=icr_used,
                                 predicted_pass_probability=pred,
                                 threshold_used=round(threshold, 4))

    # Backwards-compatible alias used by older call sites.
    def assess(self, *args: Any, **kwargs: Any) -> QualityAssessment:
        return self.assess_quality(*args, **kwargs)

    def get_icr_statistics(self) -> Dict[str, Any]:
        with self._lock:
            patterns = list(self.icr_patterns.values())
            total = len(patterns)
            passed = sum(1 for p in patterns if p["passed"])
            by_type: Dict[str, int] = {}
            for p in patterns:
                by_type[p["content_type"]] = by_type.get(p["content_type"], 0) + 1
            return {
                "total_patterns": total,
                "passed": passed,
                "failed": total - passed,
                "pass_rate": (passed / total) if total else 0.0,
                "confidence": clamp(total / 50.0),
                "by_content_type": by_type,
                "adaptive_thresholds": dict(self.adaptive_thresholds),
                "assessments": self._assessments,
                "icr_enabled": self.enable_icr,
            }

    def clear_icr_patterns(self) -> int:
        with self._lock:
            n = len(self.icr_patterns)
            self.icr_patterns.clear()
            self.adaptive_thresholds.clear()
            return n


__all__ = ["QualityLevel", "QualityThreshold", "QualityAssessment", "QualityGateEngine"]
