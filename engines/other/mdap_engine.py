from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from llm_utils import _compose_messages, _request_openai_compatible_chat
from workflow_structures import ModelConfig, Team

# Scaling-law analytics (pure, offline). Import guarded so the engine is usable
# even if maker_scaling is not on sys.path (it lives in the same flat package).
try:
    from maker_scaling import (
        step_success_probability,
        full_task_success_probability,
        required_k_for_reliability,
        expected_votes_per_step,
        expected_cost,
        parallelization_factor,
    )
    SCALING_AVAILABLE = True
except ImportError:  # pragma: no cover - only when module missing
    SCALING_AVAILABLE = False

# Optional richer correlated-error detection via the project's red-flagging system.
# Guarded so mdap_engine never hard-depends on reliability/*.
try:
    from reliability.enhanced_redflagger import EnhancedRedflagger as _EnhancedRedflagger
    ENHANCED_REDFLAG_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _EnhancedRedflagger = None
    ENHANCED_REDFLAG_AVAILABLE = False

# A voter is a backend-agnostic callable returning (raw_text, candidate).
Voter = Callable[[str, Optional[str], Optional[Dict[str, Any]], "MDAPStep"], Tuple[str, Any]]

# **ACTUAL INTEGRATION**: Alerting and knowledge for MDAP operations
try:
    from alerting_system import get_alert_manager, AlertSeverity
    ALERTING_AVAILABLE = True
except ImportError:
    ALERTING_AVAILABLE = False

try:
    from knowledge_engine.enterprise_knowledge_engine import get_knowledge_engine, KnowledgeArtifact
    KNOWLEDGE_AVAILABLE = True
except ImportError:
    KNOWLEDGE_AVAILABLE = False

try:
    from adaptive_strategy_selector import StrategyPerformanceTracker, StrategyPerformanceData
    ADAPTIVE_AVAILABLE = True
except ImportError:
    ADAPTIVE_AVAILABLE = False

# SECURITY: Input validation helpers to prevent injection attacks
def _validate_string_input(value: Any, name: str, max_length: int = 10000) -> str:
    """
    Validate string input to prevent injection attacks.
    
    Args:
        value: The input value to validate
        name: Name of the field for error messages
        max_length: Maximum allowed length
        
    Returns:
        str: Validated string value
        
    Raises:
        TypeError: If value is not a string
        ValueError: If value contains suspicious patterns
    """
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    
    if len(value) > max_length:
        raise ValueError(f"{name} exceeds maximum length of {max_length} characters")
    
    # Check for null bytes
    if '\x00' in value:
        raise ValueError(f"{name} contains null bytes")
    
    return value


def _validate_id_string(value: str, name: str) -> str:
    """
    Validate ID string to ensure it only contains safe characters.
    
    Args:
        value: The ID string to validate
        name: Name of the field for error messages
        
    Returns:
        str: Validated ID string
    """
    value = _validate_string_input(value, name, max_length=256)
    
    # IDs should only contain alphanumeric, underscore, hyphen, and dot
    if not re.match(r'^[a-zA-Z0-9_.\-:]+$', value):
        raise ValueError(f"{name} contains invalid characters. Only alphanumeric, underscore, hyphen, colon, and dot are allowed: {value[:50]}")
    
    return value

logger = logging.getLogger(__name__)


def _approx_token_count(text: str) -> int:
    if not text:
        return 0
    return max(1, int(len(text) / 4))


def _safe_json_loads(payload: str) -> Tuple[Optional[Any], Optional[str]]:
    try:
        return json.loads(payload), None
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return None, str(exc)


def validate_schema(candidate: Any, schema: Optional[Dict[str, Any]]) -> Tuple[bool, List[str]]:
    if schema is None:
        return True, []

    errors: List[str] = []
    schema_type = schema.get("type")

    if schema_type == "object":
        if not isinstance(candidate, dict):
            return False, ["candidate is not an object"]
        required = schema.get("required", [])
        for key in required:
            if key not in candidate:
                errors.append(f"missing required key: {key}")
        properties = schema.get("properties", {})
        for key, prop in properties.items():
            if key in candidate and "type" in prop:
                if not _matches_type(candidate[key], prop["type"]):
                    errors.append(f"key {key} expected {prop['type']}")
    elif schema_type == "array":
        if not isinstance(candidate, list):
            errors.append("candidate is not an array")
    elif schema_type and not _matches_type(candidate, schema_type):
        errors.append(f"candidate expected type {schema_type}")

    return len(errors) == 0, errors


def _matches_type(value: Any, schema_type: str) -> bool:
    if schema_type == "string":
        return isinstance(value, str)
    if schema_type == "number":
        return isinstance(value, (int, float))
    if schema_type == "integer":
        return isinstance(value, int)
    if schema_type == "boolean":
        return isinstance(value, bool)
    if schema_type == "object":
        return isinstance(value, dict)
    if schema_type == "array":
        return isinstance(value, list)
    return True


def canonicalize_candidate(candidate: Any) -> str:
    if isinstance(candidate, (dict, list)):
        return json.dumps(candidate, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return str(candidate).strip()


def candidate_confidence(candidate: Any, default: float = 0.5) -> float:
    if isinstance(candidate, dict):
        value = candidate.get("confidence")
        if isinstance(value, (int, float)):
            return float(value)
    return default


@dataclass
class RedFlagRules:
    max_tokens: int = 750
    max_characters: Optional[int] = 6000
    blocked_patterns: List[str] = field(default_factory=list)
    min_confidence: float = 0.2
    require_schema_match: bool = True


class RedFlagger:
    def __init__(self, rules: RedFlagRules):
        self.rules = rules

    def is_flagged(self, raw_text: str, candidate: Any, schema: Optional[Dict[str, Any]]) -> Tuple[bool, List[str]]:
        reasons: List[str] = []

        if raw_text is None or raw_text.strip() == "":
            reasons.append("empty_response")
            return True, reasons

        if self.rules.max_characters and len(raw_text) > self.rules.max_characters:
            reasons.append("response_too_long")

        if self.rules.max_tokens and _approx_token_count(raw_text) > self.rules.max_tokens:
            reasons.append("token_limit_exceeded")

        for pattern in self.rules.blocked_patterns:
            if re.search(pattern, raw_text, re.IGNORECASE):
                reasons.append(f"blocked_pattern:{pattern}")

        if schema is not None and self.rules.require_schema_match:
            is_valid, errors = validate_schema(candidate, schema)
            if not is_valid:
                reasons.extend(errors)

        if candidate_confidence(candidate) < self.rules.min_confidence:
            reasons.append("low_confidence")

        return len(reasons) > 0, reasons


@dataclass
class MDAPStep:
    def __post_init__(self):
        """Validate inputs after initialization to prevent injection attacks."""
        # Validate step_id
        self.step_id = _validate_id_string(self.step_id, "step_id")
        
        # Validate prompt (allow more characters but check length and null bytes)
        self.prompt = _validate_string_input(self.prompt, "prompt", max_length=50000)
        
        # Validate task_type
        self.task_type = _validate_string_input(self.task_type, "task_type", max_length=100)
        
        # Validate system_prompt if provided
        if self.system_prompt is not None:
            self.system_prompt = _validate_string_input(self.system_prompt, "system_prompt", max_length=50000)
    
    step_id: str
    prompt: str
    expected_schema: Optional[Dict[str, Any]] = None
    task_type: str = "general"
    priority: int = 0
    system_prompt: Optional[str] = None
    temperature_override: Optional[float] = None
    max_tokens_override: Optional[int] = None
    stop_sequences: Optional[List[str]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MDAPTask:
    def __post_init__(self):
        """Validate inputs after initialization to prevent injection attacks."""
        # Validate task_id
        self.task_id = _validate_id_string(self.task_id, "task_id")
        
        # Validate description
        self.description = _validate_string_input(self.description, "description", max_length=10000)
        
        # Validate steps is a list
        if not isinstance(self.steps, list):
            raise TypeError(f"steps must be a list, got {type(self.steps).__name__}")
    
    task_id: str
    description: str
    steps: List[MDAPStep]
    max_retries: int = 2
    target_success_rate: float = 0.95
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MDAPConfig:
    k_min: int = 2
    k_max: int = 8
    max_votes_per_step: int = 50
    timeout_seconds: int = 60
    red_flag_rules: RedFlagRules = field(default_factory=RedFlagRules)
    fallback_policy: str = "escalate_then_best_effort"
    cache_ttl_seconds: Optional[int] = None
    cache_max_size: int = 5000
    use_enhanced_redflag: bool = False
    # GAP-B: adapt k from observed success/complexity (AdaptiveThresholdManager).
    adaptive_k: bool = False


@dataclass
class MDAPVoteResult:
    winner: Optional[Any]
    votes: Dict[str, int]
    red_flags: int
    confidence: float
    attempts: int
    duration_seconds: float
    flagged_reasons: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


@dataclass
class MDAPStepResult:
    step_id: str
    vote_result: MDAPVoteResult
    status: str
    retries: int


@dataclass
class MDAPRunResult:
    task_id: str
    step_results: Dict[str, MDAPStepResult]
    metrics: Dict[str, Any]


class MDAPCache:
    def __init__(self, max_size: int, ttl_seconds: int):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._access: Dict[str, float] = {}
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[Any]:
        now = time.time()
        entry = self._cache.get(key)
        if not entry:
            self._misses += 1
            return None
        if now - entry["timestamp"] > self.ttl_seconds:
            self._cache.pop(key, None)
            self._access.pop(key, None)
            self._misses += 1
            return None
        self._access[key] = now
        self._hits += 1
        return entry["value"]

    def get_stats(self) -> Dict[str, Any]:
        total = self._hits + self._misses
        return {
            "hit_rate": (self._hits / total) if total > 0 else 0.0,
            "hit_count": self._hits,
            "miss_count": self._misses,
            "cache_size": len(self._cache),
            "max_size": self.max_size,
        }

    def set(self, key: str, value: Any):
        if len(self._cache) >= self.max_size:
            self._evict_lru()
        self._cache[key] = {"value": value, "timestamp": time.time()}
        self._access[key] = time.time()

    def _evict_lru(self):
        if not self._access:
            return
        # Safe min() with check for empty dict
        try:
            lru_key = min(self._access, key=self._access.get)
        except ValueError:
            return  # Empty access dict, nothing to evict
        self._cache.pop(lru_key, None)
        self._access.pop(lru_key, None)


class AgentSelector:
    def __init__(self, team: Team, rng: Optional[random.Random] = None):
        self.team = team
        self.rng = rng or random.Random()

    def select(self, step: MDAPStep) -> ModelConfig:
        members = self.team.members
        if not members:
            raise ValueError("Team has no members")

        weights: List[float] = []
        for member in members:
            weight = 1.0
            if step.task_type and member.problem_type_specialization:
                if step.task_type in member.problem_type_specialization:
                    weight += 1.0
            if member.performance_metrics and "success_rate" in member.performance_metrics:
                weight *= max(0.1, member.performance_metrics["success_rate"])
            weights.append(weight)

        total = sum(weights)
        if total <= 0:
            # Fix: Check if members list is empty before accessing [0]
            if not members:
                raise ValueError("Cannot select agent from empty team: no members available")
            return members[0]

        pick = self.rng.uniform(0, total)
        cumulative = 0.0
        for member, weight in zip(members, weights):
            cumulative += weight
            if cumulative >= pick:
                return member
        return members[-1]


class MDAPOrchestrator:
    def __init__(self, team: Team, config: MDAPConfig, voter: Optional[Voter] = None):
        self.team = team
        self.config = config
        self.selector = AgentSelector(team)
        self._adaptive = (
            AdaptiveThresholdManager(initial_k=config.k_min, min_k=config.k_min, max_k=config.k_max)
            if getattr(config, "adaptive_k", False) else None
        )
        self.red_flagger = RedFlagger(config.red_flag_rules)
        self.cache = None
        if config.cache_ttl_seconds:
            self.cache = MDAPCache(config.cache_max_size, config.cache_ttl_seconds)
        self.metrics = {
            "steps_completed": 0,
            "steps_failed": 0,
            "red_flags": 0,
            "votes_cast": 0
        }
        # Backend-agnostic voter (paper: "relatively small non-reasoning models
        # suffice"). Default = OpenAI-compatible LLM call. Injected voters let the
        # orchestrator run offline (mock/deterministic) and remain fully generic.
        self.voter: Voter = voter if voter is not None else self._default_voter

        # Optional richer correlated-error detection (exceeds paper: integrates the
        # project's EnhancedRedflagger in addition to the core RedFlagger).
        self._enhanced_redflagger = None
        if config.use_enhanced_redflag and ENHANCED_REDFLAG_AVAILABLE:
            try:
                self._enhanced_redflagger = _EnhancedRedflagger()
            except Exception:
                self._enhanced_redflagger = None

    def execute_task(self, task: MDAPTask) -> MDAPRunResult:
        step_results: Dict[str, MDAPStepResult] = {}
        for step in task.steps:
            result = self._execute_step_with_retries(step, task)
            step_results[step.step_id] = result
            if result.status == "success":
                self.metrics["steps_completed"] += 1
            else:
                self.metrics["steps_failed"] += 1

        return MDAPRunResult(task_id=task.task_id, step_results=step_results, metrics=self.metrics.copy())

    def _execute_step_with_retries(self, step: MDAPStep, task: MDAPTask) -> MDAPStepResult:
        retries = 0
        vote_result = self._execute_step(step, task)
        while vote_result.winner is None and retries < task.max_retries:
            retries += 1
            vote_result = self._execute_step(step, task)

        status = "success" if vote_result.winner is not None else "failure"
        _adaptive = getattr(self, "_adaptive", None)
        if _adaptive is not None:
            _adaptive.update_threshold({
                "success": status == "success",
                "confidence": vote_result.confidence,
                "complexity": 5.0 + float(step.priority),
            })
        return MDAPStepResult(step_id=step.step_id, vote_result=vote_result, status=status, retries=retries)

    def _execute_step(self, step: MDAPStep, task: MDAPTask) -> MDAPVoteResult:
        start = time.time()
        votes: Dict[str, int] = {}
        red_flags = 0
        attempts = 0
        flagged_reasons: List[str] = []
        errors: List[str] = []
        k_value = self._compute_k_value(step, task)
        cache_key = self._cache_key(step, task)

        if self.cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return MDAPVoteResult(
                    winner=cached,
                    votes={canonicalize_candidate(cached): 1},
                    red_flags=0,
                    confidence=1.0,
                    attempts=0,
                    duration_seconds=0.0
                )

        while attempts < self.config.max_votes_per_step:
            if time.time() - start > self.config.timeout_seconds:
                errors.append("timeout")
                break

            raw_text, candidate = self._sample_candidate(step)
            attempts += 1
            self.metrics["votes_cast"] += 1

            is_flagged, reasons = self.red_flagger.is_flagged(raw_text, candidate, step.expected_schema)
            if is_flagged:
                red_flags += 1
                self.metrics["red_flags"] += 1
                flagged_reasons.extend(reasons)
                continue

            # (EXCEED) Optional richer correlated-error detection via the project's
            # EnhancedRedflagger. Paper core signal: malformed/structurally
            # inconsistent outputs correlate with deeper reasoning errors and must
            # be discarded BEFORE voting to decorrelate errors.
            if self._enhanced_flag(raw_text):
                red_flags += 1
                self.metrics["red_flags"] += 1
                flagged_reasons.append("enhanced_redflag")
                continue

            candidate_key = canonicalize_candidate(candidate)
            votes[candidate_key] = votes.get(candidate_key, 0) + 1

            if self._has_k_ahead(votes, k_value):
                winner_key = max(votes, key=votes.get)
                winner = self._decode_vote(winner_key)
                confidence = votes[winner_key] / max(1, sum(votes.values()))
                if self.cache:
                    self.cache.set(cache_key, winner)
                return MDAPVoteResult(
                    winner=winner,
                    votes=votes,
                    red_flags=red_flags,
                    confidence=confidence,
                    attempts=attempts,
                    duration_seconds=time.time() - start,
                    flagged_reasons=flagged_reasons,
                    errors=errors
                )

        return self._fallback_result(step, task, votes, red_flags, attempts, start, flagged_reasons, errors)

    def _fallback_result(
        self,
        step: MDAPStep,
        task: MDAPTask,
        votes: Dict[str, int],
        red_flags: int,
        attempts: int,
        start: float,
        flagged_reasons: List[str],
        errors: List[str]
    ) -> MDAPVoteResult:
        if self.config.fallback_policy != "escalate_then_best_effort":
            return MDAPVoteResult(
                winner=None,
                votes=votes,
                red_flags=red_flags,
                confidence=0.0,
                attempts=attempts,
                duration_seconds=time.time() - start,
                flagged_reasons=flagged_reasons,
                errors=errors
            )

        if votes:
            winner_key = max(votes, key=votes.get)
            winner = self._decode_vote(winner_key)
            confidence = votes[winner_key] / max(1, sum(votes.values()))
            return MDAPVoteResult(
                winner=winner,
                votes=votes,
                red_flags=red_flags,
                confidence=confidence,
                attempts=attempts,
                duration_seconds=time.time() - start,
                flagged_reasons=flagged_reasons,
                errors=errors
            )

        return MDAPVoteResult(
            winner=None,
            votes=votes,
            red_flags=red_flags,
            confidence=0.0,
            attempts=attempts,
            duration_seconds=time.time() - start,
            flagged_reasons=flagged_reasons,
            errors=errors
        )

    def _sample_candidate(self, step: MDAPStep) -> Tuple[str, Any]:
        """Obtain one candidate via the (injectable) voter.

        The voter callable returns ``(raw_text, candidate)``. The default voter
        performs the OpenAI-compatible LLM call and parses the response. Injected
        voters (mock/deterministic) bypass the LLM entirely, making MDAP generic
        and testable offline.
        """
        system_prompt = self._system_prompt_for_step(step)
        user_prompt = self._user_prompt_for_step(step)
        raw_text, candidate = self.voter(user_prompt, system_prompt, step.expected_schema, step)
        return raw_text, candidate

    def _default_voter(self, prompt: str, system_prompt: str | None,
                       expected_schema: Optional[Dict[str, Any]], step: MDAPStep) -> Tuple[str, Any]:
        """Default voter: OpenAI-compatible LLM call + response parsing."""
        agent = self.selector.select(step)
        sys_prompt = system_prompt or self._system_prompt_for_step(step)
        messages = _compose_messages(sys_prompt, prompt)

        response = _request_openai_compatible_chat(
            api_key=agent.api_key,
            base_url=agent.api_base,
            model=agent.model_id,
            messages=messages,
            temperature=step.temperature_override or agent.temperature,
            top_p=agent.top_p,
            frequency_penalty=agent.frequency_penalty,
            presence_penalty=agent.presence_penalty,
            max_tokens=step.max_tokens_override or agent.max_tokens,
            seed=agent.seed,
            stop_sequences=step.stop_sequences or agent.stop_sequences,
            logprobs=agent.logprobs,
            top_logprobs=agent.top_logprobs,
            response_format=agent.response_format,
            stream=agent.stream,
            user=agent.user,
            reasoning_effort=agent.reasoning_effort,
            max_retries=agent.max_retries,
            timeout=agent.timeout,
            organization=agent.organization,
            response_model=agent.response_model,
            tools=agent.tools,
            tool_choice=agent.tool_choice,
            system_fingerprint=agent.system_fingerprint,
            deployment_id=agent.deployment_id,
            encoding_format=agent.encoding_format,
            max_input_tokens=agent.max_input_tokens,
            stop_token=agent.stop_token,
            best_of=agent.best_of,
            logprobs_offset=agent.logprobs_offset,
            suffix=agent.suffix,
            presence_penalty_range=agent.presence_penalty_range,
            frequency_penalty_range=agent.frequency_penalty_range,
            stop_token_id=agent.stop_token_id,
            response_json_format=agent.response_json_format,
            max_output_tokens=agent.max_output_tokens,
            stream_options=agent.stream_options,
            logprobs_type=agent.logprobs_type,
            top_k=agent.top_k,
            repetition_penalty=agent.repetition_penalty,
            length_penalty=agent.length_penalty,
            early_stopping=agent.early_stopping,
            num_beams=agent.num_beams,
            do_sample=agent.do_sample,
            temperature_fallback=agent.temperature_fallback,
            top_p_fallback=agent.top_p_fallback,
            max_time=agent.max_time,
            return_full_text=agent.return_full_text,
            tokenizer_config=agent.tokenizer_config,
            model_kwargs=agent.model_kwargs
        )

        raw_text = response or ""
        candidate = self._parse_candidate(raw_text, expected_schema)
        return raw_text, candidate

    def _enhanced_flag(self, raw_text: str) -> bool:
        """Return True if the EnhancedRedflagger flags this response.

        Used only when ``config.use_enhanced_redflag`` is set and the module is
        importable. Always returns False otherwise (guarded, never raises).
        """
        if self._enhanced_redflagger is None or not raw_text:
            return False
        try:
            flags = self._enhanced_redflagger.scan(raw_text)
            return bool(flags)
        except Exception:
            return False

    def _parse_candidate(self, raw_text: str, schema: Optional[Dict[str, Any]]) -> Any:
        stripped = raw_text.strip()
        if not stripped:
            return {}

        expects_json = schema is not None and schema.get("type") in ("object", "array")
        looks_like_json = stripped.startswith("{") or stripped.startswith("[")
        if expects_json or looks_like_json:
            parsed, error = _safe_json_loads(stripped)
            if parsed is not None:
                return parsed
            logger.warning("Failed to parse JSON candidate: %s", error)
            return {"raw": raw_text, "parse_error": error}
        return stripped

    def _system_prompt_for_step(self, step: MDAPStep) -> str:
        if step.system_prompt:
            return step.system_prompt

        system_map = {
            "content_analysis": getattr(self.team, "content_analysis_system_prompt", None),
            "decomposition": getattr(self.team, "decomposition_system_prompt", None),
            "solve": getattr(self.team, "solver_system_prompt", None),
            "patch": getattr(self.team, "patcher_system_prompt", None),
            "assemble": getattr(self.team, "assembler_system_prompt", None),
            "red_team": getattr(self.team, "red_team_system_prompt", None),
            "gold_team": getattr(self.team, "gold_team_system_prompt", None)
        }
        return system_map.get(step.task_type) or "You are a specialized AI agent. Follow the instructions precisely."

    def _user_prompt_for_step(self, step: MDAPStep) -> str:
        template_map = {
            "content_analysis": getattr(self.team, "content_analysis_user_prompt_template", None),
            "decomposition": getattr(self.team, "decomposition_user_prompt_template", None),
            "solve": getattr(self.team, "solver_user_prompt_template", None),
            "patch": getattr(self.team, "patcher_user_prompt_template", None),
            "assemble": getattr(self.team, "assembler_user_prompt_template", None),
            "red_team": getattr(self.team, "red_team_user_prompt_template", None),
            "gold_team": getattr(self.team, "gold_team_user_prompt_template", None)
        }
        template = template_map.get(step.task_type)
        if template and "{prompt}" in template:
            return template.format(prompt=step.prompt)
        return step.prompt

    def _has_k_ahead(self, votes: Dict[str, int], k_value: int) -> bool:
        if not votes:
            return False
        winner = max(votes, key=votes.get)
        winner_count = votes[winner]
        max_other = max((count for key, count in votes.items() if key != winner), default=0)
        return winner_count >= max_other + k_value

    def _compute_k_value(self, step: MDAPStep, task: MDAPTask) -> int:
        if getattr(self.config, "adaptive_k", False) and getattr(self, "_adaptive", None) is not None:
            return self._adaptive.get_optimal_k_for_task(5.0 + float(step.priority), step.task_type or "general")
        base_k = max(self.config.k_min, min(self.config.k_max, int(1 + step.priority)))
        if task.target_success_rate >= 0.98:
            base_k = min(self.config.k_max, base_k + 1)
        return base_k

    def _decode_vote(self, vote_key: str) -> Any:
        candidate, error = _safe_json_loads(vote_key)
        if candidate is not None:
            return candidate
        return vote_key

    def _cache_key(self, step: MDAPStep, task: MDAPTask) -> str:
        payload = f"{task.task_id}:{step.step_id}:{step.prompt}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    # =========================================================================
    # ACTUAL INTEGRATION METHODS - Alerting, knowledge, and adaptive for MDAP
    # =========================================================================

    def _trigger_mdap_alerts(
        self,
        task_id: str,
        success: bool,
        error: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """**ACTUAL INTEGRATION**: Trigger alerts for MDAP failures."""
        if not ALERTING_AVAILABLE:
            return

        try:
            alert_manager = get_alert_manager()

            if not success:
                severity = AlertSeverity.HIGH

                alert_manager.create_alert(
                    title=f"MDAP Task Failed: {task_id}",
                    description=f"MDAP task '{task_id}' failed. " + (f"Error: {error}" if error else ""),
                    severity=severity.value,
                    source="mdap_engine",
                    component="mdap",
                    metadata=metadata or {}
                )

        except Exception as e:
            logging.error(f"Failed to trigger MDAP alert: {e}")

    def _extract_mdap_knowledge(
        self,
        task_id: str,
        result: 'MDAPRunResult'
    ) -> bool:
        """**ACTUAL INTEGRATION**: Extract MDAP execution knowledge to knowledge engine."""
        if not KNOWLEDGE_AVAILABLE:
            return False

        try:
            knowledge_engine = get_knowledge_engine()

            artifact = KnowledgeArtifact(
                artifact_id=f"mdap_{task_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                artifact_type="mdap_execution",
                source_component="mdap_engine",
                title=f"MDAP Execution: {task_id}",
                content={
                    "task_id": task_id,
                    "metrics": result.metrics,
                    "timestamp": datetime.now().isoformat()
                },
                metadata={
                    "steps_completed": result.metrics.get("steps_completed", 0),
                    "steps_failed": result.metrics.get("steps_failed", 0)
                },
                tags=["mdap", "multi_agent", "voting"]
            )

            knowledge_engine.store_artifact(artifact)
            logging.debug(f"Extracted MDAP knowledge for {task_id}")
            return True

        except Exception as e:
            logging.error(f"Failed to extract MDAP knowledge: {e}")
            return False

    def _track_mdap_performance(
        self,
        task_id: str,
        success: bool,
        execution_time: float
    ):
        """**ACTUAL INTEGRATION**: Track MDAP performance in adaptive selector."""
        if not ADAPTIVE_AVAILABLE:
            return

        try:
            tracker = StrategyPerformanceTracker()

            performance_data = StrategyPerformanceData(
                strategy_name=f"mdap_{self.team.name}",
                success_count=1 if success else 0,
                failure_count=0 if success else 1,
                average_quality=1.0 if success else 0.0,
                last_used=datetime.now(),
                total_attempts=1
            )

            if hasattr(tracker, 'performance_history'):
                tracker.performance_history.append(performance_data)
                logging.debug(f"Tracked MDAP performance: {task_id}")

        except Exception as e:
            logging.error(f"Failed to track MDAP performance: {e}")

    def execute_task(self, task: MDAPTask) -> MDAPRunResult:
        """Execute task with integrations."""
        import time
        start_time = time.time()

        step_results: Dict[str, MDAPStepResult] = {}
        try:
            for step in task.steps:
                result = self._execute_step_with_retries(step, task)
                step_results[step.step_id] = result
                if result.status == "success":
                    self.metrics["steps_completed"] += 1
                else:
                    self.metrics["steps_failed"] += 1

            result = MDAPRunResult(task_id=task.task_id, step_results=step_results, metrics=self.metrics.copy())

            # **ACTUAL INTEGRATION**: Extract knowledge
            self._extract_mdap_knowledge(task.task_id, result)

            # **ACTUAL INTEGRATION**: Track performance
            execution_time = time.time() - start_time
            success = result.metrics.get("steps_failed", 0) == 0
            self._track_mdap_performance(task.task_id, success, execution_time)

            return result

        except Exception as e:
            execution_time = time.time() - start_time

            # **ACTUAL INTEGRATION**: Trigger alert on failure
            self._trigger_mdap_alerts(task.task_id, False, str(e), {"execution_time": execution_time})

            # Re-raise the exception
            raise


# ============================================================================
# GAP-B: MDAP performance optimization + quality assurance (doc section 1.5)
# Production implementations of the classes sketched in the design doc.
# ============================================================================

def calculate_estimated_speedup(parallel_workers: int, task_size: int) -> float:
    """Amdahl's-law estimated speedup, capped at the worker count."""
    if parallel_workers <= 1:
        return 1.0
    parallel_portion = min(0.95, 1.0 - (1.0 / parallel_workers))
    speedup = 1.0 / ((1.0 - parallel_portion) + (parallel_portion / parallel_workers))
    return min(speedup * 0.9, float(parallel_workers))  # 10% overhead


def optimize_mdap_parallelization(task_size: int, available_workers: int) -> Dict[str, Any]:
    """Pick worker/batch/k parameters for an MDAP task of ``task_size`` steps."""
    optimal_workers = min(max(1, available_workers), max(1, int(task_size * 0.1)))
    optimal_batch_size = max(1, available_workers // 4)
    manager = AdaptiveThresholdManager()
    optimal_k = manager.get_optimal_k_for_task(float(min(10, max(0, task_size // 10))), "routine")
    return {
        "optimal_workers": optimal_workers,
        "batch_size": optimal_batch_size,
        "k_value": optimal_k,
        "estimated_speedup": calculate_estimated_speedup(optimal_workers, task_size),
    }


def calculate_cache_benefit_factor(cache_stats: Dict[str, Any]) -> float:
    """Benefit factor (<=2x) of caching from MDAPCache.get_stats()."""
    hit_rate = float(cache_stats.get("hit_rate", 0.0))
    cache_size = float(cache_stats.get("cache_size", 0))
    max_size = float(cache_stats.get("max_size", 1) or 1)
    return min(hit_rate * (1.0 + (cache_size / max_size) * 0.1), 2.0)


class AdaptiveThresholdManager:
    """Adapt the first-to-ahead-by-k threshold from observed outcomes (doc 1.5.4)."""

    def __init__(self, initial_k: int = 3, min_k: int = 1, max_k: int = 10, target_success_rate: float = 0.95):
        self.current_k = max(min_k, min(max_k, initial_k))
        self.min_k, self.max_k = min_k, max_k
        self.target_success_rate = target_success_rate
        self.performance_history: List[Dict[str, Any]] = []

    def update_threshold(self, task_result: Dict[str, Any]) -> int:
        self.performance_history.append({
            "success": bool(task_result.get("success", False)),
            "confidence": float(task_result.get("confidence", 0.5)),
            "complexity": float(task_result.get("complexity", 5.0)),
            "timestamp": time.time(),
        })
        if len(self.performance_history) > 100:
            self.performance_history = self.performance_history[-100:]
        rate = self._calculate_recent_success_rate()
        if rate < self.target_success_rate - 0.05:
            self.current_k = min(self.max_k, self.current_k + 1)
        elif rate > self.target_success_rate + 0.05:
            self.current_k = max(self.min_k, self.current_k - 1)
        complexity = float(task_result.get("complexity", 5.0))
        if complexity > 7.0:
            self.current_k = min(self.max_k, self.current_k + 1)
        elif complexity < 3.0:
            self.current_k = max(self.min_k, self.current_k - 1)
        return self.current_k

    def _calculate_recent_success_rate(self) -> float:
        if not self.performance_history:
            return 0.5
        return sum(1 for r in self.performance_history if r["success"]) / len(self.performance_history)

    def get_optimal_k_for_task(self, task_complexity: float, task_type: str) -> int:
        multipliers = {"critical": 1.5, "routine": 0.8, "experimental": 1.2}
        adjusted = self.current_k * multipliers.get(task_type, 1.0)
        adjusted *= 1.0 + (max(0.0, task_complexity) / 10.0) * 0.5
        return int(max(self.min_k, min(self.max_k, adjusted)))


# Capability hints by model_id substring (doc 1.5.5); unknown models match all.
_AGENT_CAPABILITIES = {
    "gpt-4": ["critical", "complex", "analysis", "strategy"],
    "gpt-3.5": ["routine", "simple", "fast"],
    "claude-sonnet": ["analysis", "reasoning", "creative"],
    "llama-3-70b": ["technical", "coding", "complex"],
}


class MDAPLoadBalancer:
    """Pick the least-loaded capable agent, weighted by success + latency (doc 1.5.5)."""

    def __init__(self, agents: List[Any]):
        self.agents = list(agents)
        self.agent_stats: Dict[str, Dict[str, float]] = {
            str(getattr(a, "model_id", i)): {"requests": 0.0, "success_rate": 0.0, "avg_response_time": 0.0}
            for i, a in enumerate(self.agents)
        }

    def _is_agent_capable(self, agent: Any, task_type: str) -> bool:
        model_id = str(getattr(agent, "model_id", "")).lower()
        for key, caps in _AGENT_CAPABILITIES.items():
            if key in model_id:
                return task_type in caps
        return True  # unknown model: assume capable

    def select_optimal_agent(self, task_complexity: float, task_type: str) -> Any:
        if not self.agents:
            raise ValueError("MDAPLoadBalancer has no agents")
        capable = [a for a in self.agents if self._is_agent_capable(a, task_type)] or self.agents
        total_requests = sum(s["requests"] for s in self.agent_stats.values()) or 1.0
        best, best_score = None, -1.0
        for agent in capable:
            stats = self.agent_stats[str(getattr(agent, "model_id", ""))]
            load_factor = stats["requests"] / total_requests
            efficiency = 1.0 / (stats["avg_response_time"] + 1.0)
            score = (1.0 - load_factor) * 0.4 + stats["success_rate"] * 0.4 + efficiency * 0.2
            if score > best_score:
                best, best_score = agent, score
        return best

    def update_agent_stats(self, agent_id: str, success: bool, response_time: float) -> None:
        stats = self.agent_stats.get(agent_id)
        if stats is None:
            return
        stats["requests"] += 1
        alpha = 0.1
        stats["success_rate"] = alpha * (1.0 if success else 0.0) + (1 - alpha) * stats["success_rate"]
        stats["avg_response_time"] = alpha * response_time + (1 - alpha) * stats["avg_response_time"]


def calculate_vote_entropy(vote_counts: Dict[str, int], total_votes: int) -> float:
    """Normalized vote entropy in [0,1] (lower = stronger consensus)."""
    if total_votes == 0 or not vote_counts:
        return 0.0
    entropy = 0.0
    for count in vote_counts.values():
        if count > 0:
            p = count / total_votes
            entropy -= p * _math_log2(p)
    max_entropy = _math_log2(len(vote_counts)) if len(vote_counts) > 1 else 1.0
    return entropy / max_entropy if max_entropy > 0 else 0.0


def _math_log2(x: float) -> float:
    import math
    return math.log2(x) if x > 0 else 0.0


def calculate_consensus_strength(vote_counts: Dict[str, int]) -> float:
    """Margin-based consensus strength in [0,1]."""
    if not vote_counts:
        return 0.0
    counts = sorted(vote_counts.values(), reverse=True)
    if len(counts) < 2:
        return 1.0
    total = sum(vote_counts.values()) or 1
    margin = (counts[0] - counts[1]) / total
    return min(1.0, margin * 2)


class ConvergenceMonitor:
    """Track voting convergence/stagnation and early-termination (doc 1.5 QA.2)."""

    def __init__(self, max_iterations: int = 50, min_confidence: float = 0.9):
        self.max_iterations = max_iterations
        self.min_confidence = min_confidence
        self.voting_history: List[str] = []

    def monitor_convergence(self, votes: List[str], current_iteration: int, k_threshold: int) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for v in votes:
            counts[v] = counts.get(v, 0) + 1
        if not counts:
            return {"leading_candidate": None, "confidence": 0.0, "has_achieved_k_ahead": False,
                    "entropy": 1.0, "consensus_strength": 0.0, "is_stagnant": False,
                    "should_terminate_early": True, "current_iteration": current_iteration}
        leader = max(counts, key=counts.get)
        total = len(votes)
        confidence = counts[leader] / total
        max_other = max((c for cand, c in counts.items() if cand != leader), default=0)
        ahead = counts[leader] >= max_other + k_threshold
        stagnant = self._detect_stagnation(votes)
        return {
            "leading_candidate": leader,
            "confidence": confidence,
            "has_achieved_k_ahead": ahead,
            "entropy": calculate_vote_entropy(counts, total),
            "consensus_strength": calculate_consensus_strength(counts),
            "is_stagnant": stagnant,
            "should_terminate_early": bool(confidence >= self.min_confidence or ahead or stagnant
                                           or current_iteration >= self.max_iterations),
            "current_iteration": current_iteration,
        }

    @staticmethod
    def _detect_stagnation(votes: List[str]) -> bool:
        if len(votes) < 10:
            return False
        recent = votes[-10:]
        dist: Dict[str, int] = {}
        for v in recent:
            dist[v] = dist.get(v, 0) + 1
        if len(dist) > len(recent) * 0.7:
            return True
        top = sorted(dist.values(), reverse=True)
        return len(top) >= 2 and abs(top[0] - top[1]) <= 2


def _token_set(text: str) -> set:
    return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))


def _token_similarity(a: str, b: str) -> float:
    """Jaccard token similarity (dependency-free stand-in for embedding cosine)."""
    sa, sb = _token_set(a), _token_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


_CAUSE_RECOMMENDATIONS = {
    "insufficient context": "Provide more detailed context to agents",
    "ambiguous instructions": "Clarify and be more specific in instructions",
    "complexity mismatch": "Use more capable agents for complex tasks",
    "domain knowledge gap": "Provide domain-specific examples or fine-tune agents",
    "prompt injection": "Implement better prompt validation and sanitization",
}


class ErrorPatternAnalyzer:
    """Cluster red-flagged outputs and recommend fixes (doc 1.5 QA.3)."""

    def __init__(self, similarity_threshold: float = 0.7):
        self.similarity_threshold = similarity_threshold
        self.flagged_responses: List[Dict[str, Any]] = []

    def analyze_error_patterns(self, flagged_responses: List[Dict[str, Any]]) -> Dict[str, Any]:
        self.flagged_responses = list(flagged_responses)
        clusters = self._cluster_error_patterns(flagged_responses)
        failure_modes = [
            {"cluster_id": cid, "size": len(items),
             "frequency": (len(items) / len(flagged_responses)) if flagged_responses else 0.0,
             "severity": "high" if len(items) > 10 else "medium"}
            for cid, items in clusters.items()
        ]
        root_causes = {cid: self._infer_root_cause(items) for cid, items in clusters.items()}
        recommendations = [
            {"root_cause": root_causes[cid],
             "failure_mode_size": str(mode["size"]),
             "recommendation": _CAUSE_RECOMMENDATIONS.get(root_causes[cid], f"Review and improve handling of: {root_causes[cid]}"),
             "priority": mode["severity"]}
            for mode in failure_modes for cid in [mode["cluster_id"]]
        ]
        return {"pattern_clusters": clusters, "failure_modes": failure_modes,
                "root_causes": root_causes, "recommendations": recommendations}

    def _cluster_error_patterns(self, responses: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        clusters: Dict[str, List[Dict[str, Any]]] = {}
        for resp in responses:
            text = str(resp.get("response") or resp.get("text") or resp.get("reason", ""))
            best_id, best_sim = None, 0.0
            for cid, items in clusters.items():
                rep = str(items[0].get("response") or items[0].get("text") or items[0].get("reason", ""))
                sim = _token_similarity(text, rep)
                if sim > best_sim and sim > self.similarity_threshold:
                    best_id, best_sim = cid, sim
            if best_id:
                clusters[best_id].append(resp)
            else:
                clusters[f"cluster_{len(clusters)}"] = [resp]
        return clusters

    @staticmethod
    def _infer_root_cause(items: List[Dict[str, Any]]) -> str:
        blob = " ".join(str(i.get("reason") or i.get("response") or "") for i in items).lower()
        if "too long" in blob or "token_limit" in blob:
            return "complexity mismatch"
        if "schema" in blob or "format" in blob or "missing required" in blob:
            return "ambiguous instructions"
        if "low_confidence" in blob:
            return "insufficient context"
        if "blocked_pattern" in blob or "inject" in blob:
            return "prompt injection"
        if "context" in blob:
            return "insufficient context"
        return "domain knowledge gap"


class MDAPReliabilityMetrics:
    """Per-agent / per-task-type reliability tracking (doc 1.5 QA.4)."""

    def __init__(self):
        self.metrics_history: List[Dict[str, Any]] = []
        self.agent_performance: Dict[str, Dict[str, Any]] = {}
        self.task_type_metrics: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _blank() -> Dict[str, Any]:
        return {"total_tasks": 0, "successful_tasks": 0, "avg_confidence": 0.0,
                "red_flag_rate": 0.0, "avg_response_time": 0.0, "consensus_strength_avg": 0.0}

    def record_task_metrics(self, task_id, task_type, agent_id, success, confidence,
                            red_flagged, response_time, consensus_strength):
        record = {"task_id": task_id, "task_type": task_type, "agent_id": agent_id,
                  "success": bool(success), "confidence": float(confidence),
                  "red_flagged": bool(red_flagged), "response_time": float(response_time),
                  "consensus_strength": float(consensus_strength), "timestamp": time.time()}
        self.metrics_history.append(record)
        for store, key in ((self.agent_performance, agent_id), (self.task_type_metrics, task_type)):
            stats = store.setdefault(key, self._blank())
            stats["total_tasks"] += 1
            if success:
                stats["successful_tasks"] += 1
            a = 0.1
            stats["avg_confidence"] = a * record["confidence"] + (1 - a) * stats["avg_confidence"]
            stats["red_flag_rate"] = a * (1.0 if red_flagged else 0.0) + (1 - a) * stats["red_flag_rate"]
            stats["avg_response_time"] = a * record["response_time"] + (1 - a) * stats["avg_response_time"]
            stats["consensus_strength_avg"] = a * record["consensus_strength"] + (1 - a) * stats["consensus_strength_avg"]

    def get_reliability_report(self) -> Dict[str, Any]:
        total = len(self.metrics_history)
        if total == 0:
            return {"error": "No metrics recorded yet"}
        succ = sum(1 for m in self.metrics_history if m["success"])
        return {
            "overall_metrics": {
                "total_tasks": total,
                "success_rate": succ / total,
                "avg_confidence": sum(m["confidence"] for m in self.metrics_history) / total,
                "red_flag_rate": sum(1 for m in self.metrics_history if m["red_flagged"]) / total,
                "avg_response_time": sum(m["response_time"] for m in self.metrics_history) / total,
                "avg_consensus_strength": sum(m["consensus_strength"] for m in self.metrics_history) / total,
            },
            "agent_performance": dict(self.agent_performance),
            "task_type_performance": dict(self.task_type_metrics),
        }
