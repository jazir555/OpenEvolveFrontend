"""
CrewAI Integration Module

This module provides integration between CrewAI and OpenEvolve systems,
replacing the legacy orchestration integration.

Key Features:
- CrewAI team management
- Task execution through CrewAI
- Integration with OpenEvolve workflow system
"""
from __future__ import annotations


import logging
import uuid
from datetime import datetime
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from enum import Enum

try:
    from utils.entanglement_utils import normalize_entanglement_matrix, serialize_entanglement_matrix
except ImportError:
    def normalize_entanglement_matrix(matrix, allowed_ids=None, enforce_symmetry=True, strict=False):
        if not matrix:
            return {}
        norm = {}
        for src, targets in matrix.items():
            if allowed_ids is not None and src not in allowed_ids:
                continue
            norm[src] = list(targets) if targets else []
        if enforce_symmetry:
            for src, targets in list(norm.items()):
                for t in targets:
                    norm.setdefault(t, [])
                    if src not in norm[t]:
                        norm[t].append(src)
        return norm

    def serialize_entanglement_matrix(normalized):
        return {k: list(v) for k, v in normalized.items()}

logger = logging.getLogger(__name__)


class TicketStatus(Enum):
    """Ticket status for CrewAI integration tasks.
    
    Maps to workflow states for tracking task progression.
    """
    TODO = "todo"
    IN_PROGRESS = "in_progress"
    IN_REVIEW = "in_review"
    DONE = "done"
    BLOCKED = "blocked"


class TicketType(Enum):
    """Ticket type classification for CrewAI tasks."""
    TASK = "task"
    BUG = "bug"
    FEATURE = "feature"
    EPIC = "epic"


class ExecutionMethod(str, Enum):
    """Execution method for CrewAI tasks (incl. ROMA_MDAP_MAKER)."""
    STANDARD = "standard"
    ROMA = "roma"
    MDAP = "mdap"
    MAKER = "maker"
    ROMA_MDAP_MAKER = "roma_mdap_maker"


@dataclass
class CrewAIConfig:
    """CrewAI configuration"""
    enable_crewai: bool = True
    verbose_logging: bool = False
    max_execution_time: int = 300  # 5 minutes default
    enable_caching: bool = True
    enable_learning: bool = False
    enable_zero_error: bool = False
    execution_method: str = "standard"


class CrewAIIntegrationManager:
    """
    Manager for CrewAI integration with OpenEvolve

    This class provides methods to execute CrewAI workflows and teams
    within the OpenEvolve ecosystem.
    """

    def __init__(
        self,
        config: Optional[CrewAIConfig] = None,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        project_id: Optional[str] = None,
    ):
        """Initialize CrewAI integration manager"""
        if isinstance(config, str):
            api_base, api_key, project_id = config, api_base, api_key
            config = None
        self.config = config or CrewAIConfig()
        self.api_base = api_base
        self.api_key = api_key
        self.project_id = project_id
        self.active_teams: Dict[str, Any] = {}
        self.active_workflows: Dict[str, Dict[str, Any]] = {}
        self.active_tasks: Dict[str, Dict[str, Any]] = {}
        self.enable_learning = bool(getattr(self.config, "enable_learning", False))
        self.enable_zero_error = bool(getattr(self.config, "enable_zero_error", False))
        method = str(getattr(self.config, "execution_method", "standard"))
        try:
            self.execution_method = ExecutionMethod(method)
        except ValueError:
            self.execution_method = ExecutionMethod.STANDARD
        # state versioning: workflow_id -> list of version snapshots
        self._state_versions: Dict[str, List[Dict[str, Any]]] = {}
        self._ace_bridge: Optional[Any] = None
        self._zero_error_workflow: Optional[Any] = None
        logger.info("CrewAI Integration Manager initialized")

    def _normalize_entanglement_matrix(
        self,
        matrix: Optional[Dict[str, Any]],
        allowed_ids: Optional[List[str]] = None,
        strict: bool = False,
    ) -> Dict[str, List[str]]:
        normalized = normalize_entanglement_matrix(
            matrix,
            allowed_ids=allowed_ids,
            enforce_symmetry=True,
            strict=strict,
        )
        return serialize_entanglement_matrix(normalized)

    def initialize_workflow_sync(self, workflow_state: Any) -> bool:
        """Initialize a CrewAI workflow mirror and attach entanglement metadata."""
        if not workflow_state or not getattr(workflow_state, "decomposition_plan", None):
            logger.warning("CrewAI init skipped: missing decomposition plan")
            return False

        workflow_id = getattr(workflow_state, "crewai_workflow_id", None)
        if not workflow_id:
            workflow_id = f"crewai_{uuid.uuid4().hex[:10]}"
            workflow_state.crewai_workflow_id = workflow_id

        entanglement = getattr(workflow_state, "entanglement_matrix", None)
        if not entanglement:
            plan_ctx = getattr(workflow_state.decomposition_plan, "analyzed_context", {}) or {}
            entanglement = plan_ctx.get("entanglement_matrix", {})

        allowed_ids = [sp.id for sp in workflow_state.decomposition_plan.sub_problems]
        entanglement = self._normalize_entanglement_matrix(
            entanglement,
            allowed_ids=allowed_ids,
            strict=bool(getattr(workflow_state, "entanglement_strict_mode", False)),
        )

        workflow_record = {
            "workflow_id": workflow_id,
            "created_at": datetime.utcnow().isoformat(),
            "entanglement_matrix": entanglement,
            "tasks": [],
        }

        for sub_problem in workflow_state.decomposition_plan.sub_problems:
            task_id = f"{workflow_id}:{sub_problem.id}"
            entangled_with = entanglement.get(sub_problem.id, [])
            task_record = {
                "task_id": task_id,
                "workflow_id": workflow_id,
                "sub_problem_id": sub_problem.id,
                "description": sub_problem.description,
                "dependencies": list(sub_problem.dependencies or []),
                "entangled_with": entangled_with,
                "status": "pending",
                "metadata": {
                    "entangled_with": entangled_with,
                    "entanglement_source": "decomposition_system",
                },
            }
            self.active_tasks[task_id] = task_record
            workflow_record["tasks"].append(task_id)
            workflow_state.id_to_ticket_id_map[sub_problem.id] = task_id
            workflow_state.ticket_id_to_subproblem_id_map[task_id] = sub_problem.id

        self.active_workflows[workflow_id] = workflow_record
        logger.info("CrewAI workflow mirror initialized: %s", workflow_id)
        return True

    def update_subproblem_status(
        self,
        workflow_state: Any,
        sub_problem_id: str,
        new_status: str,
        solution_content: Optional[str] = None,
    ) -> bool:
        task_id = workflow_state.id_to_ticket_id_map.get(sub_problem_id) if workflow_state else None
        if not task_id or task_id not in self.active_tasks:
            logger.warning("CrewAI status sync skipped: task missing for %s", sub_problem_id)
            return False
        task = self.active_tasks[task_id]
        task["status"] = new_status
        if solution_content:
            task.setdefault("metadata", {})["solution_content"] = solution_content
        task["updated_at"] = datetime.utcnow().isoformat()
        return True

    def sync_solution_to_ticket(self, workflow_state: Any, sub_problem_id: str, solution: Any) -> bool:
        task_id = workflow_state.id_to_ticket_id_map.get(sub_problem_id) if workflow_state else None
        if not task_id or task_id not in self.active_tasks:
            logger.warning("CrewAI solution sync skipped: task missing for %s", sub_problem_id)
            return False
        task = self.active_tasks[task_id]
        solution_content = getattr(solution, "solution_content", None) or getattr(solution, "content", None)
        task.setdefault("metadata", {})["solution"] = solution_content
        task["updated_at"] = datetime.utcnow().isoformat()
        return True

    def sync_critique_to_ticket(self, workflow_state: Any, sub_problem_id: str, critique: Any) -> bool:
        task_id = workflow_state.id_to_ticket_id_map.get(sub_problem_id) if workflow_state else None
        if not task_id or task_id not in self.active_tasks:
            logger.warning("CrewAI critique sync skipped: task missing for %s", sub_problem_id)
            return False
        task = self.active_tasks[task_id]
        task.setdefault("metadata", {})["critique"] = getattr(critique, "summary", None) or str(critique)
        task["updated_at"] = datetime.utcnow().isoformat()
        return True

    def sync_verification_to_ticket(self, workflow_state: Any, sub_problem_id: str, verification: Any) -> bool:
        task_id = workflow_state.id_to_ticket_id_map.get(sub_problem_id) if workflow_state else None
        if not task_id or task_id not in self.active_tasks:
            logger.warning("CrewAI verification sync skipped: task missing for %s", sub_problem_id)
            return False
        task = self.active_tasks[task_id]
        task.setdefault("metadata", {})["verification"] = getattr(verification, "summary", None) or str(verification)
        task["updated_at"] = datetime.utcnow().isoformat()
        return True

    def execute_task(
        self,
        task_name: str,
        task_description: str,
        context: Optional[Dict[str, Any]] = None,
        team_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Execute a CrewAI task

        Args:
            task_name: Name of the task to execute
            task_description: Description of what the task should do
            context: Additional context for the task
            team_name: Optional team name to execute the task with

        Returns:
            Dict containing task execution results
        """
        logger.info(f"Executing CrewAI task: {task_name}")

        # Placeholder for actual CrewAI execution
        # This would integrate with the actual CrewAI framework
        result = {
            "task_name": task_name,
            "status": "completed",
            "result": f"Task '{task_name}' executed successfully",
            "context": context or {}
        }

        return result

    def create_team(
        self,
        team_name: str,
        agents: List[Dict[str, Any]],
        processes: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Create a CrewAI team

        Args:
            team_name: Name for the team
            agents: List of agent configurations
            processes: List of process configurations

        Returns:
            Dict containing team creation results
        """
        logger.info(f"Creating CrewAI team: {team_name}")

        team_info = {
            "team_name": team_name,
            "num_agents": len(agents),
            "num_processes": len(processes),
            "status": "created"
        }

        self.active_teams[team_name] = team_info
        return team_info

    def get_team_status(self, team_name: str) -> Optional[Dict[str, Any]]:
        """
        Get status of a team

        Args:
            team_name: Name of the team

        Returns:
            Team status information or None if not found
        """
        return self.active_teams.get(team_name)

    def list_teams(self) -> List[str]:
        """List all active teams"""
        return list(self.active_teams.keys())

    def close_workflow_sync(self, workflow_state: Any) -> bool:
        """Mark a mirrored workflow closed (called by the orchestrator on completion)."""
        workflow_id = getattr(workflow_state, "crewai_workflow_id", None)
        record = self.active_workflows.get(workflow_id) if workflow_id else None
        if record is None:
            logger.warning("close_workflow_sync: no active workflow %r", workflow_id)
            return False
        record["status"] = "closed"
        record["closed_at"] = datetime.now().isoformat()
        return True

    # -- execution method / flags --------------------------------------
    def set_execution_method(self, method: str) -> ExecutionMethod:
        self.execution_method = ExecutionMethod(method)
        self.config.execution_method = self.execution_method.value
        return self.execution_method

    def set_learning(self, enabled: bool) -> None:
        self.enable_learning = bool(enabled)
        self.config.enable_learning = self.enable_learning

    def set_zero_error(self, enabled: bool) -> None:
        self.enable_zero_error = bool(enabled)
        self.config.enable_zero_error = self.enable_zero_error

    # -- state versioning / rollback / snapshots -------------------------
    def snapshot(self, workflow_id: str, label: str = "") -> int:
        record = self.active_workflows.get(workflow_id, {})
        versions = self._state_versions.setdefault(workflow_id, [])
        import copy
        versions.append({"label": label or f"v{len(versions) + 1}",
                         "created_at": datetime.utcnow().isoformat(),
                         "state": copy.deepcopy(record)})
        return len(versions)

    def rollback(self, workflow_id: str, version: int) -> bool:
        versions = self._state_versions.get(workflow_id, [])
        if not versions or version < 1 or version > len(versions):
            return False
        import copy
        self.active_workflows[workflow_id] = copy.deepcopy(versions[version - 1]["state"])
        return True

    def list_versions(self, workflow_id: str) -> List[Dict[str, Any]]:
        return [{"version": i + 1, "label": v["label"], "created_at": v["created_at"]}
                for i, v in enumerate(self._state_versions.get(workflow_id, []))]

    # -- ACE bridge + zero-error workflow (delegate, no duplication) -----
    def get_ace_bridge(self) -> Any:
        """Lazily build ACECrewAIBridge; structured error when unavailable."""
        if self._ace_bridge is None:
            try:
                from engines.other.ace_crewai_bridge import ACECrewAIWorkflowBridge
            except ImportError:
                try:
                    from ace_crewai_bridge import ACECrewAIWorkflowBridge  # type: ignore
                except ImportError as exc:
                    raise RuntimeError(f"ace_bridge_unavailable: {exc}") from exc
            self._ace_bridge = ACECrewAIWorkflowBridge(enable_learning=self.enable_learning)
        return self._ace_bridge

    def get_zero_error_workflow(self) -> Any:
        """Lazily build CrewAIZeroErrorWorkflow; structured error when unavailable."""
        if self._zero_error_workflow is None:
            try:
                from engines.other.crewai_zero_error_workflow import CrewAIZeroErrorWorkflow
            except ImportError:
                try:
                    from crewai_zero_error_workflow import CrewAIZeroErrorWorkflow  # type: ignore
                except ImportError as exc:
                    raise RuntimeError(f"zero_error_workflow_unavailable: {exc}") from exc
            self._zero_error_workflow = CrewAIZeroErrorWorkflow()
        return self._zero_error_workflow

    def execute_with_method(self, task_name: str, task_description: str,
                            context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Route execution through the configured ExecutionMethod."""
        base = self.execute_task(task_name, task_description, context)
        base["execution_method"] = self.execution_method.value
        if self.execution_method == ExecutionMethod.ROMA_MDAP_MAKER:
            try:
                from engines.other.openevolve_maker_integration import create_maker_integrator
                base["maker_available"] = True
            except ImportError:
                base["maker_available"] = False
                base["maker_error"] = "openevolve_maker_integration unavailable"
        if self.enable_zero_error:
            try:
                wf = self.get_zero_error_workflow()
                base["zero_error_delegated"] = bool(wf is not None)
            except RuntimeError as exc:
                base["zero_error_delegated"] = False
                base["zero_error_error"] = str(exc)[:200]
        if self.enable_learning:
            try:
                bridge = self.get_ace_bridge()
                base["learning_delegated"] = bool(bridge is not None)
            except RuntimeError as exc:
                base["learning_delegated"] = False
                base["learning_error"] = str(exc)[:200]
        return base

    def shutdown(self):
        """Shutdown the CrewAI integration manager"""
        logger.info("Shutting down CrewAI Integration Manager")
        self.active_teams.clear()


class SGDOrchestratorAgent:
    """Sovereign-Grade Decomposition <-> CrewAI integration layer (doc 7.3.1).

    Mirrors workflow state into CrewAI tickets: Blue teams map to
    implementation agents, Red to validation, Gold to QA (7.2.2). The agent
    is backend-agnostic: inject ``manager`` for offline runs, otherwise a
    CrewAIIntegrationManager is built from the configured API base/key.
    """

    def __init__(self, crewai_api_base: str = "http://localhost:8080",
                 openevolve_api_base: str = "", polling_interval: int = 30,
                 api_key: Optional[str] = None, project_id: Optional[str] = None,
                 manager: Optional[CrewAIIntegrationManager] = None):
        self.crewai_api_base = crewai_api_base
        self.openevolve_api_base = openevolve_api_base
        self.polling_interval = polling_interval
        self.api_key = api_key
        self.project_id = project_id
        self.running = False
        self.manager = manager or CrewAIIntegrationManager(
            api_base=crewai_api_base, api_key=api_key, project_id=project_id)

    async def start(self):
        """Start the orchestrator loop (polling hook; sync work via sync_once)."""
        self.running = True
        logger.info("SGDOrchestratorAgent started (poll=%ss)", self.polling_interval)

    async def stop(self):
        self.running = False
        logger.info("SGDOrchestratorAgent stopped")

    def sync_once(self, workflow_state: Any) -> bool:
        """Initialize-or-close the CrewAI mirror for a workflow state."""
        if getattr(workflow_state, "status", "") == "completed":
            return self.manager.close_workflow_sync(workflow_state)
        return bool(self.manager.initialize_workflow_sync(workflow_state))

    def sync_solution(self, workflow_state: Any, sub_problem_id: str, solution_attempt: Any) -> bool:
        return bool(workflow_state.sync_solution_to_crewai_ticket(self.manager, sub_problem_id, solution_attempt))

    def sync_critique(self, workflow_state: Any, sub_problem_id: str, critique_report: Any) -> bool:
        return bool(workflow_state.sync_critique_to_crewai_ticket(self.manager, sub_problem_id, critique_report))

    def sync_verification(self, workflow_state: Any, sub_problem_id: str, verification_report: Any) -> bool:
        return bool(workflow_state.sync_verification_to_crewai_ticket(self.manager, sub_problem_id, verification_report))

    def close_workflow(self, workflow_state: Any) -> bool:
        return bool(self.manager.close_workflow_sync(workflow_state))


def setup_crewai_integration(
    enable_crewai: bool = True,
    verbose_logging: bool = False,
    max_execution_time: int = 300
) -> CrewAIIntegrationManager:
    """
    Setup and initialize CrewAI integration

    Args:
        enable_crewai: Whether to enable CrewAI features
        verbose_logging: Enable verbose logging
        max_execution_time: Maximum time for task execution

    Returns:
        Initialized CrewAIIntegrationManager instance
    """
    config = CrewAIConfig(
        enable_crewai=enable_crewai,
        verbose_logging=verbose_logging,
        max_execution_time=max_execution_time
    )

    manager = CrewAIIntegrationManager(config)
    logger.info("CrewAI integration setup complete")

    return manager


# Convenience function for quick task execution
def execute_crewai_task(
    task_name: str,
    task_description: str,
    context: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Convenience function to execute a CrewAI task without explicit manager

    Args:
        task_name: Name of the task
        task_description: Description of the task
        context: Additional context

    Returns:
        Task execution results
    """
    manager = setup_crewai_integration()
    result = manager.execute_task(task_name, task_description, context)
    manager.shutdown()
    return result


# Re-export CrewAIClient from crewai_client for backward compatibility
try:
    from crewai_client import CrewAIClient, create_crewai_client
    __all__ = ['CrewAIIntegrationManager', 'CrewAIConfig', 'TicketStatus', 'TicketType',
               'setup_crewai_integration', 'execute_crewai_task', 'CrewAIClient', 'create_crewai_client',
               'SGDOrchestratorAgent']
except ImportError:
    __all__ = ['CrewAIIntegrationManager', 'CrewAIConfig', 'ExecutionMethod', 'TicketStatus', 'TicketType',
                'setup_crewai_integration', 'execute_crewai_task', 'SGDOrchestratorAgent']
    CrewAIClient = None
