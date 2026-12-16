from __future__ import annotations

import json
import os
import threading
import logging
import inspect
from typing import List, Optional, Dict, Any, Union
from datetime import datetime
from dataclasses import dataclass
from types import SimpleNamespace
from openevolve_structures import Team, ModelConfig

# SECURITY: Import security framework
try:
    from security_framework import (
        Permission, UserContext, authenticated, authorized,
        get_audit_logger, InputValidator
    )
    SECURITY_AVAILABLE = True
    logging.info("SECURITY: Team manager security enabled")
except ImportError as e:
    SECURITY_AVAILABLE = False
    logging.warning(f"SECURITY: Team manager security not available: {e}")

# **ACTUAL INTEGRATION**: Alerting, knowledge, and adaptive for team operations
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

TEAMS_FILE = "teams.json" # Name of the file used for persisting team data.
logger = logging.getLogger(__name__)

@dataclass
class TeamMember:
    """Represents a member of a team"""
    id: str
    name: str
    role: str
    capabilities: List[str]
    availability: bool = True
    current_task: Optional[str] = None
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

@dataclass
class Task:
    """Represents a task assigned to a team member"""
    id: str
    title: str
    description: str
    assignee_id: Optional[str] = None
    status: str = "pending"  # pending, in_progress, completed, blocked
    priority: str = "medium"  # low, medium, high, critical
    estimated_hours: Optional[float] = None
    actual_hours: Optional[float] = None
    dependencies: List[str] = None
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.dependencies is None:
            self.dependencies = []
        if self.metadata is None:
            self.metadata = {}

class TeamManager:
    """
    Manages the creation, retrieval, updating, and deletion of Team objects.
    Persists team data to a JSON file.
    """
    def __init__(self, teams_file: str = TEAMS_FILE):
        """Initializes the TeamManager.

        Args:
            teams_file (str): The name of the JSON file to use for persisting team data.
        """
        self.teams_file = teams_file
        self.teams: Dict[str, Team] = self._load_teams()

    def _load_teams(self) -> Dict[str, Team]:
        """Loads teams from the JSON file and deserializes them into Team objects.
        Handles deserialization of nested `ModelConfig` objects and optional `description` field.
        """
        if os.path.exists(self.teams_file):
            with open(self.teams_file, "r") as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    logger.warning(
                        "Teams file '%s' is empty or invalid JSON. Starting with no teams.",
                        self.teams_file,
                    )
                    return {}
                loaded_teams = {}
                for team_name, team_data in data.items():
                    # Deserialize ModelConfig objects first
                    members = [
                        self._deserialize_model_config(mc)
                        for mc in team_data.get("members", [])
                        if isinstance(mc, dict)
                    ]
                    # Then deserialize the Team object
                    loaded_teams[team_name] = Team(
                        name=team_data['name'],
                        tenant_id=team_data.get('tenant_id'),
                        role=team_data['role'],
                        members=members,
                        description=team_data.get('description')
                    )
                return loaded_teams
        return {}

    @staticmethod
    def _deserialize_model_config(payload: Dict[str, Any]) -> Any:
        """
        Build a model config instance from stored dict data.

        Some legacy import paths can expose a stub ``ModelConfig`` class with no
        constructor args. This function falls back to the kernel schema type and,
        if needed, a namespace object so team loading never fails at import time.
        """
        candidates: List[Any] = [ModelConfig]
        try:
            from openevolve.kernel.schema import ModelConfig as KernelModelConfig

            if KernelModelConfig not in candidates:
                candidates.append(KernelModelConfig)
        except Exception:
            pass

        for candidate in candidates:
            try:
                return candidate(**payload)
            except TypeError:
                # Retry with only accepted constructor fields.
                try:
                    accepted = set(inspect.signature(candidate).parameters.keys())
                    filtered = {k: v for k, v in payload.items() if k in accepted}
                    if filtered:
                        return candidate(**filtered)
                except Exception:
                    continue
            except Exception:
                continue

        logger.warning(
            "Failed to deserialize ModelConfig with available schemas; using namespace fallback."
        )
        return SimpleNamespace(**payload)

    def _save_teams(self):
        """Serializes Team objects, including nested `ModelConfig` objects, and saves them to the JSON file."""
        data = {}
        for name, team in self.teams.items():
            # Convert Team object to a dictionary
            team_dict = team.__dict__.copy()
            # Convert ModelConfig objects within the team's members to dictionaries
            team_dict['members'] = [member.__dict__ for member in team.members]
            data[name] = team_dict

        # Atomic write: concurrent saves must not truncate the store.
        from enum import Enum as _Enum
        _tmp = f"{self.teams_file}.tmp-{os.getpid()}-{threading.get_ident()}"
        with open(_tmp, "w") as f:
            json.dump(data, f, indent=4,
                      default=lambda o: o.value if isinstance(o, _Enum) else str(o))
            f.flush()
            os.fsync(f.fileno())
        os.replace(_tmp, self.teams_file)

    def create_team(
        self,
        team: Optional[Team] = None,
        name: Optional[str] = None,
        members: Optional[List[str]] = None,
        specialization: Optional[str] = None
    ) -> Union[bool, str]:
        """
        Adds a new team to the manager and saves the changes.

        Backward compatibility: Can accept either a Team object or individual parameters.
        """
        # Handle backward compatibility - individual parameters
        if team is None and name is not None:
            # Create team from parameters
            team_id = str(uuid.uuid4())
            team = Team(
                team_id=team_id,
                name=name,
                members=members or [],
                specialization=specialization or "general"
            )
            self.teams[name] = team
            self._save_teams()
            return team_id

        # Original behavior - Team object
        if team is None:
            raise ValueError("Either team object or name must be provided")

        if team.name in self.teams:
            return False # Team with this name already exists
        self.teams[team.name] = team
        self._save_teams()
        return True

    def get_team(self, name: str) -> Optional[Team]:
        """Retrieves a team by its name."""
        return self.teams.get(name)

    def get_all_teams(self) -> List[Team]:
        """Retrieves all managed teams."""
        return list(self.teams.values())

    def update_team(self, team: Team) -> bool:
        """Updates an existing team and saves the changes."""
        if team.name not in self.teams:
            return False # Team does not exist
        self.teams[team.name] = team
        self._save_teams()
        return True

    def delete_team(self, name: str) -> bool:
        """Deletes a team by its name and saves the changes."""
        if name in self.teams:
            del self.teams[name]
            self._save_teams()
            return True
        return False

    def get_teams_by_role(self, role: str) -> List[Team]:
        """Retrieves all teams assigned to a specific role.

        Args:
            role (str): The role to filter teams by (e.g., "Blue", "Red", "Gold").
        """
        return [team for team in self.teams.values() if team.role == role]

    def add_openevolve_metrics(self, team_name: str, metrics: Dict[str, Any]) -> bool:
        """
        Add OpenEvolve metrics to a team

        Args:
            team_name: Name of the team
            metrics: OpenEvolve metrics to add

        Returns:
            True if successful, False if team not found
        """
        team = self.get_team(team_name)
        if not team:
            return False

        # Initialize openevolve_metrics if not present
        if not hasattr(team, 'openevolve_metrics'):
            team.openevolve_metrics = []

        # Add metrics with timestamp
        metrics_entry = {
            'timestamp': metrics.get('timestamp', None),
            'metrics': metrics
        }
        team.openevolve_metrics.append(metrics_entry)

        # Update team
        self.update_team(team)
        return True

    def get_openevolve_metrics(self, team_name: str) -> List[Dict[str, Any]]:
        """
        Get OpenEvolve metrics for a team

        Args:
            team_name: Name of the team

        Returns:
            List of metrics entries
        """
        team = self.get_team(team_name)
        if not team or not hasattr(team, 'openevolve_metrics'):
            return []

        return team.openevolve_metrics

    def aggregate_team_metrics(self, team_name: str) -> Dict[str, Any]:
        """
        Aggregate OpenEvolve metrics for a team

        Args:
            team_name: Name of the team

        Returns:
            Aggregated metrics
        """
        metrics_list = self.get_openevolve_metrics(team_name)

        if not metrics_list:
            return {
                'total_operations': 0,
                'avg_fitness': 0.0,
                'total_iterations': 0,
                'total_cost': 0.0
            }

        # Aggregate metrics
        total_operations = len(metrics_list)
        total_fitness = 0.0
        total_iterations = 0
        total_cost = 0.0

        for entry in metrics_list:
            metrics = entry.get('metrics', {})
            total_fitness += metrics.get('best_fitness', 0.0)
            total_iterations += metrics.get('iterations_completed', 0)
            total_cost += metrics.get('cost_usd', 0.0)

        return {
            'total_operations': total_operations,
            'avg_fitness': total_fitness / total_operations if total_operations > 0 else 0.0,
            'total_iterations': total_iterations,
            'avg_iterations': total_iterations / total_operations if total_operations > 0 else 0.0,
            'total_cost': total_cost,
            'avg_cost': total_cost / total_operations if total_operations > 0 else 0.0
        }

    def get_all_teams_metrics(self) -> Dict[str, Dict[str, Any]]:
        """
        Get aggregated metrics for all teams

        Returns:
            Dictionary mapping team names to their aggregated metrics
        """
        all_metrics = {}

        for team_name in self.teams.keys():
            all_metrics[team_name] = self.aggregate_team_metrics(team_name)

        return all_metrics

    def clear_team_metrics(self, team_name: str) -> bool:
        """
        Clear OpenEvolve metrics for a team

        Args:
            team_name: Name of the team

        Returns:
            True if successful, False if team not found
        """
        team = self.get_team(team_name)
        if not team:
            return False

        if hasattr(team, 'openevolve_metrics'):
            team.openevolve_metrics = []
            self.update_team(team)

        return True

    def add_member(self, team_name: str, member: TeamMember) -> bool:
        """
        Add a member to a team

        Args:
            team_name: Name of the team
            member: TeamMember to add

        Returns:
            True if successful, False if team not found
        """
        team = self.get_team(team_name)
        if not team:
            return False

        # Initialize members list if not present
        if not hasattr(team, 'team_members'):
            team.team_members = []

        # Check if member already exists
        if any(m.id == member.id for m in team.team_members):
            return False

        team.team_members.append(member)
        self.update_team(team)
        return True

    def assign_task(
        self,
        team_name: Optional[str] = None,
        task: Optional[Task] = None,
        member_id: Optional[str] = None,
        team_id: Optional[str] = None,  # Backward compatibility alias for team_name
        task_id: Optional[str] = None,  # Backward compatibility
        priority: Optional[str] = None  # Backward compatibility
    ) -> bool:
        """
        Assign a task to a team member

        Args:
            team_name: Name of the team
            task: Task to assign
            member_id: Optional specific member ID to assign to
            team_id: DEPRECATED - Alias for team_name (backward compatibility)
            task_id: DEPRECATED - Task ID (backward compatibility)
            priority: DEPRECATED - Task priority (backward compatibility)

        Returns:
            True if successful, False if team or member not found
        """
        # Handle backward compatibility
        if team_id is not None:
            team_name = team_id

        # If only task_id provided, create a mock task
        if task is None and task_id is not None:
            from datetime import datetime
            task = Task(
                task_id=task_id,
                title=f"Task {task_id}",
                description=f"Task {task_id}",
                status="assigned",
                priority=priority or "medium",
                assigned_to=None,
                created_at=datetime.now(),
                due_date=None
            )

        if task is None:
            raise ValueError("Either task or task_id must be provided")

        team = self.get_team(team_name)
        if not team:
            return False

        # Initialize tasks list if not present
        if not hasattr(team, 'tasks'):
            team.tasks = []

        # If member_id specified, check if member exists
        if member_id:
            if not hasattr(team, 'team_members'):
                return False

            member = None
            for m in team.team_members:
                if m.id == member_id:
                    member = m
                    break

            if not member:
                return False

            # Update member's current task
            member.current_task = task.id
            task.assignee_id = member_id

        # Add task to team
        team.tasks.append(task)
        self.update_team(team)
        return True

    def get_status(self, team_name: str) -> Dict[str, Any]:
        """
        Get status of a team including members and tasks

        Args:
            team_name: Name of the team

        Returns:
            Dictionary with team status information
        """
        team = self.get_team(team_name)
        if not team:
            return {
                "error": f"Team '{team_name}' not found",
                "team_name": team_name
            }

        status = {
            "team_name": team_name,
            "role": team.role if hasattr(team, 'role') else "unknown",
            "members": [],
            "tasks": [],
            "task_summary": {
                "total": 0,
                "pending": 0,
                "in_progress": 0,
                "completed": 0,
                "blocked": 0
            }
        }

        # Add members
        if hasattr(team, 'team_members'):
            for member in team.team_members:
                status["members"].append({
                    "id": member.id,
                    "name": member.name,
                    "role": member.role,
                    "availability": member.availability,
                    "current_task": member.current_task
                })

        # Add tasks
        if hasattr(team, 'tasks'):
            for task in team.tasks:
                task_info = {
                    "id": task.id,
                    "title": task.title,
                    "status": task.status,
                    "priority": task.priority,
                    "assignee_id": task.assignee_id
                }
                status["tasks"].append(task_info)
                status["task_summary"]["total"] += 1
                status["task_summary"][task.status] = status["task_summary"].get(task.status, 0) + 1

        return status

    # =========================================================================
    # ACTUAL INTEGRATION METHODS - Alerting and knowledge for team operations
    # =========================================================================

    def _trigger_team_alerts(
        self,
        team_name: str,
        success: bool,
        error: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """**ACTUAL INTEGRATION**: Trigger alerts for team operation failures."""
        if not ALERTING_AVAILABLE:
            return

        try:
            alert_manager = get_alert_manager()

            if not success:
                severity = AlertSeverity.MEDIUM

                alert_manager.create_alert(
                    title=f"Team Operation Failed: {team_name}",
                    description=f"Team operation failed for '{team_name}'. " + (f"Error: {error}" if error else ""),
                    severity=severity.value,
                    source="team_manager",
                    component="team",
                    metadata=metadata or {}
                )

        except Exception as e:
            logger.error(f"Failed to trigger team alert: {e}")

    def _extract_team_knowledge(
        self,
        team_name: str,
        operation: str,
        result: Dict[str, Any]
    ) -> bool:
        """**ACTUAL INTEGRATION**: Extract team operation knowledge to knowledge engine."""
        if not KNOWLEDGE_AVAILABLE:
            return False

        try:
            knowledge_engine = get_knowledge_engine()

            artifact = KnowledgeArtifact(
                artifact_id=f"team_{team_name}_{operation}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                artifact_type="team_operation",
                source_component="team_manager",
                title=f"Team Operation: {team_name} - {operation}",
                content={
                    "team_name": team_name,
                    "operation": operation,
                    "result": result,
                    "timestamp": datetime.now().isoformat()
                },
                metadata={
                    "success": result.get("success", True)
                },
                tags=["team", operation]
            )

            knowledge_engine.store_artifact(artifact)
            logger.debug(f"Extracted team knowledge for {team_name} - {operation}")
            return True

        except Exception as e:
            logger.error(f"Failed to extract team knowledge: {e}")
            return False

    def _track_team_performance(
        self,
        operation: str,
        success: bool,
        duration_seconds: float,
        team_name: str
    ):
        """**ACTUAL INTEGRATION**: Track team operation performance in adaptive selector."""
        if not ADAPTIVE_AVAILABLE:
            return

        try:
            tracker = StrategyPerformanceTracker()

            quality = 1.0 if success else 0.0

            performance_data = StrategyPerformanceData(
                strategy_name=f"team_{operation}_{team_name}",
                success_count=1 if success else 0,
                failure_count=0 if success else 1,
                average_quality=quality,
                last_used=datetime.now(),
                total_attempts=1,
                metadata={
                    "operation": operation,
                    "duration_seconds": duration_seconds,
                    "team_name": team_name
                }
            )

            if hasattr(tracker, 'performance_history'):
                tracker.performance_history.append(performance_data)
                logger.debug(f"Tracked team performance for {team_name} - {operation}")

        except Exception as e:
            logger.error(f"Failed to track team performance: {e}")
