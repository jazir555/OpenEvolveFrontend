"""Multi-tenancy facade (MASTER_TASKS #2 + RESOURCE_MANAGEMENT_SPEC).

Re-exports the real implementations that live in engines/other/resource_*:
  QuotaManager + MultiTenantManager (resource_tenancy),
  ResourcePoolManager (resource_pool_manager),
  BillingManager + AccountingManager (resource_billing),
  AutoScaler + PlacementEngine + WorkloadScheduler (resource_scheduler),

and adds TenantProvisioner, a small orchestration helper that wires them.

INFRA HONESTY (no fake elasticity):
  - AutoScaler.evaluate() only *decides* (returns ScalingDecision); actually
    adding machines/containers requires a cluster API (Kubernetes, Slurm,
    cloud ASG) that is NOT present in this tree. TenantProvisioner.apply_decision
    therefore reports the decision as "recommendation_only" unless the caller
    supplies an actuator callable (e.g. a k8s client owned by the infra agent).
  - BillingManager prices with a static rate card; real invoicing/Stripe is
    owned by the service tree.
  - ResourcePoolManager pools are in-process capacity counters, not real nodes.
"""
from __future__ import annotations

import logging
import sys
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

_OTHER = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "other"))
if _OTHER not in sys.path:
    sys.path.append(_OTHER)

from resource_tenancy import (  # noqa: E402
    QuotaManager,
    MultiTenantManager,
    TenantCapabilities,
    DEFAULT_QUOTAS,
)
from resource_pool_manager import (  # noqa: E402
    ResourceType,
    ResourceRequest,
    ResourceAllocation,
    ResourcePool,
    ResourcePoolManager,
    QuotaExceededError,
    ResourceNotAvailableError,
    get_pool_manager,
)
from resource_billing import (  # noqa: E402
    BillingManager,
    AccountingManager,
    UsageEvent,
    DEFAULT_RATE_CARD,
    get_billing_manager,
    get_accounting_manager,
)
from resource_scheduler import (  # noqa: E402
    AutoScaler,
    ScalingDecision,
    PlacementEngine,
    WorkloadScheduler,
    ComputeNode,
)

__all__ = [
    "QuotaManager", "MultiTenantManager", "TenantCapabilities",
    "DEFAULT_QUOTAS", "ResourceType", "ResourceRequest", "ResourceAllocation",
    "ResourcePool", "ResourcePoolManager", "QuotaExceededError",
    "ResourceNotAvailableError", "get_pool_manager", "BillingManager",
    "AccountingManager", "UsageEvent", "DEFAULT_RATE_CARD",
    "get_billing_manager", "get_accounting_manager", "AutoScaler",
    "ScalingDecision", "PlacementEngine", "WorkloadScheduler", "ComputeNode",
    "TenantProvisioner",
]


@dataclass
class ProvisionResult:
    tenant_id: str = ""
    quota: Dict[str, Any] = field(default_factory=dict)
    scaling: Optional[Dict[str, Any]] = None
    applied: bool = False
    notes: List[str] = field(default_factory=list)


class TenantProvisioner:
    """Wires quota + pool + billing + autoscale decisions for one tenant.

    actuator: optional callable(decision: ScalingDecision) -> bool supplied by
    the infra owner. Without it, scaling decisions are recommendations only.
    """

    def __init__(
        self,
        quota_manager: Optional[QuotaManager] = None,
        pool_manager: Optional[ResourcePoolManager] = None,
        billing: Optional[BillingManager] = None,
        autoscaler: Optional[AutoScaler] = None,
        actuator: Optional[Callable[[ScalingDecision], bool]] = None,
    ):
        self.quotas = quota_manager or QuotaManager()
        self.tenants = MultiTenantManager(self.quotas)
        self.pools = pool_manager or get_pool_manager()
        self.billing = billing or get_billing_manager()
        self.autoscaler = autoscaler or AutoScaler()
        self.actuator = actuator

    def provision(self, tenant_id: str,
                  quotas: Optional[Dict[ResourceType, float]] = None) -> ProvisionResult:
        notes: List[str] = []
        if tenant_id not in [t["tenant_id"] for t in self.tenants.list_tenants()]:
            self.tenants.register_tenant(tenant_id)
            notes.append(f"registered tenant {tenant_id}")
        if quotas:
            for rt, limit in quotas.items():
                self.quotas.set_tenant_quota(tenant_id, rt, limit)
        return ProvisionResult(
            tenant_id=tenant_id,
            quota={rt.value: self.quotas.get_quota(tenant_id, rt)
                   for rt in ResourceType},
            notes=notes)

    def evaluate_scaling(self, pool_id: str,
                         forecast_demand: float) -> Dict[str, Any]:
        pool = self.pools.pools.get(pool_id)
        if pool is None:
            raise KeyError(f"unknown pool {pool_id!r}")
        decision = self.autoscaler.evaluate(pool, forecast_demand)
        result: Dict[str, Any] = {
            "decision": decision.to_dict()
            if hasattr(decision, "to_dict") else str(decision),
            "applied": False,
            "mode": "recommendation_only",
        }
        if self.actuator is not None:
            try:
                result["applied"] = bool(self.actuator(decision))
                result["mode"] = "actuated"
            except Exception as exc:
                result["error"] = str(exc)
        else:
            result["note"] = ("no cluster actuator configured; decision is a "
                              "recommendation only (see module docstring)")
        return result

    def statement(self, tenant_id: str) -> Dict[str, Any]:
        return self.billing.get_statement(tenant_id)
