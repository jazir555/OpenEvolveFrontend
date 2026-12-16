"""Tests for the multi-tenancy facade (real logic, honest infra gating)."""
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)

import pytest


from engines.solutions.multi_tenancy import (
    TenantProvisioner,
    QuotaManager,
    ResourceType,
    ResourcePoolManager,
    ResourcePool,
    AutoScaler,
)


def test_quota_enforcement():
    q = QuotaManager()
    q.set_tenant_quota("t1", ResourceType.CPU, 4.0)
    assert q.get_quota("t1", ResourceType.CPU) == 4.0


def test_provision_registers_tenant():
    p = TenantProvisioner(quota_manager=QuotaManager(),
                          pool_manager=ResourcePoolManager())
    res = p.provision("tenant-a", {ResourceType.CPU: 8.0})
    assert res.quota["cpu"] == 8.0
    assert any("registered" in n for n in res.notes)


def test_scaling_recommendation_only_without_actuator():
    pm = ResourcePoolManager()
    pool = ResourcePool(pool_id="p1", name="p1", resource_type=ResourceType.CPU,
                        total_capacity=10.0, available_capacity=0.5,
                        allocated_capacity=9.5)
    pm.pools["p1"] = pool
    p = TenantProvisioner(pool_manager=pm, autoscaler=AutoScaler())
    out = p.evaluate_scaling("p1", forecast_demand=20.0)
    assert out["applied"] is False
    assert out["mode"] == "recommendation_only"


def test_scaling_actuated_with_actuator():
    pm = ResourcePoolManager()
    pool = ResourcePool(pool_id="p2", name="p2", resource_type=ResourceType.CPU,
                        total_capacity=10.0, available_capacity=0.5,
                        allocated_capacity=9.5)
    pm.pools["p2"] = pool
    seen = []
    p = TenantProvisioner(pool_manager=pm, autoscaler=AutoScaler(),
                          actuator=lambda d: seen.append(d) or True)
    out = p.evaluate_scaling("p2", forecast_demand=20.0)
    assert out["applied"] is True and out["mode"] == "actuated"
    assert len(seen) == 1


def test_unknown_pool_raises():
    p = TenantProvisioner(pool_manager=ResourcePoolManager())
    with pytest.raises(KeyError):
        p.evaluate_scaling("nope", 1.0)

