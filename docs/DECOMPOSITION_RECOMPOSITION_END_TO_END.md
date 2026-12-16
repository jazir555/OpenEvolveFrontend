# Decomposition → Recomposition End-to-End (Unified Guide)

**Status:** verified-where-marked-[V]; everything else is [TBD].
Post-Wave-1 unified entry point. Canonical deep references live in
`docs/Decomposition/`; this file only stitches them into one runnable path.

## 1. Pipeline (5 stages, all [V] — files exist in tree)

```
problem -> DECOMPOSE -> SOLVE SUBPROBLEMS -> RECOMPOSE -> VALIDATE
```

| Stage | Implementation [V] | Canonical doc |
|---|---|---|
| Decompose | `engines/other/decomposition_engine.py` | `docs/Decomposition/DECOMPOSITION_ENGINE_COMPLETE_USER_GUIDE.md` |
| Subproblem model | `engines/other/subproblem.py` | `docs/Decomposition/DECOMPOSITION_RECOMPOSITION_COMPLETE_GUIDE.md` |
| Solve / evolve | `engines/solutions/solution_assembler.py`, `solution_manager.py`, `solution_validation_pipeline.py` | `docs/Decomposition/DECOMPOSITION_RECOMPOSITION_OPENEVOLVE_INTEGRATION_SUMMARY.md` |
| Recompose | `engines/other/problem_recomposition.py` | `docs/Decomposition/PROBLEM_RECOMPOSITION_QUICK_REFERENCE.md`, `RECOMPOSITION_DISCOVERY_MASTER_REPORT.md` |
| Deterministic recomposition | `docs/Decomposition/ROMA_DETERMINISTIC_RECOMPOSITION.md` (design) | same file |
| Strategy catalog | — | `docs/Decomposition/DECOMPOSITION_STRATEGY_README.md`, `MISSING_DECOMPOSITION_STRATEGIES_DOCUMENTATION.md` |
| Workflow integration | `engines/other/workflow_engine.py` (NOT owned here — do not edit) | `docs/Decomposition/DECOMPOSITION_WORKFLOW_INTEGRATION_ARCHITECTURE.md` |

## 2. Minimal runnable path [V]

1. Build a decomposition request per
   `DECOMPOSITION_ENGINE_COMPLETE_USER_GUIDE.md`.
2. Decompose with `engines/other/decomposition_engine.py`
   (see `decomposition_engine_lean_quick_reference.md` for the Lean path).
3. Solve subproblems; assemble with
   `engines/solutions/solution_assembler.py`.
4. Recompose with `engines/other/problem_recomposition.py`; check the
   separation rules in `PROBLEM_RECOMPOSITION_SEPARATION_SUMMARY.md`.
5. Validate with `engines/solutions/solution_validation_pipeline.py`.

Quick references: `DECOMPOSITION_RECOMPOSITION_QUICK_REFERENCE.md`,
`FLOW_DECOMPOSITION_QUICK_REFERENCE.md`.

## 3. Known gaps (from gap docs, not re-verified here)

- `DECOMPOSITION_GAP_ANALYSIS.md` / `DECOMPOSITION_GAPS_FIXED.md` /
  `DECOMPOSITION_IMPLEMENTATION_TASKS.md` list open work. Treat any item
  there as [TBD] until re-verified against the current tree.
- `MISSING_DECOMPOSITION_STRATEGIES_DOCUMENTATION.md` enumerates strategies
  without implementations — [TBD].
- Master roadmap `DECOMPOSITION_RECOMPOSITION_MASTER_ROADMAP.md` is the
  planning source of truth; its "Documentation Gaps" section is what
  motivated this file.

## 4. Ownership boundary

This guide is docs-only. Engine edits belong to the owning agents:
service tree, `workflow_engine.py`, `integrations/`, `knowledge_engine/`,
gauntlet files are explicitly out of scope for the authoring agent.
