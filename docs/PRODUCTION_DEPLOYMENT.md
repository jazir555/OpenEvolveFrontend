# Production Deployment (Verified Reality, Post-Wave-1)

**Rule followed:** every [V] item below was checked against the tree on
2026-12-16. Anything not checkable is marked [TBD] — not invented.

## 1. Verified artifacts [V]

| Artifact | Path [V] |
|---|---|
| Docker build | `Dockerfile` |
| Base compose | `docker-compose.yml` (+ `docker-compose.infrastructure.yml`, `docker-compose.neo4j.yml`, `docker-compose.loongflow-core.yml`) |
| Production compose | `deploy/production/docker-compose.production.yml` |
| Production env template | `deploy/production/.env.production.example` |
| Production reverse proxy | `deploy/production/nginx.conf` |
| Staging assets | `deploy/staging/` |
| Monitoring assets | `deploy/monitoring/` |
| Deploy scripts | `deploy/deploy_docker.sh`, `deploy/deploy_local.sh`, `deploy/README.md`, `deploy/scripts/`, `deploy/plans/` |
| GitLab CI | `.gitlab-ci.yml` (stages: install/validate/test/build/security/deploy) |
| Jenkins | `Jenkinsfile` (Initialize/Install/Lint/Unit/Integration/Contract/Security/Build/Deploy-staging/Smoke/Deploy-production/Smoke) |
| GitHub Actions (new, Wave-1) | `.github/workflows/ci-cd.yml` — mirrors the GitLab/Jenkins stages; YAML-validated. Workflow *runs* not yet observed — [TBD] green run |
| CI/CD docs | `docs/deployment/CI_CD.md`, `CI_CD_QUICKSTART.md`, `WORKFLOW_REFERENCE.md`, `DEPLOYMENT_SUMMARY.md`, `RECOVERY_INSTRUCTIONS.md` |

## 2. Verified deploy flow [V — static, not executed]

1. CI: install -> validate (eslint/tsc/prettier) -> test (`npm run test:ci`,
   pytest) -> build (`tsc`, docker) -> security (audit/semgrep/bandit).
2. CD: staging deploy + smoke (`npm run test:smoke -- --env=staging`),
   then production deploy + smoke. (Jenkinsfile lines verified statically;
   no live cluster access from this agent.)
3. Production serving: `docker-compose.production.yml` + `nginx.conf`
   + `.env.production.example` (copy to `.env.production`, never commit secrets).

## 3. Explicitly TBD (do not treat as done)

- [TBD] Green CI run of the new GitHub Actions workflow on a real runner.
- [TBD] Kubernetes manifests / Helm chart (`KUBECONFIG`/`HELM_TIMEOUT` are
  referenced in GitLab vars, but no manifests were verified in-tree).
- [TBD] Secrets management (Vault/SOPS/CI secrets wiring) — `.env` files only.
- [TBD] Production smoke-test results, SLOs, rollback drill records.
- [TBD] Monitoring dashboards beyond `deploy/monitoring/` file presence
  (contents not validated end-to-end).
- [TBD] Database migration story for production (`engines/other/migrations.py`
  exists but its production wiring was not verified).

## 4. Recovery

See `docs/deployment/RECOVERY_INSTRUCTIONS.md` (+ `RECOVERY_INSTRUCTIONS1.md`).
Untested here — [TBD] drill.
