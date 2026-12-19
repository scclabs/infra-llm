# `scclabs` Platform Issues & Dogfooding Tracker

Every platform bug, integration gap, or ergonomic improvement encountered while training `infra-llm` on `bz1-dev1` is tracked here. Per [`AGENTS.md`](../AGENTS.md), genuine platform bugs MUST be fixed in the upstream `scclabs/*` repository by spawning an Agent, tested, and rolled out to `bz1-dev1`.

## Issue Register

| ID | Date | Component | Severity | Status | Summary | Upstream Fix / PR | `bz1-dev1` Rollout |
| --- | --- | --- | :---: | :---: | --- | --- | --- |
| `PLAT-001` | 2026-12-19 | `nodehealth` / `npd` | High | `Resolved` | `gn-10-243-145-106` was quarantined (`scclabs.dev/node-unhealthy=true:NoSchedule`) due to stale `ReadonlyFilesystem=True` from a removed ephemeral `nbd1` block test; host disks (`/dev/sda2`, NVMe) were healthy. Restarted NPD pod on `106`, confirmed all conditions `False`, untainted node; `elastic-5090-rdma` recovered to 2 healthy nodes / 16 GPUs (15 free). | Operational recovery; consider NPD nbd filter | Recovered 2026-12-19 |
| `PLAT-002` | 2026-12-19 | `training` | Medium | `Resolved` | Verified via `nccl-preflight-8gpu-1node` on `gn-10-243-145-105`: `training` automatically injects `/dev/shm` = `450Gi` and `ulimit -l` = `unlimited`, achieving **33.15 GB/s avg / 37.11 GB/s peak busbw** across all 8× RTX 5090s with 0 errors. | Verified healthy | Preflight passed 2026-12-19 |
| `PLAT-003` | 2026-12-19 | `infersvc` / `modelhub` | Medium | `Resolved` | Implemented native ModelHub v0.3.0 `ClusterModel` / `Model` Shadow PVC adapter + `spec.modelRef.version` + `WarmingCache` 15s requeue + ClusterRole RBAC in `scclabs/infersvc`. | [scclabs/infersvc#95](https://github.com/scclabs/infersvc/pull/95) (`8d48d43`, `v0.6.0`) | Upgraded `bz1-dev1` rev 20 (`infersvc-0.6.0`, `--enable-modelhub-adapter=true`) |
| `PLAT-004` | 2026-12-19 | `modelhub` / `datadock` / `storage` | Low | `Resolved` | Upgraded pools from 10 GiB-capped `shared-nfs` to dedicated `shared-vast-cs` (`modelhub-vast-cs-rw` 500Gi, `datadock-vast-cs-rw` 200Gi); fixed `local-path-storage` helper image from Docker Hub `busybox` to Harbor proxy `busybox:1.36`; fixed `datadock-publish` nonroot uid `65532` staging ownership and verified `ClusterDataset/infra-cot-sft:v2` ROX mount injection. | Operational setup | Verified 2026-12-19 |
| `PLAT-005` | 2026-12-19 | `modelhub` | Medium | `Resolved` | Fixed `ParseModelConfigJSON` (Transformers v5 nested `text_config` `max_position_embeddings`/`dtype`/MoE params + custom `.py` `RequiresTrustRemoteCode`) and added thread-safe 15s periodic progress logging to `modelhub-publish download`. | [scclabs/modelhub#15](https://github.com/scclabs/modelhub/pull/15) (`7a9f077`) & [#16](https://github.com/scclabs/modelhub/pull/16) (`v0.3.1`) | Upgraded `bz1-dev1` rev 6 (`modelhub-0.3.1`) |
| `PLAT-006` | 2026-12-19 | `imgbuild` | High | `Resolved` | Importing `docker.io/vllm/vllm-openai:qwen4` (1.35 GB CUDA blobs) through Harbor pull-through proxy cache failed with `Content-Length header 0`: `blobRetryTransport` only retried 4 times (~7s). Raised defaults to 18 attempts (`2s..20s` cap, ~290s total) with context-aware cancellation & delay logging. | [scclabs/imgbuild#59](https://github.com/scclabs/imgbuild/pull/59) (`670a0b0`) & [#60](https://github.com/scclabs/imgbuild/pull/60) (`v0.6.3`) | Upgraded `bz1-dev1` rev 38 (`imgbuild-0.6.3`) |
| `PLAT-007` | 2026-12-19 | `imgbuild` | Low | `Open` | Observed during failure events: Kubernetes rejects `Event` creation when formatted `imgbuild` failure message exceeds 1024 characters; truncate event message cleanly. | _Backlog_ | — |
| `PLAT-008` | 2026-12-19 | `modelhub` | High | `Resolved` | Added configurable per-file retry (8 attempts, exponential backoff honoring `Retry-After`) + HTTP `Range` `.part` resume with exact progress byte accounting & 3-way error classification in `internal/hub/retry.go`, and raised `ModelSyncJob` `backoffLimit` from `2` to `5`. | [scclabs/modelhub#17](https://github.com/scclabs/modelhub/pull/17) (`4d36b41`) & [#18](https://github.com/scclabs/modelhub/pull/18) (`v0.3.2`) | Upgraded `bz1-dev1` rev 7 (`modelhub-0.3.2`, 2/2 Running) |
| `PLAT-009` | 2026-12-20 | `infersvc` / `workspace` | High | `Resolved` | `EPPMode: Shared` created a `type: ExternalName` bridge Service (`<svc>-epp`) rejected by `workspace-service-policy`. Fixed `infersvc` to gracefully fall back to `EPPModeDisabled` on `403 Forbidden` with `SharedEPPBlockedByPolicy` event and auto-select `Service` backendKind in `ModelRoute`. | [scclabs/infersvc#96](https://github.com/scclabs/infersvc/pull/96) (`7b935d9`, `v0.6.1`) | Upgraded `bz1-dev1` rev 21 (`infersvc-0.6.1`, 0 errors) |
| `PLAT-010` | 2026-12-20 | `infersvc` / `workspace` | High | `Resolved` | Added `spec.gatewaySectionName` to `ModelRoute` and configurable manager/Helm default Gateway flags (`gateway.defaultName=shared`, `defaultNamespace=gateway-system`, `defaultSectionName=https`). Verified `HTTPRoute/mroute-infra-llm-route` `Accepted=True`, `ResolvedRefs=True` on `agentgateway`. | [scclabs/infersvc#96](https://github.com/scclabs/infersvc/pull/96) (`7b935d9`, `v0.6.1`) | Upgraded `bz1-dev1` rev 21 (`infersvc-0.6.1`) |
| `PLAT-011` | 2026-12-20 | `infersvc` | Medium | `Resolved` | Added early `reconcilePendingModelSource` before EPP/Service/Deployment creation so `InferenceService` immediately surfaces `Phase: WarmingCache` (`15s` requeue) while ModelHub `ClusterModel` is `Preparing`. | [scclabs/infersvc#96](https://github.com/scclabs/infersvc/pull/96) (`7b935d9`, `v0.6.1`) | Upgraded `bz1-dev1` rev 21 (`qwen4-35b-a3b-eval` in `WarmingCache`) |

---

## Entry Template

When adding a new issue discovered during training:

```markdown
### PLAT-XXX: <Short Title>
- **Component**: `scclabs/<repo>` (`/Users/wutz/dev/<repo>`)
- **Symptom / Reproduction**: Exact command, manifest, and error log
- **Root Cause**: Identified code path / Helm config issue
- **Agent Fix**: Link to commit / PR + verification tests run
- **Cluster Update**: Helm revision deployed to `bz1-dev1` + end-to-end re-test result
```
