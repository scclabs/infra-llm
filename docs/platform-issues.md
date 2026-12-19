# `scclabs` Platform Issues & Dogfooding Tracker

Every platform bug, integration gap, or ergonomic improvement encountered while training `infra-llm` on `bz1-dev1` is tracked here. Per [`AGENTS.md`](../AGENTS.md), genuine platform bugs MUST be fixed in the upstream `scclabs/*` repository by spawning an Agent, tested, and rolled out to `bz1-dev1`.

## Issue Register

| ID | Date | Component | Severity | Status | Summary | Upstream Fix / PR | `bz1-dev1` Rollout |
| --- | --- | --- | :---: | :---: | --- | --- | --- |
| `PLAT-001` | 2026-12-19 | `nodehealth` / `npd` | High | `Resolved` | `gn-10-243-145-106` was quarantined (`scclabs.dev/node-unhealthy=true:NoSchedule`) due to stale `ReadonlyFilesystem=True` from a removed ephemeral `nbd1` block test; host disks (`/dev/sda2`, NVMe) were healthy. Restarted NPD pod on `106`, confirmed all conditions `False`, untainted node; `elastic-5090-rdma` recovered to 2 healthy nodes / 16 GPUs (15 free). | Operational recovery; consider NPD nbd filter | Recovered 2026-12-19 |
| `PLAT-002` | 2026-12-19 | `training` | Medium | `Testing` | `bz1-dev1` Helm values set `controller.allowRDMAIPCLock: false` and `defaultSharedMemorySize: 8Gi`. Actively testing via `nccl-rdma-preflight-2x4` whether RoCEv2 `ibv_reg_mr` requires `IPC_LOCK` and whether 8-GPU PyTorch/ms-swift workers need larger `/dev/shm`. | _Pending M1 preflight output_ | — |
| `PLAT-003` | 2026-12-19 | `infersvc` / `modelhub` | Medium | `Resolved` | Implemented native ModelHub v0.3.0 `ClusterModel` / `Model` Shadow PVC adapter + `spec.modelRef.version` + `WarmingCache` 15s requeue + ClusterRole RBAC in `scclabs/infersvc`. | [scclabs/infersvc#95](https://github.com/scclabs/infersvc/pull/95) (`8d48d43`, `v0.6.0`) | Upgraded `bz1-dev1` rev 20 (`infersvc-0.6.0`, `--enable-modelhub-adapter=true`) |
| `PLAT-004` | 2026-12-19 | `modelhub` / `datadock` | Low | `Resolved` | Provisioned VAST all-flash NFS RW PVCs (`modelhub-public-vast-rw`, `datadock-public-vast-rw`), publisher RBAC, `ClusterModelPool/public-vast`, and `ClusterDatasetPool/public-vast`. Verified automatic ROX Shadow PVC projection into `infra-llm`. | Operational setup | Provisioned 2026-12-19 |
| `PLAT-005` | 2026-12-19 | `modelhub` | Medium | `Resolved` | Fixed `ParseModelConfigJSON` (Transformers v5 nested `text_config` `max_position_embeddings`/`dtype`/MoE params + custom `.py` `RequiresTrustRemoteCode`) and added thread-safe 15s periodic progress logging to `modelhub-publish download`. | [scclabs/modelhub#15](https://github.com/scclabs/modelhub/pull/15) (`7a9f077`) & [#16](https://github.com/scclabs/modelhub/pull/16) (`v0.3.1`) | Upgraded `bz1-dev1` rev 6 (`modelhub-0.3.1`) |
| `PLAT-006` | 2026-12-19 | `imgbuild` | High | `Resolved` | Importing `docker.io/vllm/vllm-openai:qwen4` (1.35 GB CUDA blobs) through Harbor pull-through proxy cache failed with `Content-Length header 0`: `blobRetryTransport` only retried 4 times (~7s). Raised defaults to 18 attempts (`2s..20s` cap, ~290s total) with context-aware cancellation & delay logging. | [scclabs/imgbuild#59](https://github.com/scclabs/imgbuild/pull/59) (`670a0b0`) & [#60](https://github.com/scclabs/imgbuild/pull/60) (`v0.6.3`) | Upgraded `bz1-dev1` rev 38 (`imgbuild-0.6.3`) |
| `PLAT-007` | 2026-12-19 | `imgbuild` | Low | `Open` | Observed during failure events: Kubernetes rejects `Event` creation when formatted `imgbuild` failure message exceeds 1024 characters; truncate event message cleanly. | _Backlog_ | — |
| `PLAT-008` | 2026-12-19 | `modelhub` | High | `In Progress` | `internal/hub/hub.go` `fetch()` has zero per-file retry and deletes `.part` on premature CDN EOF (`size mismatch`), causing any single transient CDN drop during a 105.9 GiB download to abort the entire 8-way `errgroup` and exhaust Job `backoffLimit`. | _Agent dispatched to `scclabs/modelhub` (`v0.3.2`)_ | _Pending PR merge_ |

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
