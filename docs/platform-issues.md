# `scclabs` Platform Issues & Dogfooding Tracker

Every platform bug, integration gap, or ergonomic improvement encountered while training `infra-llm` on `bz1-dev1` is tracked here. Per [`AGENTS.md`](../AGENTS.md), genuine platform bugs MUST be fixed in the upstream `scclabs/*` repository by spawning an Agent, tested, and rolled out to `bz1-dev1`.

## Issue Register

| ID | Date | Component | Severity | Status | Summary | Upstream Fix / PR | `bz1-dev1` Rollout |
| --- | --- | --- | :---: | :---: | --- | --- | --- |
| `PLAT-001` | 2026-12-19 | `nodehealth` / `loop-csi` / `arcio` | High | `Open` | `gn-10-243-145-106` is tainted `scclabs.dev/node-unhealthy=true:NoSchedule` due to `ReadonlyFilesystem=True` (`EXT4-fs (nbd1): Remounting filesystem read-only` at `2026-12-19 19:51:22 +0800`). Blocks 2-node 16-GPU scheduling in `elastic-5090-rdma`. | _Pending investigation_ | _Pending_ |
| `PLAT-002` | 2026-12-19 | `training` | Medium | `Watch` | `bz1-dev1` Helm values set `controller.allowRDMAIPCLock: false` and `defaultSharedMemorySize: 8Gi`. Verify during M1 16-GPU RoCEv2 NCCL preflight whether `ibv_reg_mr` requires `IPC_LOCK` and whether 8-GPU PyTorch/ms-swift workers need larger `/dev/shm`. | _Verify in M1 preflight_ | — |
| `PLAT-003` | 2026-12-19 | `infersvc` / `modelhub` | Medium | `Watch` | `infersvc` CRD `spec.modelRef` documents `ModelArtifact/ModelCache`, while `modelhub` v0.3.0 provides `ClusterModel`/`Model` with Pod annotation injection (`modelhub.scclabs.dev/mounts`). Align contract or add native `ClusterModel` adapter in `infersvc` (and `training`). | _Verify in M1/M2_ | — |
| `PLAT-004` | 2026-12-19 | `modelhub` / `datadock` | Low | `Open` | Neither `ClusterModelPool` nor `ClusterDatasetPool` is provisioned yet on `bz1-dev1`; need standardized `shared-gpfs` / `shared-vast-cs` pool definitions and publisher RBAC for `ModelSyncJob` & `datadock-publish`. | _Provision in M1_ | — |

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
