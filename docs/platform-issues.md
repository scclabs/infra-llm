# `scclabs` Platform Issues & Dogfooding Tracker

Every platform bug, integration gap, or ergonomic improvement encountered while training `infra-llm` on `bz1-dev1` is tracked here. Per [`AGENTS.md`](../AGENTS.md), genuine platform bugs MUST be fixed in the upstream `scclabs/*` repository by spawning an Agent, tested, and rolled out to `bz1-dev1`.

## Issue Register

| ID | Date | Component | Severity | Status | Summary | Upstream Fix / PR | `bz1-dev1` Rollout |
| --- | --- | --- | :---: | :---: | --- | --- | --- |
| `PLAT-001` | 2026-12-19 | `nodehealth` / `npd` | High | `Resolved` | `gn-10-243-145-106` was quarantined (`scclabs.dev/node-unhealthy=true:NoSchedule`) due to stale `ReadonlyFilesystem=True` from a removed ephemeral `nbd1` block test; host disks (`/dev/sda2`, NVMe) were healthy. Restarted NPD pod on `106`, confirmed all conditions `False`, untainted node; `elastic-5090-rdma` recovered to 2 healthy nodes / 16 GPUs (15 free). | Operational recovery; consider NPD nbd filter | Recovered 2026-12-19 |
| `PLAT-002` | 2026-12-19 | `training` | Medium | `Testing` | `bz1-dev1` Helm values set `controller.allowRDMAIPCLock: false` and `defaultSharedMemorySize: 8Gi`. Actively testing via `nccl-rdma-preflight-2x4` whether RoCEv2 `ibv_reg_mr` requires `IPC_LOCK` and whether 8-GPU PyTorch/ms-swift workers need larger `/dev/shm`. | _Pending M1 preflight output_ | — |
| `PLAT-003` | 2026-12-19 | `infersvc` / `modelhub` | Medium | `In Progress` | Confirmed: `infersvc/internal/adapters/modelhub` only resolves legacy `ModelArtifact`/`ModelCache`, failing with `NoMatchError` against live `modelhub v0.3.0` (`ClusterModel`/`Model` + Shadow PVC `modelhub-pool-<pool>`). | _Agent dispatched to `scclabs/infersvc`_ | _Pending PR merge_ |
| `PLAT-004` | 2026-12-19 | `modelhub` / `datadock` | Low | `Resolved` | Provisioned VAST all-flash NFS RW PVCs (`modelhub-public-vast-rw`, `datadock-public-vast-rw`), publisher RBAC, `ClusterModelPool/public-vast`, and `ClusterDatasetPool/public-vast`. Verified automatic ROX Shadow PVC projection into `infra-llm`. | Operational setup | Provisioned 2026-12-19 |
| `PLAT-005` | 2026-12-19 | `modelhub` | Medium | `In Progress` | Two gaps hit during `Qwen/Qwen4-35B-A3B` sync: (1) `ParseModelConfigJSON` only reads top-level `max_position_embeddings` and `torch_dtype`, missing Transformers v5 nested `text_config.max_position_embeddings` & `text_config.dtype` (used by Qwen4/VLM models) as well as custom tokenizer `.py` (`RequiresTrustRemoteCode`); (2) `modelhub-publish download` emits zero progress logs during 100GB+ shard downloads. | _Agent dispatched to `scclabs/modelhub`_ | _Pending PR merge_ |
| `PLAT-006` | 2026-12-19 | `imgbuild` | High | `In Progress` | Importing `docker.io/vllm/vllm-openai:qwen4` (1.35 GB CUDA blobs) through Harbor pull-through proxy cache failed with `Content-Length header 0 does not match expected size`: `blobRetryTransport` in `pkg/executor/registry.go` only retries 4 times (`1s+2s+4s=7s`), far too short for Harbor proxy cache to warm 1GB+ blobs from upstream. | _Agent dispatched to `scclabs/imgbuild`_ | _Pending PR merge_ |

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
