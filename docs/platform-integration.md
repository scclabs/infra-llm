# `scclabs` Platform Integration (`bz1-dev1`)

This document records the live deployment topology of the `scclabs` platform on cluster `bz1-dev1` as audited on **2026-12-19**, and defines how `infra-llm` consumes each component.

## 1. Live `bz1-dev1` Hardware & Storage Inventory

### GPU Nodes
| Node | Hardware | Capacity | Taints / Status (2026-12-19) | Planned Role |
| --- | --- | --- | --- | --- |
| `gn-10-243-145-105` | 8× RTX 5090, Xeon 6530 (128C), 1006 GiB RAM, 2×25GbE RDMA | `nvidia.com/gpu: 8`, `rdma/hca: 100` | Healthy (`elastic-5090-rdma`) | **Training Node 1** |
| `gn-10-243-145-106` | 8× RTX 5090, Xeon 6530 (128C), 1006 GiB RAM, 2×25GbE RDMA | `nvidia.com/gpu: 8`, `rdma/hca: 100` | **Tainted** `scclabs.dev/node-unhealthy=true:NoSchedule` (`ReadonlyFilesystem: EXT4-fs (nbd1)`) | **Training Node 2** (after remediation) |
| `gn-10-243-145-103` | 8× RTX 5090, Xeon 6530 (128C), 1006 GiB RAM, 2×25GbE RDMA | `nvidia.com/gpu: 8`, `nvidia.com/vgpu: 32`, `rdma/hca: 100` | Tainted `scclabs.dev/vgpu:NoSchedule` | **Eval / Serving / RL Rollout / DevBox** |

### Preconfigured `InstanceType` Flavors (`workspace.scclabs.dev`)
- `gpu-5090-8x`: `88 CPU / 900Gi RAM / 8× RTX 5090 / Multus RDMA (k8s.v1.cni.cncf.io/networks: spiderpool/hca, rdma/hca: 1)`
- `gpu-5090-4x`: `62 CPU / 495Gi RAM / 4× RTX 5090`
- `gpu-5090-2x`: `31 CPU / 247Gi RAM / 2× RTX 5090`
- `gpu-5090-1x`: `15 CPU / 123Gi RAM / 1× RTX 5090`

### StorageClasses & Registry
- **Shared Filesystems (RWX)**: `shared-gpfs` (`spectrumscale.csi.ibm.com`), `shared-vast-cs` (`csi.vastdata.com`), `shared-juice` (`csi.juicefs.com`), `arcio-hybrid` (`csi.arcio.io`), `shared-nfs` (`nfs.csi.k8s.io`)
- **Local / Block**: `local-nvme` (`rancher.io/local-path`, WaitForFirstConsumer), `block-nvme` (`rbd.csi.ceph.com`)
- **Harbor Registry**: `cr.dev1.bz1.paratera.com:7443` (with proxy mirrors for `docker.io`, `ghcr.io`, `nvcr.io`, `quay.io`, `registry.k8s.io`)
- **Shared Gateway**: `gateway-system/shared` (`agentgateway`, domain `dev1.bz1.paratera.com`)

---

## 2. Installed Platform Releases & Configuration Audit

| Component | Namespace | Chart / Version | Key Active Config on `bz1-dev1` |
| --- | --- | --- | --- |
| `workspace` | `workspace-system` | `workspace-0.27.0` | Harbor auto-robot, Cilium network isolation, Kueue queues (`ondemand`/`spot`), `forbidLatestTag: true`, Multus RDMA (`spiderpool/hca`) |
| `training` | `training-system` | `training-0.11.1` | `webhook.failurePolicy: Fail`, `defaultSharedMemorySize: 8Gi`, `allowRDMAIPCLock: false`, unhealthy condition watch includes `GPUUnhealthy`, `RoCELinkUnhealthy`, `ReadonlyFilesystem` |
| `infersvc` | `infersvc-system` | `infersvc-0.6.0` | `integrations.workspace.enabled: true`, `rolloutHTTPControl: true`, `epp.defaultMode: Shared`, `webhook.failurePolicy: Fail` |
| `modelhub` | `modelhub-system` | `modelhub-0.3.0` | Metrics enabled; **no `ClusterModelPool` / `ClusterModel` provisioned yet** |
| `datadock` | `datadock-system` | `datadock-0.2.0` | `admissionPolicy.requireWebhookInjection: true`; **no `ClusterDatasetPool` / `ClusterDataset` provisioned yet** |
| `imgbuild` | `imgbuild-system` | `imgbuild-0.6.1` | `registry: cr.dev1.bz1.paratera.com:7443`, `pushAuthMode: token-exchange`, `maxBuildMemoryLimit: 32Gi`, `maxImageSize: 50Gi`, `layerCompression: zstd` |
| `nodehealth` | `nodehealth-system` | `nodehealth-0.4.0` | Active NodeReport lifecycle + automatic unhealthy tainting |
| `observability` | `observability-system` | `observability-0.1.0` | Prometheus ServiceMonitors + Grafana tenant views |

---

## 3. End-to-End Integration Flow

```mermaid
flowchart TD
    WS["1. Workspace (infra-llm)\nNamespace · Kueue Queue · Harbor Robot"]
    IB["2. ImageBuild (imgbuild)\nCUDA + ms-swift + verl -> Harbor"]
    MH["3. ModelHub (ModelSyncJob)\nQwen/Qwen4-35B-A3B -> shared-gpfs RO Pool"]
    DD["4. DataDock (ClusterDataset)\nVerified Infra CoT v1 -> RO Pool"]
    TT_PRE["5. TrainTask (Preflight)\n16-GPU RoCEv2 NCCL Benchmark"]
    TT_SFT["6. TrainTask (SFT)\n16-GPU FSDP2 ms-swift -> Checkpoints PVC"]
    IS_EVAL["7. InferenceService + ModelRoute\nvLLM Eval & Beta Serving"]
    RL["8. TrainTask (RLVR) <-> RolloutChannel <-> InferenceService (RLRollout)\n16-GPU Actor + 8-GPU vLLM Online GRPO"]

    WS --> IB
    WS --> MH
    WS --> DD
    IB --> TT_PRE --> TT_SFT
    MH --> TT_SFT
    DD --> TT_SFT
    TT_SFT --> IS_EVAL
    TT_SFT --> RL
    MH --> IS_EVAL
```

## 4. Early Integration Gaps Identified (Tracked in `docs/platform-issues.md`)

1. **`training` `allowRDMAIPCLock: false` & `defaultSharedMemorySize: 8Gi`**: Need to verify during M1 NCCL preflight whether non-privileged `TrainTask` containers on `gpu-5090-8x` hit `ibv_reg_mr` memory lock limits or `/dev/shm` exhaustion with 8 GPUs × PyTorch DataLoader.
2. **`training` ↔ `modelhub` / `datadock` mounting mode**: `training` on `bz1-dev1` currently has default flags (`--enable-modelhub-integration` not explicitly set in Helm values), while `modelhub` v0.3.0 & `datadock` v0.2.0 use Pod annotation webhook injection (`modelhub.scclabs.dev/mounts`, `datadock.scclabs.dev/mounts`). We will test whether `TrainTask.spec.podAnnotations` cleanly triggers both webhooks or if `training` needs an adapter update.
3. **`infersvc` ↔ `modelhub` contract alignment**: `infersvc` CRD documentation references `ModelArtifact/ModelCache` while `modelhub` v0.3.0 exposes `ClusterModel`/`Model` + Pod annotations. We will verify/align this directly in `scclabs/infersvc` and `scclabs/modelhub`.
4. **`gn-10-243-145-106` readonly `nbd1` taint**: Blocks 2-node 16-GPU scheduling until diagnosed and cleared.
