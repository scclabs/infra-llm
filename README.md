# infra-llm

> Open-source engineering lab for training an **Infrastructure & AI Infrastructure specialist LLM** on a **3-node × 8×RTX 5090 (24 GPUs, 2×25GbE RoCEv2)** cluster, fully orchestrated and dogfooded on the [`scclabs`](https://github.com/scclabs) cloud-native AI training & inference platform.

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

## Mission

Build a domain-specialized reasoning and coding model for **Linux, Storage, Networking, Compute, Kubernetes, and AI Infrastructure** (covering both **SRE/Operations** and **Infra Development**), aiming to match frontier general models (target baseline: **Gemini 4 Carbon**) in infrastructure reasoning, troubleshooting, and engineering accuracy—while remaining fast and affordable to self-host.

Equally important, this repository serves as a **live dogfooding laboratory** for the `scclabs` AI platform stack on Kubernetes (`bz1-dev1`). Every pipeline stage—model sync, dataset versioning, container builds, distributed SFT, multi-role RLVR/GRPO, and online serving—runs on our own platform operators. Whenever we hit a platform bug or ergonomic gap, we fix it directly in the upstream component repo, redeploy to `bz1-dev1`, and document it in [docs/platform-issues.md](docs/platform-issues.md).

## Technical Blueprint

| Dimension | Choice | Rationale |
| --- | --- | --- |
| **Primary Base Model** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (MoE, Apache-2.0) | 35B backbone (~3.8B active) + **~20.5B Per-Layer N-gram table** (retains dense systems trivia) + ~2B MTP + native **1M context** (Gated DeltaNet + Qwen Sparse Attention). Day-0 `ms-swift` / `verl` / `vLLM` support with CPU N-gram offloading (`1TB RAM/node`). |
| **Dense Comparison Baseline** | `Qwen3.8-27B` (or future `Qwen4-27B` dense when released) | Optional ablation baseline to verify dense vs. MoE retention on hard systems parameters and Go Operator coding. |
| **Training Strategy** | Grounded CoT SFT Distillation $\rightarrow$ Deterministic Sandbox Filtering $\rightarrow$ **RLVR (GRPO)** $\rightarrow$ RAG + Tool-Use | Never pretrain from scratch on 24 GPUs; decouple reasoning/troubleshooting patterns (in weights) from fast-changing version trivia (in RAG/tools). |
| **Hardware Split (`bz1-dev1`)** | **2 nodes (16× RTX 5090)** for training + **1 node (8× RTX 5090)** for Rollout/Eval/Serving | 16 GPUs (512GB VRAM + 2TB DDR5 RAM) run 32K+ FSDP2 training with minimal cross-node 2×25GbE RDMA overhead; 8 GPUs serve high-throughput vLLM RL rollouts, sandbox verification, and internal beta inference. |
| **Target Domains** | 1. AI Infra & RDMA/GPU (30%)<br>2. Linux/Storage/eBPF Net (25%)<br>3. Kubernetes & AI Scheduling (25%)<br>4. Infra Dev: Go Operators/eBPF/IaC (20%) | Balanced across SRE multi-turn root-cause analysis and production infrastructure software engineering. |

## Platform Stack (`scclabs` on `bz1-dev1`)

| Lifecycle Stage | Component | CRD / Mechanism | Upstream Repo |
| --- | --- | --- | --- |
| Tenant & Quota | `workspace` | `Workspace`, `InstanceType` (`gpu-5090-8x`), `ResourcePool` | [`scclabs/workspace`](https://github.com/scclabs/workspace) |
| Model Registry | `modelhub` | `ClusterModelPool`, `ClusterModel`, `ModelSyncJob`, `ModelWarmup` | [`scclabs/modelhub`](https://github.com/scclabs/modelhub) |
| Dataset Versioning | `datadock` | `ClusterDatasetPool`, `ClusterDataset`, `Dataset` | [`scclabs/datadock`](https://github.com/scclabs/datadock) |
| Image Builds | `imgbuild` | `ImageBuild` $\rightarrow$ Harbor (`cr.dev1.bz1.paratera.com:7443`) | [`scclabs/imgbuild`](https://github.com/scclabs/imgbuild) |
| Distributed Training | `training` | `TrainTask` (PyTorch / Ray / multi-role, Kueue gang, TAS, preflight) | [`scclabs/training`](https://github.com/scclabs/training) |
| Serving & RL Rollout | `infersvc` | `InferenceService` (`DedicatedTenant` / `RLRollout`), `RolloutChannel`, `ModelRoute` | [`scclabs/infersvc`](https://github.com/scclabs/infersvc) |
| Node Health & Ops | `nodehealth` / `observability` / `devbox` | `NodeReport`, `MetricsView`, `DevBox` | [`scclabs/nodehealth`](https://github.com/scclabs/nodehealth) |

## Repository Layout

```text
infra-llm/
├── AGENTS.md                  # AI Agent operating protocol (platform dogfooding + cross-repo auto-fix workflow)
├── Makefile                   # Cluster audit, dry-run validation, and workflow helpers
├── docs/
│   ├── architecture.md        # Model architecture, 16+8 GPU & RoCEv2 topology, SFT -> RLVR design
│   ├── platform-integration.md # Live bz1-dev1 platform configuration & component contracts
│   ├── data-strategy.md       # Grounded data synthesis, multi-turn agent trajectories & verifiers
│   └── platform-issues.md     # Living tracker of scclabs platform bugs/improvements fixed during training
├── experiments/
│   ├── README.md              # Leaderboard & experiment index
│   └── log/                   # Chronological engineering logs (decisions, metrics, postmortems)
├── platform/                  # Declarative Kubernetes manifests for scclabs CRDs on bz1-dev1
│   ├── workspace/             # Tenant Workspace & storage PVCs
│   ├── modelhub/              # ModelSyncJob & ClusterModel templates
│   ├── datadock/              # ClusterDataset templates
│   ├── imgbuild/              # Training/RL container Dockerfile & ImageBuild CRD
│   ├── training/              # NCCL preflight, SFT, and RLVR TrainTasks
│   └── infersvc/              # vLLM serving, RLRollout InferenceService, RolloutChannel, ModelRoute
├── recipes/                   # Concrete ms-swift (SFT) & verl (GRPO) training configurations
├── data/                      # Data schemas & deterministic verification gates
└── eval/                      # Benchmark rubric & scoring methodology
```

## Roadmap

- [x] **M0: Bootstrap & Cluster Audit** — Open-source repo initialized, `Qwen4-35B-A3B` selected, `bz1-dev1` platform stack audited.
- [ ] **M1: Platform Readiness & NCCL Baseline** — Remediate `gn-10-243-145-106`, provision `infra-llm` Workspace, ModelHub/DataDock pools, build `qwen4` train image via `imgbuild`, and run 16-GPU RoCEv2 NCCL preflight via `TrainTask`.
- [ ] **M2: Eval Harness & Baselines** — Build 300–500 real-world Infra benchmark tasks; score Gemini 4 Carbon (target) vs. base `Qwen4-35B-A3B` (via `infersvc`).
- [ ] **M3: Grounded CoT Data Pipeline & SFT v1** — Synthesize & sandbox-verify 30k–50k Infra CoT + multi-turn trajectories; publish to `datadock`; run 16-GPU FSDP2 SFT via `TrainTask`.
- [ ] **M4: RLVR (GRPO) Online Post-Training** — Couple 16-GPU `TrainTask` with 8-GPU `infersvc` (`poolMode: RLRollout` + `RolloutChannel`) over executable Go/K8s/Chaos verifiers.
- [ ] **M5: Open Release & Continuous Flywheel** — Publish model weights, eval scores, reproducible recipes, and all upstream `scclabs` platform improvements.

## Quick Commands

```bash
# Inspect bz1-dev1 GPU nodes, platform components, and current readiness
make cluster-status

# Server-side dry-run validate platform CRD manifests against bz1-dev1
make validate-manifests
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
