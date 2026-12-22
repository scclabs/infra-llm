# infra-llm

> Open-source engineering lab for training an **Infrastructure & AI Infrastructure specialist LLM** on a **3-node × 8×RTX 5090 (24 GPUs, 2×25GbE RoCEv2)** cluster, fully orchestrated and dogfooded on the [`scclabs`](https://github.com/scclabs) cloud-native AI training & inference platform.

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Infra--LLM--Qwen4--35B--A3B-yellow)](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B)
[![Hugging Face LoRA](https://img.shields.io/badge/%F0%9F%A4%97%20LoRA-r96%20(631%20MB)-orange)](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B-LoRA)

## Open-Source Weights (Apache-2.0)

| Artifact | Hugging Face Repo | Size | Description |
| --- | --- | :---: | --- |
| **Full Merged BF16 Weights** | [`scclabs/Infra-LLM-Qwen4-35B-A3B`](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B) | `105.8 GiB` (33 shards) | Ready to serve directly with Day-0 `vLLM` (`TP=4`, `~215 tok/s` on 4× RTX 5090) |
| **Standalone Combined LoRA** | [`scclabs/Infra-LLM-Qwen4-35B-A3B-LoRA`](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B-LoRA) | `631 MB` (`r=96, alpha=192`) | Exact BF16 combination of Stage A RFT + Stage B RLVR-DPO on top of `Qwen/Qwen4-35B-A3B` |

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
| Model Registry | `modeldock` | `ClusterModelPool`, `ClusterModel`, `ModelSyncJob`, `ModelWarmup` | [`scclabs/modeldock`](https://github.com/scclabs/modeldock) |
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
│   ├── modeldock/              # ModelSyncJob & ClusterModel templates
│   ├── datadock/              # ClusterDataset templates
│   ├── imgbuild/              # Training/RL container Dockerfile & ImageBuild CRD
│   ├── training/              # NCCL preflight, SFT, and RLVR TrainTasks
│   └── infersvc/              # vLLM serving, RLRollout InferenceService, RolloutChannel, ModelRoute
├── recipes/                   # Concrete ms-swift (SFT) & verl (GRPO) training configurations
├── data/                      # Data schemas & deterministic verification gates
└── eval/                      # Benchmark rubric & scoring methodology
```

## Results (80 Held-Out Tasks: InfraBench v1 + 10-Domain InfraBench v2 Extra-40)

Trained on **1 node × 8× RTX 5090** (`bz1-dev1`) via `scclabs` end-to-end (`modeldock` + `datadock` + `imgbuild` + `training` + `infersvc` + `workspace`) while fixing & shipping **12 upstream platform PRs** across 5 `scclabs/*` repos (and achieving a **10× training speedup** by moving Qwen4's 39 GiB PLE mmap cache from GPFS to `/dev/shm` tmpfs):

| Model / Variant (`vLLM TP=4, max_tokens=6144`) | InfraBench v1 (40) | InfraBench v2 (40, 10 Domains) | **80-Task Combined** | Exec Pass (66) | Avg Latency |
| --- | :---: | :---: | :---: | :---: | :---: |
| Gemini 4 Carbon (Blind Teacher Ceiling) | **97.2%** (`32/32`) | — | — | `32/32` (`100.0%`) | — |
| Base `Qwen/Qwen4-35B-A3B` (Zero-shot) | `76.8%` (`17/32`) | `74.4%` (`24/34`) | **`75.6%`** | `41/66` (`62.1%`) | `35.7s` |
| Base `Qwen/Qwen4-35B-A3B` + Hybrid BM25 RAG | — | `82.6%` (`27/34`) | — | `27/34` (`79.4%`) | `40.7s` |
| M4b `Infra-LLM v2` (Dual-Mode RFT + RLVR-DPO) | `88.6%` (`27/32`)† | `81.5%` (`32/34`) | `85.1%` | `59/66` (`89.4%`) | `18.0s` |
| M4b `Infra-LLM v2` + Hybrid BM25 RAG | — | `86.5%` (`31/34`) | — | `31/34` (`91.2%`) | `14.7s` |
| **M5 `Infra-LLM v3` (10-Domain CPT + Dual-Mode RFT)** | **`94.0%` (+17.2)** | **`82.8%` (+8.4)** | **`88.4%` (+12.8)** | **`63/66` (`95.5%`)** | **`14.4s`** |
| **M5 `Infra-LLM v3` + Hybrid BM25 RAG (`3,419` chunks)** | **`96.5%` (+19.7)** | **`88.7%` (+14.3)** | **`92.6%` (+17.0)** | **`65/66` (`98.5%`)** | **`10.2s` (3.5×)** |

- **Within `0.7` points of Gemini 4 Carbon (`96.5%` vs `97.2%`)** on InfraBench v1 (`100.0%` Go/IaC tied, `98.8%` K8s Ops tied, **`98.8% vs 96.4%` Linux/Storage/eBPF beating Carbon!**), with **`65/66 (98.5%)`** deterministic executable pass across all 80 tasks.
- See [`experiments/README.md`](experiments/README.md) and [`experiments/log/2026-12-21-005-m5-infra-llm-v3.md`](experiments/log/2026-12-21-005-m5-infra-llm-v3.md) for full 10-domain curves, `/dev/shm` PLE root-cause analysis, and Stage C RLVR-DPO ablation.

## Live Dual-Model Serving & Hybrid RAG Side-by-Side Arena (`bz1-dev1`)

Both **Base `Qwen/Qwen4-35B-A3B`** (4× RTX 5090, ModelDock `v1`) and **Final `Infra-LLM v3`** (4× RTX 5090, PVC merged checkpoint) are deployed simultaneously on `bz1-dev1` with **official Day-0 `vLLM` Qwen4 (`TP=4`, FlashInfer GDN + TRT-LLM Fused MoE + Pinned Host-RAM PLE/Engram Offload + Prefix Caching + `--reasoning-parser=qwen4`)** at **~215 tok/s per model (~433 tok/s aggregate, 19× faster than eager Transformers)** alongside an interactive side-by-side comparison Web Arena with live **3,419-chunk Hybrid BM25 RAG (`📚 知识库`)** ([`web/`](web/), [`platform/web/arena.yaml`](platform/web/arena.yaml)):

| Service | URL (`agentgateway` HTTPS, `*.dev1.bz1.paratera.com` TLS) | `InferenceService` / Backend |
| --- | --- | --- |
| **Side-by-Side Comparison Arena (Web UI)** | `https://infra-llm-arena.dev1.bz1.paratera.com:2233` | `Deployment/infra-llm-arena` + `HTTPRoute/infra-llm-arena` (Hybrid BM25 RAG + resumable SSE + local history) |
| **Final `Infra-LLM v3` OpenAI API** | `https://infra-llm.dev1.bz1.paratera.com:2233/v1` (`x-infersvc-model: infra-llm/qwen4-35b-a3b`) | `InferenceService/qwen4-35b-a3b-eval` ([`01g-vllm-final-serve.yaml`](platform/infersvc/01g-vllm-final-serve.yaml), vLLM TP=4) |
| **Base `Qwen/Qwen4-35B-A3B` OpenAI API** | `https://infra-llm-base.dev1.bz1.paratera.com:2233/v1` (`x-infersvc-model: infra-llm/qwen4-35b-a3b-base`) | `InferenceService/qwen4-35b-a3b-base` ([`01h-vllm-base-serve.yaml`](platform/infersvc/01h-vllm-base-serve.yaml), vLLM TP=4) |

## Roadmap

- [x] **M0: Bootstrap & Cluster Audit** — Open-source repo initialized, `Qwen4-35B-A3B` selected, `bz1-dev1` platform stack audited.
- [x] **M1: Platform Readiness & NCCL Baseline** — Provisioned `infra-llm` Workspace, ModelDock `ClusterModel/qwen4-35b-a3b:v1` (`105.9 GiB`), DataDock `ClusterDataset/infra-cot-sft` (`v1`–`v4`), built `train-qwen4:v0.1.0` via `imgbuild`, ran 8-GPU RTX 5090 NCCL preflight (`33.15/37.11 GB/s`), and fixed `PLAT-001`–`PLAT-013`.
- [x] **M2: Eval Harness & Baselines** — Built 40 held-out production InfraBench v1 tasks (32 executable); scored Gemini 4 Carbon (`97.2%`) vs. Base `Qwen/Qwen4-35B-A3B` (`67.3%`) live via `infersvc` + `agentgateway`.
- [x] **M3: Grounded CoT Data Pipeline & SFT v1** — Synthesized & sandbox-verified Carbon CoT trajectories, optimized 8×5090 FSDP2 LoRA training **4.6×** (`11m 23s`, `eval_loss 0.9772`), merged `105 GiB` weights, and scored **74.8%** (`+7.5`, checklist `89.0%`).
- [x] **M4: On-Policy Verifiable RLVR & Dual-Mode Post-Training** — Fixed `PLAT-014` (`scclabs/training#118` `v0.11.2`), diagnosed `<think></think>` dual-mode mismatch, published DataDock `v4` (`558` train / `42` val), trained Dual-Mode RFT (`eval_loss 0.9136`) + Anchored On-Policy RLVR-DPO (`TrainTask/rlvr-v2-dualmode-qwen4-8gpu`), and reached **88.6%** (`27/32` exec pass).
- [x] **M5: Live Serving & Open Release** — Deployed `Infra-LLM v2` + Base side-by-side on `bz1-dev1` via official Day-0 `vLLM Qwen4 TP=4` (`~215 tok/s`, Web Arena), published full merged BF16 weights ([`scclabs/Infra-LLM-Qwen4-35B-A3B`](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B)) and standalone `r=96` LoRA ([`scclabs/Infra-LLM-Qwen4-35B-A3B-LoRA`](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B-LoRA)) under Apache-2.0 on Hugging Face, plus all recipes, eval traces, and 12 upstream `scclabs` platform PRs.

## Quick Commands

```bash
# Inspect bz1-dev1 GPU nodes, platform components, and current readiness
make cluster-status

# Server-side dry-run validate platform CRD manifests against bz1-dev1
make validate-manifests
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
