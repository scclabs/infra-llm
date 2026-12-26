# infra-llm

> Open-source engineering lab for training an **Infrastructure & AI Infrastructure specialist LLM** on a **3-node × 8×RTX 5090 (24 GPUs, 2×25GbE RoCEv2)** cluster, fully orchestrated and dogfooded on the [`scclabs`](https://github.com/scclabs) cloud-native AI training & inference platform.

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face v5 122B](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Infra--LLM--Qwen3.5--122B--A10B-blue)](https://huggingface.co/scclabs/Infra-LLM-Qwen3.5-122B-A10B)
[![Hugging Face v4 35B](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Infra--LLM--Qwen4--35B--A3B-yellow)](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B)
[![Hugging Face LoRA](https://img.shields.io/badge/%F0%9F%A4%97%20LoRA-r96%20(631%20MB)-orange)](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B-LoRA)

## Open-Source Weights (Apache-2.0 — Standalone Zero-RAG Parametric Releases)

| Artifact | Hugging Face Repo | Size | Description |
| --- | --- | :---: | --- |
| **Flagship 122B-A10B (`v5.0`, Full 256-Expert Adapted)** | [`scclabs/Infra-LLM-Qwen3.5-122B-A10B`](https://huggingface.co/scclabs/Infra-LLM-Qwen3.5-122B-A10B) | `233.0 GiB` (61 shards) | Flagship pure-parametric 122B-A10B MoE (`97.00%` on unseen hardest `Stress-20`, `88.87%` across 120 tasks, `96/98 = 98.0%` exec pass, `100%` on `v2`/`HPC-20`/`Stress-20`); `vLLM TP=2 PP=3 FP8` on 6× RTX 5090 |
| **Compact 35B-A3B (`v4.0` Champion)** | [`scclabs/Infra-LLM-Qwen4-35B-A3B`](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B) | `105.8 GiB` (33 shards) | Fast compact zero-RAG champion (`91.58%` across 120 tasks, `97/98 = 99.0%` exec pass, `~9.4s` avg latency); Day-0 `vLLM TP=4` ready (`~215 tok/s` on 4× RTX 5090; `v2.0` archived on tag `v2.0`) |
| **Standalone Combined LoRA (`v2.0` Archive)** | [`scclabs/Infra-LLM-Qwen4-35B-A3B-LoRA`](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B-LoRA) | `631 MB` (`r=96, alpha=192`) | Compact v2 LoRA adapter on top of `Qwen/Qwen4-35B-A3B` |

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
| Serving & RL Rollout | `inference` | `InferenceDeployment` (`inference.scclabs.dev/v1alpha1`, v0.9.0, multi-role + Gateway `HTTPRoute` + GPU fault healing) | [`scclabs/inference`](https://github.com/scclabs/inference) |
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
│   ├── inference/             # Live scclabs/inference v0.9.0 InferenceDeployment & Gateway HTTPRoute manifests
│   └── infersvc/              # Historical v0.6.1 InferenceService manifests (M1-M6 archive)
├── recipes/                   # Concrete ms-swift (SFT) & verl (GRPO) training configurations
├── data/                      # Data schemas & deterministic verification gates
└── eval/                      # Benchmark rubric & scoring methodology
```

## Results (120 Held-Out Tasks — PURE BARE WEIGHTS, ZERO RAG!)

Trained on `bz1-dev1` via `scclabs` end-to-end (`modeldock` + `datadock` + `imgbuild` + `training` + `infersvc` + `workspace`) while fixing & shipping **14 upstream platform PRs** across 5 `scclabs/*` repos (including **`PLAT-016`** [`scclabs/training#127`](https://github.com/scclabs/training/pull/127) and **`PLAT-017`** [`scclabs/workspace#98`](https://github.com/scclabs/workspace/pull/98)):

| Model / Variant (**ZERO RAG**, Direct `T=0.0`) | InfraBench v1 (40) | InfraBench v2 Extra-40 (40) | InfraBench-HPC 20 (20) | **InfraBench v4 Stress-20 (20)** | **All-120 Bare Avg** | Exec Pass (98) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen/Qwen4-35B-A3B` (Zero-shot) | `76.80%` | `74.43%` | `79.75%` | `64.75%` | `74.49%` | `61/98` (`62.2%`) |
| **M6 `Infra-LLM v4` (`Qwen4-35B-A3B`, Compact Champion)** | **`95.30%`** | **`86.05%`** | **`94.40%`** | `92.40%` | **`91.58%`** | **`97/98` (`99.0%`)** |
| Base `Qwen/Qwen3.5-122B-A10B` (`vLLM FP8`, Zero-shot) | `89.70%` | `72.25%` | `92.00%` | `90.15%` | `84.34%` | `88/98` (`89.8%`) |
| M7 `Infra-LLM v5` Stage B (`122B`, 256-Expert CPT + Carbon RFT) | `91.70%` | `73.00%` | `92.20%` | `95.60%` | `86.20%` | `90/98` (`91.8%`) |
| **M7 `Infra-LLM v5` (`Qwen3.5-122B-A10B`, +Anti-Loop RLVR-DPO)** | **`90.80%` (+1.10)** | **`80.80%` (+8.55)** | **`93.00%` (+1.00)** | **`97.00%` (+6.85)** | **`88.87%` (+4.53)** | **`96/98` (`98.0%`)** |

- **M7 122B Flagship Breakthrough (`Stress-20 = 97.00%`, `16/16` Exec Pass)**: Adapting **all 256 routed experts** (`peft ParamWrapper`, `2.78B` trainable params) on **14× RTX 5090 (`2×7` RoCEv2, 90.2% line rate)** across `16.04M` packed tokens + 10 genuine `Gemini Carbon (High)` distillation shards (`DataDock v7`) + surgical anti-loop On-Policy RLVR-DPO lifts `InfraBench v4 Stress-20` to **`97.00%`** (`+6.85 pp` vs Base 122B, **`+4.60 pp` vs v4 35B**; `>= 96%` in every domain!) and lifts `v2 Extra-40` by **`+8.55 pp`** (`34/34` exec pass).
- **Dual-Flagship Portfolio**: Use **`Infra-LLM v5 (122B-A10B)`** for maximum unseen long-tail SRE/HPC reasoning depth (`97.00%` Stress-20, 6× RTX 5090 FP8) and **`Infra-LLM v4 (35B-A3B)`** for ultra-fast 4-GPU self-hosting (`91.58%` 120-task avg, `97/98` exec pass, `~9.4s` latency).
- See [`experiments/README.md`](experiments/README.md), [`experiments/log/2026-12-25-007-m7-infra-llm-v5-122b.md`](experiments/log/2026-12-25-007-m7-infra-llm-v5-122b.md), and [`experiments/log/2026-12-22-006-m6-infra-llm-v4.md`](experiments/log/2026-12-22-006-m6-infra-llm-v4.md) for complete training curves, ablations, and forensic analysis.

## Live Dual-Model 122B Serving & Side-by-Side Arena (`bz1-dev1`)

Both **Final `Infra-LLM v5` (`Qwen3.5-122B-A10B`, 6× RTX 5090 `TP=2 PP=3 FP8`)** and **Base `Qwen/Qwen3.5-122B-A10B` (`TP=2 PP=3 FP8`, 6× RTX 5090)** are deployed live on `bz1-dev1` alongside the interactive side-by-side comparison Web Arena with optional privacy-sanitized live Web Search (`🌐 联网搜索`, [`web/`](web/), [`platform/web/arena.yaml`](platform/web/arena.yaml)):

| Service | URL (`agentgateway` HTTPS) | `InferenceDeployment` (`v0.9.0`) / Backend |
| --- | --- | --- |
| **Side-by-Side Comparison Arena (Web UI)** | `https://infra-llm-arena.dev1.bz1.paratera.com:2233` | `Deployment/infra-llm-arena` + `HTTPRoute/infra-llm-arena` (`Base 122B` vs `Infra-LLM v5 122B`, Zero-RAG default + live web search) |
| **Final `Infra-LLM v5` (122B) OpenAI API** | `https://infra-llm.dev1.bz1.paratera.com:2233/v1` (wildcard TLS) · `https://v5.infra-llm.dev1.bz1.paratera.com:2233/v1` (`spec.expose`) | `InferenceDeployment/infra-llm-v5-122b` ([`01-vllm-infra-llm-v5-122b.yaml`](platform/inference/01-vllm-infra-llm-v5-122b.yaml), vLLM TP=2 PP=3 FP8) |
| **Base `Qwen/Qwen3.5-122B-A10B` OpenAI API** | `https://infra-llm-base.dev1.bz1.paratera.com:2233/v1` (wildcard TLS) · `https://base.infra-llm.dev1.bz1.paratera.com:2233/v1` (`spec.expose`) | `InferenceDeployment/qwen35-122b-base` ([`02-vllm-qwen35-122b-base.yaml`](platform/inference/02-vllm-qwen35-122b-base.yaml), vLLM TP=2 PP=3 FP8) |

## Roadmap

- [x] **M0: Bootstrap & Cluster Audit** — Open-source repo initialized, `Qwen4-35B-A3B` selected, `bz1-dev1` platform stack audited.
- [x] **M1: Platform Readiness & NCCL Baseline** — Provisioned `infra-llm` Workspace, ModelDock `ClusterModel/qwen4-35b-a3b:v1` (`105.9 GiB`), DataDock `ClusterDataset/infra-cot-sft` (`v1`–`v4`), built `train-qwen4:v0.1.0` via `imgbuild`, ran 8-GPU RTX 5090 NCCL preflight (`33.15/37.11 GB/s`), and fixed `PLAT-001`–`PLAT-013`.
- [x] **M2: Eval Harness & Baselines** — Built 40 held-out production InfraBench v1 tasks (32 executable); scored Gemini 4 Carbon (`97.2%`) vs. Base `Qwen/Qwen4-35B-A3B` (`67.3%`) live via `infersvc` + `agentgateway`.
- [x] **M3: Grounded CoT Data Pipeline & SFT v1** — Synthesized & sandbox-verified Carbon CoT trajectories, optimized 8×5090 FSDP2 LoRA training **4.6×** (`11m 23s`, `eval_loss 0.9772`), merged `105 GiB` weights, and scored **74.8%** (`+7.5`, checklist `89.0%`).
- [x] **M4: On-Policy Verifiable RLVR & Dual-Mode Post-Training** — Fixed `PLAT-014` (`scclabs/training#118` `v0.11.2`), diagnosed `<think></think>` dual-mode mismatch, published DataDock `v4` (`558` train / `42` val), trained Dual-Mode RFT (`eval_loss 0.9136`) + Anchored On-Policy RLVR-DPO (`TrainTask/rlvr-v2-dualmode-qwen4-8gpu`), and reached **88.6%** (`27/32` exec pass).
- [x] **M5: Infra-LLM v3 & Live Web Arena** — 10-Domain CPT (`r=128`) + Dual-Mode RFT (`r=64`), `/dev/shm` PLE 10× speedup, live Hybrid BM25 RAG + privacy-sanitized federated Web Search (`88.4%` bare / `92.6%` +RAG across 80 tasks).
- [x] **M6: Infra-LLM v4 (Pure Parametric Zero-RAG Champion + Deep HPC Mastery)** — DataDock `v6` (`5,187` CPT chunks ≈ `5.76M` tok incl. 1,298 HPC + Cilium/Spiderpool/R2W + `3,276` dual-mode RFT trajectories), custom `_ChunkedCrossEntropySum` (`-4.50 GiB` VRAM), Deep CPT (`r=256`, 3 ep) + Active-Reading RFT (`r=96`, 3 ep, `eval_loss 0.8191`) + 55/45 Model Soup + High-Margin On-Policy RLVR-DPO; **reaches `91.58%` across 120 tasks (`91.42%` 100-task, `97/98` exec pass) with ZERO RAG**, published as `v4.0` on Hugging Face.
- [x] **M7: Infra-LLM v5 (`Qwen3.5-122B-A10B`, 14-GPU RoCEv2 Full 256-Expert Adaptation & Carbon Distillation)** — Fixed `PLAT-016` ([`scclabs/training#127`](https://github.com/scclabs/training/pull/127)) & `PLAT-017` ([`scclabs/workspace#98`](https://github.com/scclabs/workspace/pull/98)); ran `2×7 = 14× RTX 5090` RoCEv2 preflight (`5.64 GB/s` algbw = `90.2%` line rate); published DataDock `v7` (`16.04M` exact Qwen3.5 CPT tokens + 10 genuine `Gemini Carbon (High)` distillation shards = `4,226` verified trajectories, 6-gram decontaminated against all 120 tasks); trained Stage A 4K-packed 256-expert CPT (`2.78B` params, `loss 1.43→1.09`) + Stage B 50%-Carbon dual-mode RFT (`eval_loss 1.058→1.017`) + Stage C Anti-Loop RLVR-DPO (`rewards/accuracies 100%`, `margins +1.648`); **reaches `97.00%` on unseen hardest `Stress-20` (`+6.85 pp` vs Base 122B, `+4.60 pp` vs v4 35B), `80.80%` on `v2` (`+8.55 pp`), `93.00%` on `HPC-20`, `88.87%` across all 120 tasks (`96/98 = 98.0%` exec pass), ZERO RAG**, live on `bz1-dev1`.

## Quick Commands

```bash
# Inspect bz1-dev1 GPU nodes, platform components, and current readiness
make cluster-status

# Server-side dry-run validate platform CRD manifests against bz1-dev1
make validate-manifests
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
