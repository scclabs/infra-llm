# Experiments Registry & Leaderboard

All evaluation baselines, SFT runs, RLVR/GRPO runs, and ablations are tracked chronologically below. Every row MUST link to a detailed engineering log under [`experiments/log/`](log/).

## Benchmark Leaderboard (InfraBench v1 — 40 Held-Out Production Tasks, 32 Executable)

| Run ID | Model / Checkpoint | Stage | Base | Overall | Checklist | Exec Pass | AI Infra / RDMA | Linux / Storage / Net | K8s Ops & Sched | Infra Dev (Go/eBPF/IaC) | Avg Chars | Log |
| --- | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `target-carbon` | Gemini 4 Carbon | Target Ceiling (Blind) | — | **97.2%** | 96.0% | 32/32 (100.0%) | 93.6% | 96.4% | 98.8% | 100.0% | — | [`gemini-4-carbon-infrabench-v1.json`](../eval/results/gemini-4-carbon-infrabench-v1.json) |
| `base-qwen4-35b` | `Qwen/Qwen4-35B-A3B` | Zero-shot Base | `Qwen4-35B-A3B` | **67.3%** | 82.5% | 12/32 (37.5%) | 58.0% | 63.6% | 74.8% | 72.8% | 9,803 | [`2026-12-20-002-m2-base-eval.md`](log/2026-12-20-002-m2-base-eval.md) |
| `sft-v1-lora` | `infra-llm-35b-a3b-sft-v1` | M3 SFT (FSDP2 LoRA, 45 steps) | `Qwen4-35B-A3B` | **74.8%** | 89.0% | 15/32 (46.9%) | 76.8% | 74.4% | 74.0% | 74.0% | 9,296 | [`2026-12-20-003-m3-sft-v1.md`](log/2026-12-20-003-m3-sft-v1.md) |
| `rlvr-v1-dpo-abl` | `infra-llm-35b-a3b-rlvr-v1` | M4a Ablation (16-step DPO, 20 tasks) | `sft-v1-lora` | 70.8%† | 82.0%† | 7/15 (46.7%)† | 76.4% | 65.2% | _n/a_ | _n/a_ | 8,888 | [`2026-12-20-004-m4-rlvr-v2.md`](log/2026-12-20-004-m4-rlvr-v2.md) |
| `infra-llm-v2` | `infra-llm-35b-a3b-v2` | M4b Dual-Mode RFT + Anchored RLVR-DPO (`3072`) | `Qwen4-35B-A3B` | **88.6%** | 91.0% | 27/32 (84.4%) | 82.0% | 88.4% | 91.2% | 92.8% | 6,016 | [`2026-12-20-004-m4-rlvr-v2.md`](log/2026-12-20-004-m4-rlvr-v2.md) |
| `base-qwen4-6144` | `Qwen/Qwen4-35B-A3B` | Zero-shot Base (`vLLM TP=4, 6144`) | `Qwen4-35B-A3B` | **76.8%** | — | 17/32 (53.1%) | 74.0% | 78.8% | 80.4% | 74.0% | — | [`2026-12-21-005-m5-infra-llm-v3.md`](log/2026-12-21-005-m5-infra-llm-v3.md) |
| **`infra-llm-v3`** | **`infra-llm-35b-a3b-v3`** | **M5 Domain CPT (`r=128`) + Dual-Mode RFT (`r=64`)** | `Qwen4-35B-A3B` | **94.0% (+17.2)** | — | **31/32 (96.9%)** | **87.2%** | **96.4%** | **92.4%** | **100.0%** | — | [`2026-12-21-005-m5-infra-llm-v3.md`](log/2026-12-21-005-m5-infra-llm-v3.md) |
| **`infra-llm-v3-rag`** | **`infra-llm-v3 + Hybrid BM25 RAG`** | **M5 v3 + 3,419-Chunk Hybrid BM25 RAG** | `Qwen4-35B-A3B` | **96.5% (+19.7)** | — | **32/32 (100.0%)** | **88.4%** | **98.8%** | **98.8%** | **100.0%** | — | [`2026-12-21-005-m5-infra-llm-v3.md`](log/2026-12-21-005-m5-infra-llm-v3.md) |
| `infra-llm-v3-dpo-abl` | `infra-llm-35b-a3b-v3-c` | M5 Stage C Ablation (+103-pair RLVR-DPO) | `infra-llm-v3` | 93.5% / 95.0% (+RAG) | — | 31/32 (96.9%) | 87.2% | 95.2% | 91.6% | 100.0% | — | [`2026-12-21-005-m5-infra-llm-v3.md`](log/2026-12-21-005-m5-infra-llm-v3.md) |

## Benchmark Leaderboard (InfraBench v2 Extra-40 — 40 New 10-Domain Hard Tasks, 34 Executable)

| Run ID | Model / Variant | Overall | Exec Pass (34) | Avg Lat | `linux-os` | `k8s-core` | `network` | `storage` | `ai-infra` | `gpu-sre` | `training` | `inference` | `agent-infra` | `hpc` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2-base` | Base `Qwen4-35B-A3B` (`6144`) | **74.4%** | 24/34 (70.6%) | 34.3s | 94.0 | 72.0 | 63.5 | 56.8 | 84.0 | 67.0 | 79.0 | 75.0 | 87.0 | 66.0 |
| `v2-base-rag` | Base `Qwen4-35B-A3B` + RAG | **82.6%** | 27/34 (79.4%) | 40.7s | 94.0 | 78.5 | 83.3 | 84.0 | 97.0 | 84.0 | 74.0 | 74.0 | 79.0 | 78.0 |
| `v2-infra-v2` | `Infra-LLM v2` (bare) | **81.5%** | 32/34 (94.1%) | 18.0s | 91.0 | 91.0 | 88.0 | 74.0 | 66.0 | 94.0 | 63.0 | 81.0 | 94.0 | 73.0 |
| `v2-infra-v2-rag` | `Infra-LLM v2` + RAG | **86.5%** | 31/34 (91.2%) | 14.7s | 94.0 | 91.0 | 94.0 | 90.0 | 89.0 | 78.0 | 58.0 | 90.0 | 87.0 | 94.0 |
| **`v2-infra-v3`** | **`Infra-LLM v3` (bare)** | **82.8%** | **32/34 (94.1%)** | **15.5s** | **97.0** | 88.0 | 75.0 | 77.0 | 76.3 | **94.0** | **78.0** | 85.0 | 70.0 | **88.0** |
| **`v2-infra-v3-rag`** | **`Infra-LLM v3` + RAG** | **88.7%** | **33/34 (97.1%)** | **11.1s** | **97.0** | 87.0 | 88.0 | **94.0** | 86.0 | **94.0** | 66.0 | **100.0** | 87.0 | **88.0** |
| `v2-infra-v3-dpo` | `Infra-LLM v3` Stage C (+DPO) | 81.4% / 87.7% (+RAG) | **33/34 (97.1%)** | 13.0s / 11.2s | 84.0 | 91.0 | 94.0 | 68.0 | 78.0 | 79.0 | 66.0 | 88.0 | 84.0 | 82.0 |

> † `rlvr-v1-dpo-abl` was an intermediate 20-task ablation (`AI Infra` + `Linux`) confirming that mild 16-step DPO alone could not override Base Qwen4's untrained `<think></think>` verbosity prior, directly motivating M4b Dual-Mode Verified RFT + Anchored RLVR-DPO.

## Engineering Journal Index

| Entry | Date | Milestone | Summary |
| --- | --- | :---: | --- |
| [`2026-12-19-000-bootstrap.md`](log/2026-12-19-000-bootstrap.md) | 2026-12-19 | M0 | Project initialization, Qwen4-35B-A3B selection, `bz1-dev1` platform & GPU node audit |
| [`2026-12-19-001-m1-platform-and-nccl.md`](log/2026-12-19-001-m1-platform-and-nccl.md) | 2026-12-19 | M1 | Platform bugfixes (`PLAT-001`–`PLAT-013`), 8-GPU 5090 NCCL preflight (33.15/37.11 GB/s), DataDock v2, `train-qwen4:v0.1.0`, ModelHub `Qwen4-35B-A3B` (105.9 GiB) |
| [`2026-12-20-002-m2-base-eval.md`](log/2026-12-20-002-m2-base-eval.md) | 2026-12-20 | M2 | Live `InferSvc` + `agentgateway` serving of Base `Qwen/Qwen4-35B-A3B` on 4×RTX 5090; InfraBench v1 baseline **67.3%** (12/32 exec) vs Carbon **97.2%** |
| [`2026-12-20-003-m3-sft-v1.md`](log/2026-12-20-003-m3-sft-v1.md) | 2026-12-20 | M3 | 8×5090 FSDP2 LoRA SFT (45 steps in 11m23s, 4.6× speedup via `group_by_length`), CPU LoRA merge (105 GiB), `InferSvc` `checkpointSubPath` hot-switch; InfraBench v1 **74.8%** (+7.5 overall, AI Infra +18.8, Linux +10.8, checklist **89.0%**) |
| [`2026-12-20-004-m4-rlvr-v2.md`](log/2026-12-20-004-m4-rlvr-v2.md) | 2026-12-20 | M4–M5 | `PLAT-014` (`scclabs/training#118` `v0.11.2`), On-Policy Verifiable Rollouts (`exec 40.0% → 78.9%`), `<think></think>` dual-mode mismatch root-cause fix, DataDock `v4` (558 train / 42 val), Dual-Mode RFT (`eval_loss 0.9136`) + Anchored RLVR-DPO; **Infra-LLM v2 reaches 88.6% (+21.3 vs Base, 27/32 = 84.4% exec pass, 71.2% of gap to Gemini 4 Carbon closed)** |
| [`2026-12-21-005-m5-infra-llm-v3.md`](log/2026-12-21-005-m5-infra-llm-v3.md) | 2026-12-21 | M5 (v3) | 10-Domain CPT (`2,161` chunks from `k8s-in-action`/`storage-journey`/`k8s-journey`/Operators/311 upstream bugfixes, `r=128`) + Scaled Dual-Mode RFT (`1,500` verified trajectories, `r=64`, `eval_loss 0.9099`) + `/dev/shm` PLE RAM-cache 10× speedup + Live 3,419-chunk Hybrid BM25 RAG + Stage C 103-pair RLVR-DPO ablation; **Infra-LLM v3 reaches `94.0%` bare / `96.5%` (+RAG) on InfraBench v1 (0.7 pts from Carbon `97.2%`) and `82.8%` bare / `88.7%` (+RAG) on InfraBench v2 Extra-40 (`88.4%` bare / `92.6%` +RAG across all 80 tasks, `65/66 = 98.5%` exec pass)** |
