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
| `infra-llm-v4-sb` | `infra-llm-v4-stage-b` | M6 Deep CPT (`r=256`, 3 ep) + RFT (`r=96`, 3 ep) | `Qwen4-35B-A3B` | 92.3% | — | 31/32 (96.9%) | 86.0% | 96.4% | 88.0% | 98.8% | 3,226 | [`2026-12-22-006-m6-infra-llm-v4.md`](log/2026-12-22-006-m6-infra-llm-v4.md) |
| `infra-llm-v4-soup` | `infra-llm-v4-soup55` | M6 55/45 Linear Model Soup (`v4B + v3B`, Zero-RAG) | `Qwen4-35B-A3B` | 93.7% | — | 30/32 (93.8%) | 91.2% | 91.2% | 92.4% | 100.0% | 4,951 | [`2026-12-22-006-m6-infra-llm-v4.md`](log/2026-12-22-006-m6-infra-llm-v4.md) |
| **`infra-llm-v4`** | **`Infra-LLM v4 Champion`** | **M6 Soup + High-Margin RLVR-DPO (ZERO RAG)** | `Qwen4-35B-A3B` | **95.3% (+18.5)** | — | **32/32 (100.0%)** | **89.2%** | **95.2%** | **96.8%** | **100.0%** | **3,918** | [`2026-12-22-006-m6-infra-llm-v4.md`](log/2026-12-22-006-m6-infra-llm-v4.md) |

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
| `v2-infra-v4-sb` | `Infra-LLM v4` Stage B (bare) | 82.1% | **34/34 (100.0%)** | **7.7s** | 85.0 | 88.0 | 82.0 | 79.0 | 81.0 | 94.0 | 66.0 | 88.0 | 79.0 | 79.0 |
| `v2-infra-v4-soup` | `Infra-LLM v4` Soup-55/45 (bare) | 84.8% | 33/34 (97.1%) | 11.9s | 94.0 | **91.0** | 91.0 | 71.0 | 81.0 | 94.0 | **79.0** | 91.0 | 84.0 | 72.0 |
| **`v2-infra-v4`** | **`Infra-LLM v4` Champion (ZERO RAG)** | **86.05%** | **34/34 (100.0%)** | **10.4s** | **94.0** | 88.0 | **94.0** | **82.0** | **81.0** | **94.0** | 76.0 | **94.0** | 75.5 | **82.0** |

## Benchmark Leaderboard (InfraBench-HPC 20 — 20 Supercomputing HPC Tasks, 16 Executable, ZERO RAG)

| Run ID | Model / Variant (ZERO RAG) | Overall | Exec Pass (16) | Avg Lat | `hpc-slurm` | `hpc-fabric-mpi` | `hpc-storage` | `hpc-perf-conv` | **100-Task Bare Avg** |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hpc-base` | Base `Qwen4-35B-A3B` (`6144`) | **79.75%** | 10/16 (62.5%) | 35.7s | 81.6 | 74.4 | 75.0 | 88.0 | **76.44%** (`51/82`) |
| `hpc-v3` | `Infra-LLM v3` (bare) | **93.80%** | 16/16 (100.0%) | 14.4s | 95.2 | 87.2 | 95.2 | 97.6 | **89.49%** (`79/82`) |
| `hpc-v4-sb` | `Infra-LLM v4` Stage B (bare) | 92.00% | 16/16 (100.0%) | 8.3s | 95.2 | 88.8 | 88.8 | 95.2 | 88.16% (`81/82`) |
| `hpc-v4-soup` | `Infra-LLM v4` Soup-55/45 (bare) | 94.20% | 16/16 (100.0%) | 9.8s | 92.8 | **97.6** | 88.8 | **97.6** | 90.24% (`79/82`) |
| **`hpc-v4`** | **`Infra-LLM v4` Champion (ZERO RAG)** | **94.40%** | **16/16 (100.0%)** | **9.3s** | **97.6** | **91.2** | **91.2** | **97.6** | **91.42% (`82/82` = 100%!)** |

## Benchmark Leaderboard (All 120 Held-Out Tasks — Including New `InfraBench v4 Stress-20`, Pure Bare Weights ZERO RAG)

| Run ID | Model / Variant (Pure Bare Weights, ZERO RAG) | `v1` (40) | `v2 Extra-40` (40) | `HPC-20` (20) | **`Stress-20` (20, Hardest Unseen)** | **All-120 Avg** | Exec Pass (98) | Log |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `base-qwen4-35b` | Base `Qwen/Qwen4-35B-A3B` | `76.80%` | `74.43%` | `79.75%` | `64.75%` | `74.49%` | `61/98` (`62.2%`) | [`M6`](log/2026-12-22-006-m6-infra-llm-v4.md) |
| **`infra-llm-v4`** | **`Infra-LLM v4` (`Qwen4-35B-A3B`, M6 Champion)** | **`95.30%`** | **`86.05%`** | **`94.40%`** | `92.40%` | **`91.58%`** | **`97/98` (`99.0%`)** | [`M6`](log/2026-12-22-006-m6-infra-llm-v4.md) |
| `base-qwen35-122b` | Base `Qwen/Qwen3.5-122B-A10B` (`vLLM FP8`) | `89.70%` | `72.25%` | `92.00%` | `90.15%` | `84.34%` | `88/98` (`89.8%`) | [`M7`](log/2026-12-25-007-m7-infra-llm-v5-122b.md) |
| `infra-llm-v5-sb` | `Infra-LLM v5` Stage B (`122B`, 256-Expert CPT + Carbon RFT) | `91.70%` | `73.00%` | `92.20%` | `95.60%` | `86.20%` | `90/98` (`91.8%`) | [`M7`](log/2026-12-25-007-m7-infra-llm-v5-122b.md) |
| **`infra-llm-v5`** | **`Infra-LLM v5` (`Qwen3.5-122B-A10B`, +Anti-Loop RLVR-DPO)** | **`90.80%`** | **`80.80%` (+8.55)** | **`93.00%`** | **`97.00%` (+6.85)** | **`88.87%` (+4.53)** | **`96/98` (`98.0%`)** | [`M7`](log/2026-12-25-007-m7-infra-llm-v5-122b.md) |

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
| [`2026-12-22-006-m6-infra-llm-v4.md`](log/2026-12-22-006-m6-infra-llm-v4.md) | 2026-12-22 | M6 (v4) | Pure Parametric Zero-RAG Champion + Deep HPC Mastery: DataDock `v6` (`5,187` CPT chunks ≈ `5.76M` tok incl. `1,298` HPC + Cilium/Spiderpool/R2W + `3,276` verified dual-mode RFT trajectories), custom `_ChunkedCrossEntropySum` (`-4.50 GiB` VRAM), Deep CPT (`r=256`, 3 ep) + Active-Reading RFT (`r=96`, 3 ep, `eval_loss 0.8191`) + 55/45 Model Soup (`90.24%`) + 64-pair High-Margin On-Policy RLVR-DPO; **Infra-LLM v4 reaches `91.42%` across all 100 tasks (`91.58%` across 120 tasks, `97/98` exec pass) with ZERO RAG (3.8× faster than Base)** |
| [`2026-12-25-007-m7-infra-llm-v5-122b.md`](log/2026-12-25-007-m7-infra-llm-v5-122b.md) | 2026-12-25 | M7 (v5) | 122B Flagship (`Qwen/Qwen3.5-122B-A10B`) on `2×7 = 14× RTX 5090` RoCEv2 (`90.2%` line rate): TRUE 256-Routed-Expert LoRA (`peft ParamWrapper`, `2.78B` trainable params), `16.04M` exact-token 4K packed CPT (`180` steps, `loss 1.43->1.09`) + 10 genuine `Gemini Carbon (High)` distillation shards (`1,468` verified, DataDock `v7`) 50%-Carbon Dual-Mode RFT (monotonic `eval_loss 1.0581->1.0166`) + Anti-Loop On-Policy RLVR-DPO (`60` pairs, `rewards/accuracies 100%`, `margins +1.648`), fixing `PLAT-016` (`scclabs/training#127`) & `PLAT-017` (`scclabs/workspace#98`); **Infra-LLM v5 reaches `97.00%` on brand-new hardest unseen `Stress-20` (`+6.85 pp` vs Base 122B, `+4.60 pp` vs v4 35B), `80.80%` on `v2` (`+8.55 pp`), `93.00%` on `HPC-20`, `88.87%` across all 120 tasks (`96/98 = 98.0%` exec pass, `100%` on `v2`/`HPC-20`/`Stress-20`), ZERO RAG** |
