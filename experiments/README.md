# Experiments Registry & Leaderboard

All evaluation baselines, SFT runs, RLVR/GRPO runs, and ablations are tracked chronologically below. Every row MUST link to a detailed engineering log under [`experiments/log/`](log/).

## Benchmark Leaderboard (InfraBench v1 — 40 Held-Out Production Tasks, 32 Executable)

| Run ID | Model / Checkpoint | Stage | Base | Overall | Checklist | Exec Pass | AI Infra / RDMA | Linux / Storage / Net | K8s Ops & Sched | Infra Dev (Go/eBPF/IaC) | Avg Chars | Log |
| --- | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `target-carbon` | Gemini 4 Carbon | Target Ceiling (Blind) | — | **97.2%** | 96.0% | 32/32 (100.0%) | 93.6% | 96.4% | 98.8% | 100.0% | — | [`gemini-4-carbon-infrabench-v1.json`](../eval/results/gemini-4-carbon-infrabench-v1.json) |
| `base-qwen4-35b` | `Qwen/Qwen4-35B-A3B` | Zero-shot Base | `Qwen4-35B-A3B` | **67.3%** | 82.5% | 12/32 (37.5%) | 58.0% | 63.6% | 74.8% | 72.8% | 9,803 | [`2026-12-20-002-m2-base-eval.md`](log/2026-12-20-002-m2-base-eval.md) |
| `sft-v1-lora` | `infra-llm-35b-a3b-sft-v1` | M3 SFT (FSDP2 LoRA, 45 steps) | `Qwen4-35B-A3B` | **74.8%** | 89.0% | 15/32 (46.9%) | 76.8% | 74.4% | 74.0% | 74.0% | 9,296 | [`2026-12-20-003-m3-sft-v1.md`](log/2026-12-20-003-m3-sft-v1.md) |
| `rlvr-v1-dpo-abl` | `infra-llm-35b-a3b-rlvr-v1` | M4a Ablation (16-step DPO, 20 tasks) | `sft-v1-lora` | 70.8%† | 82.0%† | 7/15 (46.7%)† | 76.4% | 65.2% | _n/a_ | _n/a_ | 8,888 | [`2026-12-20-004-m4-rlvr-v2.md`](log/2026-12-20-004-m4-rlvr-v2.md) |
| **`infra-llm-v2`** | **`infra-llm-35b-a3b-v2`** | **M4b Dual-Mode RFT + Anchored RLVR-DPO** | `Qwen4-35B-A3B` | **88.6% (+21.3)** | **91.0% (+8.5)** | **27/32 (84.4%)** | **82.0% (+24.0)** | **88.4% (+24.8)** | **91.2% (+16.4)** | **92.8% (+20.0)** | **6,016** | [`2026-12-20-004-m4-rlvr-v2.md`](log/2026-12-20-004-m4-rlvr-v2.md) |

> † `rlvr-v1-dpo-abl` was an intermediate 20-task ablation (`AI Infra` + `Linux`) confirming that mild 16-step DPO alone could not override Base Qwen4's untrained `<think></think>` verbosity prior, directly motivating M4b Dual-Mode Verified RFT + Anchored RLVR-DPO.

## Engineering Journal Index

| Entry | Date | Milestone | Summary |
| --- | --- | :---: | --- |
| [`2026-12-19-000-bootstrap.md`](log/2026-12-19-000-bootstrap.md) | 2026-12-19 | M0 | Project initialization, Qwen4-35B-A3B selection, `bz1-dev1` platform & GPU node audit |
| [`2026-12-19-001-m1-platform-and-nccl.md`](log/2026-12-19-001-m1-platform-and-nccl.md) | 2026-12-19 | M1 | Platform bugfixes (`PLAT-001`–`PLAT-013`), 8-GPU 5090 NCCL preflight (33.15/37.11 GB/s), DataDock v2, `train-qwen4:v0.1.0`, ModelHub `Qwen4-35B-A3B` (105.9 GiB) |
| [`2026-12-20-002-m2-base-eval.md`](log/2026-12-20-002-m2-base-eval.md) | 2026-12-20 | M2 | Live `InferSvc` + `agentgateway` serving of Base `Qwen/Qwen4-35B-A3B` on 4×RTX 5090; InfraBench v1 baseline **67.3%** (12/32 exec) vs Carbon **97.2%** |
| [`2026-12-20-003-m3-sft-v1.md`](log/2026-12-20-003-m3-sft-v1.md) | 2026-12-20 | M3 | 8×5090 FSDP2 LoRA SFT (45 steps in 11m23s, 4.6× speedup via `group_by_length`), CPU LoRA merge (105 GiB), `InferSvc` `checkpointSubPath` hot-switch; InfraBench v1 **74.8%** (+7.5 overall, AI Infra +18.8, Linux +10.8, checklist **89.0%**) |
| [`2026-12-20-004-m4-rlvr-v2.md`](log/2026-12-20-004-m4-rlvr-v2.md) | 2026-12-20 | M4–M5 | `PLAT-014` (`scclabs/training#118` `v0.11.2`), On-Policy Verifiable Rollouts (`exec 40.0% → 78.9%`), `<think></think>` dual-mode mismatch root-cause fix, DataDock `v4` (558 train / 42 val), Dual-Mode RFT (`eval_loss 0.9136`) + Anchored RLVR-DPO; **Infra-LLM v2 reaches 88.6% (+21.3 vs Base, 27/32 = 84.4% exec pass, 71.2% of gap to Gemini 4 Carbon closed)** |
