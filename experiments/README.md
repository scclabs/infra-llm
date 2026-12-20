# Experiments Registry & Leaderboard

All evaluation baselines, SFT runs, RLVR/GRPO runs, and ablations are tracked chronologically below. Every row MUST link to a detailed engineering log under [`experiments/log/`](log/).

## Benchmark Leaderboard (InfraBench v1 — 40 Held-Out Production Tasks, 32 Executable)

| Run ID | Model / Checkpoint | Stage | Base | Overall | Exec Pass | AI Infra / RDMA | Linux / Storage / Net | K8s Ops & Sched | Infra Dev (Go/eBPF/IaC) | Avg Latency | Log |
| --- | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `target-carbon` | Gemini 4 Carbon | Target Ceiling (Blind) | — | **97.2%** | 32/32 (100.0%) | 93.6% | 96.4% | 98.8% | 100.0% | — | [`gemini-4-carbon-infrabench-v1.json`](../eval/results/gemini-4-carbon-infrabench-v1.json) |
| `base-qwen4-35b` | `Qwen/Qwen4-35B-A3B` | Zero-shot Base | `Qwen4-35B-A3B` | **67.3%** | 12/32 (37.5%) | 58.0% | 63.6% | 74.8% | 72.8% | 239.4s | [`2026-12-20-002-m2-base-eval.md`](log/2026-12-20-002-m2-base-eval.md) |
| `sft-v1-lora` | `infra-llm-35b-a3b-sft-v1` | SFT (FSDP2 LoRA) | `Qwen4-35B-A3B` | _Running_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _M3_ |
| `rlvr-v1-grpo` | `infra-llm-35b-a3b-rlvr-v1` | RLVR (GRPO) | `sft-v1-lora` | _Pending_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _M4_ |

## Engineering Journal Index

| Entry | Date | Milestone | Summary |
| --- | --- | :---: | --- |
| [`2026-12-19-000-bootstrap.md`](log/2026-12-19-000-bootstrap.md) | 2026-12-19 | M0 | Project initialization, Qwen4-35B-A3B selection, `bz1-dev1` platform & GPU node audit |
| [`2026-12-19-001-m1-platform-and-nccl.md`](log/2026-12-19-001-m1-platform-and-nccl.md) | 2026-12-19 | M1 | Platform bugfixes (`PLAT-001`–`PLAT-013`), 8-GPU 5090 NCCL preflight (33.15/37.11 GB/s), DataDock v2, `train-qwen4:v0.1.0`, ModelHub `Qwen4-35B-A3B` (105.9 GiB) |
| [`2026-12-20-002-m2-base-eval.md`](log/2026-12-20-002-m2-base-eval.md) | 2026-12-20 | M2 | Live `InferSvc` + `agentgateway` serving of Base `Qwen/Qwen4-35B-A3B` on 4×RTX 5090; InfraBench v1 baseline **67.3%** (12/32 exec) vs Carbon **97.2%** |
