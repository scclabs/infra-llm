# Experiments Registry & Leaderboard

All evaluation baselines, SFT runs, RLVR/GRPO runs, and ablations are tracked chronologically below. Every row MUST link to a detailed engineering log under [`experiments/log/`](log/).

## Benchmark Leaderboard (InfraBench v1 — Planned 300–500 Tasks)

| Run ID | Model / Checkpoint | Stage | Base | Overall | AI Infra / RDMA | Linux / Storage / Net | K8s Ops & Sched | Infra Dev (Go/eBPF/IaC) | Avg Latency / Decode | Log |
| --- | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `target-carbon` | Gemini 4 Carbon | Target Ceiling (Blind) | — | **97.2%** | 93.6% | 96.4% | 98.8% | 100.0% | — | [`gemini-4-carbon-infrabench-v1.json`](../eval/results/gemini-4-carbon-infrabench-v1.json) |
| `base-qwen4-35b` | `Qwen/Qwen4-35B-A3B` | Zero-shot Base | `Qwen4-35B-A3B` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _M2_ |
| `base-qwen38-27b` | `Qwen/Qwen3.8-27B` | Dense Ref (Opt) | `Qwen3.8-27B` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _M2_ |
| `sft-v1-lora` | `infra-llm-35b-a3b-sft-v1` | SFT (FSDP2 LoRA) | `Qwen4-35B-A3B` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _M3_ |
| `rlvr-v1-grpo` | `infra-llm-35b-a3b-rlvr-v1` | RLVR (GRPO) | `sft-v1-lora` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _M4_ |

## Engineering Journal Index

| Entry | Date | Milestone | Summary |
| --- | --- | :---: | --- |
| [`2026-12-19-000-bootstrap.md`](log/2026-12-19-000-bootstrap.md) | 2026-12-19 | M0 | Project initialization, Qwen4-35B-A3B selection, `bz1-dev1` platform & GPU node audit |
