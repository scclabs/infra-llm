# InfraBench — Evaluation Suite

To measure whether `infra-llm` truly closes the gap to **Gemini 4 Carbon** across real infrastructure engineering workloads, we lock a private + public benchmark suite **before** running SFT v1 (Milestone M2).

## Design Principles

1. **Zero Training-Set Contamination**: All benchmark tasks come from held-out real incidents, held-out open-source PRs (post-cutoff or unseen), and custom sandbox scenarios.
2. **Executable Ground Truth First**: At least 60% of benchmark score comes from automated execution (Go compiler/unit tests, K8s server-side dry-run + policy checks, shell/eBPF checks, exact root-cause assertions).
3. **Structured Rubric for Open-Ended Architecture & RCA**: Remaining 40% uses fine-grained binary checklist rubrics (e.g., identified PFC deadlock vs. MTU mismatch, specified non-disruptive drain order, included rollback step).

See [`benchmarks/seed-rubric.yaml`](benchmarks/seed-rubric.yaml) for the target task distribution and scoring weights.
