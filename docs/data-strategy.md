# Data Strategy: Grounded Synthesis & Deterministic Verification

Data quality determines 80% of vertical model capability. Rather than asking a frontier teacher (Gemini 4 Carbon) to hallucinate infrastructure Q&A from thin air, every sample in `infra-llm` is **anchored in real source artifacts** and **filtered through deterministic compilers/sandboxes**.

## 1. Domain Taxonomy & Target Mix (SFT v1 Target: 30,000 – 50,000 Curated Traces)

| Pillar | Weight | Core Topics | Primary Seed Artifacts |
| --- | :---: | --- | --- |
| **1. AI Infra, GPU & High-Speed Networking** | **30%** | RTX/H100/Blackwell Xid & ECC faults, PCIe/NUMA affinity, RoCEv2 PFC/ECN drops & pause storms, `NCCL_DEBUG=INFO` hang analysis, FSDP2/Megatron/vLLM/SGLang perf tuning, Slurm/K8s GPU gang scheduling | NCCL source & issues, NVIDIA DCGM/GPU-Operator docs, Mellanox/RoCE tuning guides, vLLM/SGLang/verl repos, real cluster `nccl-tests` logs |
| **2. Linux Kernel, Storage & eBPF Networking** | **25%** | OOM killer, D-state/soft-lockup/hung-task analysis, PageCache/blk-mq/NVMe-oF/Ceph/GPFS/CSI faults, Cilium/Calico/BGP/EVPN packet tracing, eBPF/bpftrace/XDP debugging | Linux `Documentation/`, Cilium/bpftrace/bcc repos, Rook-Ceph & CSI driver source/runbooks, real `dmesg`/`ethtool`/`iostat` captures |
| **3. Kubernetes Core Ops & AI Scheduling** | **25%** | etcd/apiserver latency, kubelet/CRI/CNI/CSI failures, Kueue/Volcano/DRA/HAMi/DevicePlugin topology-aware scheduling, admission webhooks & RBAC hardening | Kubernetes KEPs & source, Kueue/Volcano/Gateway API/llm-d docs, anonymized cluster postmortems |
| **4. Infra Software Engineering (Dev)** | **20%** | Go K8s Operators (`client-go`, `controller-runtime`, idempotent Reconcile, finalizers, webhooks, informers, `Status().Patch`), eBPF C/Rust probes, Terraform/Helm/Ansible modules | Production open-source operators (incl. `scclabs/*`, `kueue`, `prometheus-operator`, `cilium`), real PR diffs & unit test suites |

> **Anti-Catastrophic-Forgetting Replay**: Mix **10%–15%** general high-quality coding, math, and multi-step reasoning traces so `Qwen4-35B-A3B` retains general instruction-following and router diversity.

---

## 2. Three Sample Archetypes

1. **Deep Single-Turn Reasoning (`<think>` + Solution, ~50%)**:
   - Feed real code/CRD/config/error snippet as context; teacher generates a structured engineering problem, explicit step-by-step reasoning (eliminating red herrings, checking invariants, verifying rollback safety), and production-grade output.
2. **Multi-Turn Agentic Troubleshooting (~30%)**:
   - Models realistic incomplete-information SRE workflows:
     `Alert/Symptom` $\rightarrow$ `Form 2–3 hypotheses` $\rightarrow$ `Invoke read-only diagnostic commands (kubectl/ibstat/ethtool/nvidia-smi/dmesg/bpftrace)` $\rightarrow$ `Eliminate false hypotheses from tool output` $\rightarrow$ `Isolate root cause` $\rightarrow$ `Minimal-blast-radius remediation + rollback plan`.
3. **Code/Config Review & Diff Auditing (~20%)**:
   - Given a realistic PR diff (Go reconciler race condition, missing PDB, CiliumNetworkPolicy lockout, Helm chart RBAC over-privilege, RoCE MTU mismatch), identify concrete bugs and produce exact patched diffs.

---

## 3. Deterministic Rejection-Sampling Verifier Gate

No synthetic sample enters `datadock` without passing automated verification (see [`data/verifiers/README.md`](../data/verifiers/README.md)):

| Artifact Type | Verifier Tooling | Pass Criterion |
| --- | --- | --- |
| **Go / K8s Operator Code** | `go vet`, `go build`, unit test execution in sandboxed Go container with cached `controller-runtime` / `k8s.io/*` modules | Exit code `0`, zero compile/vet errors |
| **Kubernetes / CRD YAML** | `kubeconform` + `kubectl apply --dry-run=server --validate=strict` against sandbox/dev API server | Schema-valid, zero unknown fields |
| **Shell / Bash Scripts** | `shellcheck -S warning` + `bash -n` | Zero syntax or severe footgun errors |
| **Terraform / HCL** | `terraform fmt -check` + `terraform validate` | Valid HCL & provider schema |
| **eBPF / bpftrace** | `clang -target bpf` / `bpftrace --dry-run` | Compiles cleanly against target kernel headers |
| **Reasoning & Policy QA** | Schema validation ([`data/schemas/sample.schema.json`](../data/schemas/sample.schema.json)) + dedup (MinHash/LSH) + judge rubric check | Valid JSONL, non-duplicate, grounded citations |

---

## 4. Compliance & Provenance Note

Always review upstream API provider Terms of Service before using proprietary model outputs for external weight redistribution. Every record in our dataset schema tracks `provenance.source_type`, `provenance.seed_uri`, and `provenance.verifier_status` so public open-source releases can strictly filter to license-clean and fully auditable corpora.
