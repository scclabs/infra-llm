# Architecture & Training Strategy

## 1. Why Post-Training + RLVR (and Never From-Scratch Pretraining)

Our hardware envelope on `bz1-dev1` is **3 nodes × 8× RTX 5090 (24 GPUs, 768 GiB GDDR7 VRAM, 3 TiB DDR5 host RAM, 2×25GbE RoCEv2)**.

Pretraining from scratch on 24 GPUs is fundamentally unsuitable:
1. Even for a narrow vertical like Infrastructure, general syntax fluency (Go, Rust, C/eBPF, Bash, Python, YAML, HCL), English/Chinese technical comprehension, and abstract causal reasoning require multi-trillion-token pretraining.
2. Pure synthetic pretraining from a frontier teacher leads to severe mode collapse and prohibitive token cost.
3. Conversely, **24× RTX 5090 is an ideal hardware envelope for post-training (SFT + RLVR/GRPO) of a 27B–35B frontier open-weights base model**.

To match **Gemini 4 Carbon** inside the Infrastructure vertical, we decouple:
- **Weights (Model Parameters)**: Specialized for deep troubleshooting reasoning chains, hypothesis elimination, systems architecture trade-offs, and idiomatic Infra development (`controller-runtime`, eBPF, IaC, RoCE/NCCL debugging).
- **External Grounding (RAG + Read-Only Tools)**: Version-sensitive APIs, kernel release notes, NIC firmware quirks, and site-specific topologies.

---

## 2. Base Model Decision: `Qwen/Qwen4-35B-A3B` (MoE)

As of December 2026, Alibaba's Qwen 4 generation has released closed-weights **Qwen4-Max** and open-weights **`Qwen/Qwen4-35B-A3B`** (Apache-2.0, plus `Qwen/Qwen4-35B-A3B-FP8`). A dense `Qwen4-27B` / `Qwen4-32B` checkpoint has not yet been released.

We select **`Qwen/Qwen4-35B-A3B`** as our primary base model (with `Qwen3.8-27B` or future `Qwen4-27B` as optional dense ablation baselines):

| Property | Specification | Why It Matters for Infra LLM |
| --- | --- | --- |
| **Backbone** | 35B sparse MoE (~3.8B active/token: 8 routed + 1 shared out of 256 experts) | High inference & RL rollout speed on RTX 5090 |
| **PLE / N-gram Table** | ~20.5B Per-Layer N-gram Embedding (Engram) | Directly solves traditional MoE's weakness on dense trivia (`sysctl`, `NCCL_*`, K8s API fields, Ceph flags) |
| **MTP Module** | ~2B Multi-Token Prediction | Native speculative drafting inside vLLM CUDA graphs |
| **Hybrid Attention** | 40 layers = 10 × (3× Gated DeltaNet linear + 1× Qwen Sparse Attention) | Native **1M context** with tiny KV cache (only 10 attention layers hold KV state) — handles full `dmesg`, `NCCL_DEBUG`, and multi-file Go operators |
| **Ecosystem Support** | Day-0 `ms-swift` (`qwen4_moe`), `verl` (Zero-Mismatch RL), `vLLM` / `SGLang` | Supports `NGRAM_EMBEDDING_CPU_OFFLOAD=1` to host RAM |

### MoE-Specific Guardrails
1. **CPU Offload of 20.5B N-gram Table**: Every `bz1-dev1` GPU node has **1 TiB RAM** (`1006 GiB` allocatable). Keeping the frozen 20.5B N-gram table in host RAM frees GPU VRAM strictly for the 35B backbone and long-context activations.
2. **Preventing Expert Collapse**: Narrow-domain SFT can skew MoE router gates. We start with high-rank **FSDP2 + LoRA (`all-linear`, `r=64` or `128`)** mixed with 10–15% general code/reasoning replay, evaluate router load balance, and selectively unfreeze full parameters only when justified by eval deltas.
3. **Avoid Cross-Node Expert Parallelism over 2×25GbE**: All-to-All token dispatch across 50 Gbps Ethernet would bottleneck MoE training. Across 2 nodes (16 GPUs), we use **FSDP2 Hybrid Sharding** (or intra-node EP=8 + inter-node DP) with large gradient accumulation (`grad_accum=8..16`) so cross-node sync happens only at optimizer boundaries.

---

## 3. Cluster Topology: 16-GPU Train + 8-GPU Rollout/Eval Split

```mermaid
flowchart LR
    subgraph TrainPool["Training Pool (2 Nodes · 16× RTX 5090 · 512GB VRAM · 2TB RAM)"]
        N105["gn-10-243-145-105\n8× 5090 · 128C · 1TB RAM\n2×25GbE RoCEv2"]
        N106["gn-10-243-145-106\n8× 5090 · 128C · 1TB RAM\n2×25GbE RoCEv2"]
        N105 <-->|"RoCEv2 Host-Staged RDMA (~5.8 GB/s)\nFSDP2 / DP Gradient Sync"| N106
    end

    subgraph ServingPool["Rollout / Eval / Beta Pool (1 Node · 8× RTX 5090 · 256GB VRAM · 1TB RAM)"]
        N103["gn-10-243-145-103\n8× 5090 (vGPU / Dedicated)\n128C · 1TB RAM"]
    end

    subgraph Storage["Shared Storage (ModelHub / DataDock / Checkpoints)"]
        GPFS["shared-gpfs / shared-vast-cs / arcio-hybrid"]
    end

    TrainPool <-->|"infersvc RolloutChannel\nWeight Sync + Sleep L1/L2"| ServingPool
    Storage --> TrainPool
    Storage --> ServingPool
```

### RTX 5090 + 2×25GbE RoCEv2 Hardware Notes
- Consumer GeForce RTX 5090 drivers do not enable `nvidia-peermem` (GPUDirect RDMA), but with Multus RDMA (`k8s.v1.cni.cncf.io/networks: spiderpool/hca`, `rdma/hca: 1`), NCCL uses **IB Verbs (Host-Staged RDMA)**, bypassing the TCP/IP kernel stack and saturating 2×25GbE (`~5.5–5.8 GB/s`).
- With 2 nodes running FSDP2 Hybrid Sharding + optimizer CPU offload / LoRA, cross-node gradient All-Reduce occurs once per accumulation window, keeping inter-node communication overhead under ~10–15%.
- During **GRPO RLVR**, rollout generation accounts for 70–80% of wall-clock time. Dedicating the 3rd 8-GPU node (`infersvc` with `poolMode: RLRollout` + `RolloutChannel`) to vLLM sampling while 16 GPUs update the Actor maximizes end-to-end cluster utilization.

---

## 4. Training Progression

1. **Stage 0 — Eval Benchmark & Baselines**: Lock a 300–500 task real-world Infra benchmark across all 4 domain pillars. Score Gemini 4 Carbon (target ceiling) and untouched `Qwen4-35B-A3B`.
2. **Stage 1 — Grounded CoT SFT (`ms-swift` on `TrainTask`)**:
   - 30k–50k sandbox-verified long-reasoning traces (16K–32K sequence packing) + 10–15% general code/reasoning replay.
   - Run 16-GPU FSDP2 LoRA first (fast ~1 day iteration) to validate data quality; graduate to frozen-N-gram full-backbone SFT if capacity-bound.
3. **Stage 2 — RLVR / GRPO (`verl` on `TrainTask` + `infersvc RolloutChannel`)**:
   - Deterministic, verifiable rewards: `go build` / `go test` pass on Operator tasks, `kubectl --dry-run=server` + policy compliance on K8s manifests, Chaos/log root-cause exact match on SRE tasks.
   - 3k–5k curated verifiable environments; Zero-Mismatch RL with vLLM batch invariance where supported.
4. **Stage 3 — Production Serving & Data Flywheel**:
   - Serve via `infersvc` (`InferenceService` + `ModelRoute`) + internal Infra docs RAG + read-only diagnostic MCP/tools.
   - Collect real engineer edits/bad-cases into `datadock` v2/v3 datasets.
