---
license: apache-2.0
base_model: Qwen/Qwen3.5-122B-A10B
language:
  - en
  - zh
pipeline_tag: text-generation
library_name: transformers
tags:
  - qwen3_5_moe
  - moe
  - infrastructure
  - kubernetes
  - linux
  - hpc
  - slurm
  - rdma
  - ebpf
  - cilium
  - ceph
  - lustre
  - gpfs
  - vllm
  - ai-infra
  - rlvr
  - dpo
---

# Infra-LLM v5 (`Qwen3.5-122B-A10B`) — Standalone Pure-Parametric AI Infrastructure & HPC Specialist

**Infra-LLM v5** is an open-source (Apache-2.0) **122B-A10B MoE** specialist language model trained on top of [`Qwen/Qwen3.5-122B-A10B`](https://huggingface.co/Qwen/Qwen3.5-122B-A10B) for production **Linux Kernel, Kubernetes, High-Speed Networking (eBPF/Cilium/Multus/RoCEv2/InfiniBand), Distributed Storage (Ceph/Lustre/GPFS/3FS/CSI), GPU SRE, Distributed AI Training & Serving (FSDP2/NCCL/vLLM/SGLang/llm-d), Agent Sandboxes/Go Operators, and Supercomputing HPC (Slurm/MPI/UCX/Pyxis/Spack)**.

Unlike retrieval-dependent assistants, **Infra-LLM v5 internalizes domain knowledge directly into all 256 routed MoE experts and all linear layers** across all 48 layers via three-stage full-expert post-training (**Zero RAG required**).

## Key Highlights

- **True 256-Routed-Expert MoE Adaptation**: Adapts **both** all linear projections (`all-linear`) **and** all 256 fused 3D routed experts (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`) across all 48 layers (`2.78B` trainable parameters = `2.22%`, `r=24, alpha=48, bf16`), merged cleanly into standard BF16 safetensors (`61` shards, `1,164` tensors, all `96` 3D routed-expert tensors preserved).
- **Zero-RAG Long-Tail Mastery (`97.00%` on Unseen `InfraBench v4 Stress-20`)**:
  - Reaches **`97.00%`** (`16/16 = 100.0%` executable syntax pass) on the hardest unseen long-tail SRE/HPC benchmark (`Stress-20`), outperforming Base `Qwen/Qwen3.5-122B-A10B` by **`+6.85 pp`** and `Infra-LLM v4 (35B)` by **`+4.60 pp`**.
  - Reaches **`88.87%`** overall across all **120 held-out InfraBench tasks** (`+4.53 pp` over Base `Qwen3.5-122B`, **`+8.55 pp`** on 10-domain `InfraBench v2 Extra-40`) with **`96/98 = 98.0%`** executable code pass rate (`100.0%` on `v2`, `HPC-20`, and `Stress-20`, verified via `bash -n`, `yaml.safe_load_all`, `gofmt -e`, `ast.parse`, and `json.loads`).
- **Dual-Mode Native Support (`Thinking` & `Direct`)**: Trained 50/50 on explicit `<think>...</think>` reasoning trajectories and crisp direct answers.

## Benchmark Results (120 Held-Out Tasks — Pure Bare Weights, ZERO RAG)

Evaluated strictly bare-weight (`temperature=0.0`, `max_tokens=4096`, `enable_thinking=False`, zero RAG, zero sampling penalties):

| Model (Pure Bare Weights, ZERO RAG) | InfraBench v1 (40) | InfraBench v2 Extra-40 (40) | InfraBench-HPC 20 (20) | **InfraBench v4 Stress-20 (20)** | **All-120 Avg** | Exec Pass (98) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen/Qwen4-35B-A3B` | `76.80%` | `74.43%` | `79.75%` | `64.75%` | `74.49%` | `61/98` (`62.2%`) |
| `Infra-LLM v4` (`Qwen4-35B-A3B`) | `95.30%` | `86.05%` | `94.40%` | `92.40%` | `91.58%` | `97/98` (`99.0%`) |
| Base `Qwen/Qwen3.5-122B-A10B` | `89.70%` | `72.25%` | `92.00%` | `90.15%` | `84.34%` | `88/98` (`89.8%`) |
| `Infra-LLM v5` Stage B (CPT + RFT) | `91.70%` | `73.00%` | `92.20%` | `95.60%` | `86.20%` | `90/98` (`91.8%`) |
| **`Infra-LLM v5` (`Qwen3.5-122B-A10B`)** | **`90.80%` (+1.10)** | **`80.80%` (+8.55)** | **`93.00%` (+1.00)** | **`97.00%` (+6.85)** | **`88.87%` (+4.53)** | **`96/98` (`98.0%`)** |

## Training Pipeline

Trained on `14× RTX 5090` (`2 nodes × 7 GPUs`, RoCEv2 RDMA) with FSDP2 CPU-offload, `--experts_impl grouped_mm`, and full 6-gram decontamination against all 120 held-out benchmarks:

1. **Stage A — Packed 256-Expert Domain CPT**: `16.04M` exact `Qwen3.5` tokens (`13,516` curated engineering docs packed into `5,033` 4K blocks) spanning Kubernetes internals, Go operators/NRI/CSI, Cilium/eBPF/RDMA, Ceph/Lustre/GPFS/3FS, Linux kernel networking/MM/IO, and HPC (`180` steps, `loss 1.431 -> 1.094`, `token_acc 70.4% -> 74.5%`).
2. **Stage B — 50%-Frontier-Distilled Dual-Mode 256-Expert RFT**: `2,450` syntax-verified dual-mode trajectories (`1,225` frontier-distilled across 10 domains + `1,225` verified replay, exact 50/50 think/direct balance) × 2 epochs (`88` steps, monotonic validation `eval_loss 1.0581 -> 1.0269 -> 1.0186 -> 1.0166`, `eval_token_acc 75.14%`).
3. **Stage C — Anti-Loop & Depth-Unlocking On-Policy RLVR-DPO/RPO**: `60` high-margin on-policy preference pairs (`mean margin +0.2827`, targeting `GatedDeltaNet` greedy repetition loops, executable code failures, and early truncation) trained with `beta=0.1, rpo_alpha=0.8` across all 256 routed experts (`rewards/accuracies 100%`, `margins +1.648`, boosting `v2 Extra-40` by `+7.80 pp` and total exec pass to `96/98`).

## Quickstart (`vLLM`)

### 6× 32 GiB GPUs (e.g., 6× RTX 5090, `TP=2 PP=3` Dynamic FP8)
```bash
vllm serve scclabs/Infra-LLM-Qwen3.5-122B-A10B \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 3 \
  --dtype bfloat16 \
  --quantization fp8 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.92 \
  --enable-prefix-caching \
  --language-model-only \
  --trust-remote-code \
  --reasoning-parser qwen3
```

### 8× 32 GiB+ GPUs (`TP=8` Dynamic FP8) or 4× 80 GiB GPUs (`TP=4` BF16/FP8)
```bash
vllm serve scclabs/Infra-LLM-Qwen3.5-122B-A10B \
  --tensor-parallel-size 8 \
  --dtype bfloat16 \
  --quantization fp8 \
  --max-model-len 32768 \
  --enable-prefix-caching \
  --language-model-only \
  --trust-remote-code \
  --reasoning-parser qwen3
```

### Recommended Sampling Parameters
- **Direct / Fast Mode** (`chat_template_kwargs={"enable_thinking": False}`): `temperature=0.2–0.4`, `top_p=0.95`, **`presence_penalty=0.8`** (recommended for Qwen3.5 `GatedDeltaNet` layers on long code/config lists).
- **Deep Thinking Mode** (`chat_template_kwargs={"enable_thinking": True}`): `temperature=0.6`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.6`.

## Links & Reproducibility

- Full training recipes, data pipelines, 120-task InfraBench suites, and engineering logs: [`github.com/scclabs/infra-llm`](https://github.com/scclabs/infra-llm)
- Compact 35B companion model (4-GPU `vLLM TP=4`): [`scclabs/Infra-LLM-Qwen4-35B-A3B`](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B)

## License

Apache License 2.0.
