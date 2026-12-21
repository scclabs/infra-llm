---
language:
  - zh
  - en
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
base_model: Qwen/Qwen4-35B-A3B
tags:
  - infrastructure
  - ai-infrastructure
  - kubernetes
  - linux
  - ebpf
  - rdma
  - sre
  - devops
  - golang
  - qwen4
  - moe
  - rlvr
  - dpo
  - vllm
---

# Infra-LLM v3 (`Qwen4-35B-A3B` 10-Domain Infrastructure Specialist)

**Infra-LLM v3** is an open-source, domain-specialized reasoning and engineering LLM fine-tuned from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (MoE, ~3.8B active parameters + 20.5B Per-Layer N-gram/Engram table) across **10 Infrastructure & AI Compute Platform domains**: Linux Kernel/eBPF, Kubernetes Core & Go Operators, Networking/Cilium/SR-IOV/RoCEv2, Storage (GPFS ECE / Ceph / 3FS / Lustre / CSI), AI Platform Scheduling (Kueue TAS / Volcano / DRA), GPU Cluster SRE, Distributed Training (NCCL / FSDP2 / Megatron / verl), LLM Inference (vLLM / SGLang / llm-d / GAIE), Agent Infra (Agent Sandbox / DevBox / containerd NRI / MCP), and Converged HPC (`soperator` Slurm-on-K8s / OpenMPI / PMIx / UCX).

Trained end-to-end on a single 8× RTX 5090 node via Domain Continued Pre-Training (CPT `r=128`, `2.29M` tokens) + Scaled Dual-Mode Grounded RFT (`1,500` verified trajectories, `r=64`), **Infra-LLM v3** reaches **`94.0%` bare / `96.5%` (+Hybrid BM25 RAG)** on **InfraBench v1** (within **0.7 pts** of Gemini 4 Carbon `97.2%`) and **`88.4%` bare / `92.6%` (+RAG)** across all **80 InfraBench v1 + v2 Extra-40 tasks** (**`98.5%`** executable syntax pass rate, **3.5× faster** than Base).

- **Hugging Face (Full Merged BF16, ~105.8 GiB)**: [`scclabs/Infra-LLM-Qwen4-35B-A3B`](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B)
- **Hugging Face (Compact Standalone LoRA)**: [`scclabs/Infra-LLM-Qwen4-35B-A3B-LoRA`](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B-LoRA)
- **Code, Recipes, Hybrid RAG Index Builder, Platform Manifests & Eval Traces**: [https://github.com/scclabs/infra-llm](https://github.com/scclabs/infra-llm)
- **License**: Apache License 2.0
- **Architecture**: `Qwen4MoeForConditionalGeneration` (BF16 merged weights including 20.5B PLE/Engram embedding table)
- **Dual-Mode Support**: Trained jointly on both **Thinking-ON (`<think>...</think>`)** deep root-cause reasoning and **Thinking-OFF (`<think></think>`)** concise production answers.

---

## Benchmark Results (80 Held-Out Tasks: InfraBench v1 + 10-Domain InfraBench v2 Extra-40)

Evaluated apples-to-apples on Day-0 `vLLM Qwen4 TP=4` (`max_tokens=6144`, deterministic executable verification via `gofmt -e`, `yaml.safe_load_all`, and `bash -n`):

| Model / Variant | InfraBench v1 (40) | InfraBench v2 Extra-40 (40) | **80-Task Combined** | Exec Pass (66) | Avg Latency |
| --- | :---: | :---: | :---: | :---: | :---: |
| Gemini 4 Carbon (Blind Reference) | **97.2%** (`32/32`) | — | — | `32/32` (`100.0%`) | — |
| Base `Qwen/Qwen4-35B-A3B` | `76.8%` (`17/32`) | `74.4%` (`24/34`) | `75.6%` | `41/66` (`62.1%`) | `35.7s` |
| Base `Qwen/Qwen4-35B-A3B` + Hybrid RAG | — | `82.6%` (`27/34`) | — | `27/34` (`79.4%`) | `40.7s` |
| `Infra-LLM v2` (bare / +RAG) | `88.6%`† | `81.5%` / `86.5%` | `85.1%` | `59/66` (`89.4%`) | `18.0s` / `14.7s` |
| **`Infra-LLM v3` (bare)** | **`94.0%` (+17.2)** | **`82.8%` (+8.4)** | **`88.4%` (+12.8)** | **`63/66` (`95.5%`)** | **`14.4s`** |
| **`Infra-LLM v3` + Hybrid BM25 RAG** | **`96.5%` (+19.7)** | **`88.7%` (+14.3)** | **`92.6%` (+17.0)** | **`65/66` (`98.5%`)** | **`10.2s`** |

---

## Training Method (`Infra-LLM v3`)

1. **Stage A — Domain Mid-Training / CPT (`swift pt`, `r=128, alpha=256`, 2 epochs)**: Continued pre-training on `2,161` sanitized infrastructure chunks (`~2.29M` tokens from production Kubernetes/storage cookbooks, Go Operator patterns, and `311` resolved upstream bugfix PRs/Issues across 13 CNCF/AI infra repos) on 8× RTX 5090 (`49m 23s`, `/dev/shm` tmpfs PLE cache).
2. **Stage B — Scaled Dual-Mode Grounded RFT (`swift sft`, `r=64, alpha=128`, 2 epochs)**: `1,500` train / `100` val verified trajectories across all 10 domains (including `110` 4-turn SRE investigations and `75` anti-hallucination trap defenses; `1,003/1,003` code blocks verified), converging to `eval_loss = 0.9099` / `eval_token_acc = 77.10%` in `36m 21s`.
3. **Layer 3 — Hybrid BM25 + Technical-Symbol RAG (`web/rag.py`)**: Zero-dependency `3,419`-chunk retriever (`0.9–1.8 ms` latency) stacking `+4.2 pp` on top of `Infra-LLM v3` weights (`88.4% → 92.6%`).

Full training recipes and ablations (including Stage C 103-pair RLVR-DPO ablation) are documented in [scclabs/infra-llm](https://github.com/scclabs/infra-llm/blob/main/experiments/log/2026-12-21-005-m5-infra-llm-v3.md).

---

## Quickstart: High-Throughput Serving with vLLM (~215 tok/s on 4× RTX 5090)

We recommend serving **Infra-LLM v2** with official Day-0 **vLLM Qwen4** (`vllm/vllm-openai:qwen4`) using Tensor Parallelism (`TP=4`), pinned host-RAM offloading for the 20.5B PLE/Engram table, Prefix Caching, and the native `qwen4` reasoning parser:

```bash
vllm serve scclabs/Infra-LLM-Qwen4-35B-A3B \
  --served-model-name infra-llm-qwen4-35b-a3b \
  --tensor-parallel-size 4 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.88 \
  --enable-prefix-caching \
  --language-model-only \
  --trust-remote-code \
  --reasoning-parser qwen4 \
  --engram-config='{"cpu_offload":true}'
```

### Measured Throughput (4× RTX 5090, BF16, vLLM TP=4)
- **Decode speed**: **`~200–215 tok/s`** per instance (`~433 tok/s` aggregate with two 4-GPU replicas on an 8× RTX 5090 node)
- **TTFT**: **`35–46 ms`** (with prefix caching)
- **VRAM footprint**: `~17.4 GiB` weights + `~1.2 GiB` CUDA graphs + `~9.4 GiB` KV cache per GPU (`~37.4 GiB` aggregate KV cache per 4-GPU instance); requires `>= 128 GiB` host RAM for CPU-offloaded PLE/Engram table.

### OpenAI-Compatible API Usage

#### 1. Concise Production Mode (Thinking-OFF, recommended for fast SRE/coding)

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

resp = client.chat.completions.create(
    model="infra-llm-qwen4-35b-a3b",
    messages=[
        {
            "role": "system",
            "content": "You are a Principal Infrastructure & AI Infrastructure Engineer.",
        },
        {
            "role": "user",
            "content": "RoCEv2 集群中 np_cnp_sent=0 且频繁触发 PFC Deadlock Watchdog，请给出根因链路与 mlx5 排查脚本。",
        },
    ],
    temperature=0.2,
    max_tokens=8192,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(resp.choices[0].message.content)
```

#### 2. Deep Reasoning Mode (Thinking-ON with vLLM Native `thinking_token_budget`)

For complex root-cause diagnosis, enable thinking with Qwen4's recommended reasoning sampling parameters and `thinking_token_budget` so thinking never exhausts the answer budget:

```python
resp = client.chat.completions.create(
    model="infra-llm-qwen4-35b-a3b",
    messages=[
        {
            "role": "user",
            "content": "24 块 1.92TB NVMe SSD 做 Lustre MDT，如何权衡 RAID10 vs RAID6 与 --inoderatio？",
        }
    ],
    temperature=0.6,
    top_p=0.95,
    max_tokens=16384,
    presence_penalty=0.5,
    extra_body={
        "top_k": 20,
        "thinking_token_budget": 4096,
        "chat_template_kwargs": {"enable_thinking": True},
    },
)
print("=== Reasoning ===\n", resp.choices[0].message.reasoning_content)
print("=== Answer ===\n", resp.choices[0].message.content)
```

---

## Scope & Limitations

- **Specialized Domain**: Optimized specifically for Linux, storage, networking/eBPF/RoCEv2, Kubernetes, GPU clusters, and Go/IaC infrastructure engineering. General creative writing or non-technical domains were not targeted.
- **Language-Model-Only Merged Weights**: Trained on text/code infrastructure tasks; deploy with `--language-model-only` in vLLM.
- **Operational Safety**: Always dry-run (`bash -n`, `kubectl diff`, staging cluster) before applying generated commands, sysctl changes, or Kubernetes manifests in production.

---

## Citation & Acknowledgments

Built on top of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) using [`ms-swift`](https://github.com/modelscope/ms-swift), [`vLLM`](https://github.com/vllm-project/vllm), and the [`scclabs`](https://github.com/scclabs) Kubernetes AI platform.

```bibtex
@misc{infra-llm-v2-2026,
  title  = {Infra-LLM v2: Infrastructure & AI Infrastructure Specialist LLM},
  author = {scclabs},
  year   = {2026},
  url    = {https://github.com/scclabs/infra-llm}
}
```
