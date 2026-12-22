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
  - hpc
  - slurm
  - infiniband
  - lustre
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

# Infra-LLM v4 (`Qwen4-35B-A3B` Standalone Zero-RAG Infrastructure & HPC Specialist)

**Infra-LLM v4** is an open-source, **purely parametric (ZERO RAG required at inference)** domain-specialized reasoning and engineering LLM fine-tuned from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (MoE, ~3.8B active parameters + 20.5B Per-Layer N-gram/Engram table) across **Linux Kernel/eBPF, Kubernetes Core & Go Operators, Networking/Cilium/Spiderpool/RoCEv2, Storage (Lustre / GPFS ECE / BeeGFS / Ceph / 3FS / CSI), AI Platform Scheduling (Kueue TAS / Volcano / DRA), GPU Cluster SRE, Distributed Training (NCCL / FSDP2 / Megatron / verl), LLM Inference (vLLM / SGLang / llm-d / GAIE), Agent Infra (Agent Sandbox / DevBox / containerd NRI / MCP), and Supercomputing HPC (Slurm HA / FairTree / GRES / cgroup v2 / `soperator` / InfiniBand NDR & XDR / OpenSM / SHARP / OpenMPI 5 / PMIx 5 / UCX / Pyxis / Enroot / Apptainer / Spack / Lmod / HPL / HPCG / IOR / OSU)**.

Built specifically for standalone open-source deployment with **zero external RAG dependency**, **Infra-LLM v4** achieves **`91.42%` across 100 held-out production tasks** (`InfraBench v1 95.30%`, `InfraBench v2 Extra-40 86.05%`, `InfraBench-HPC 20 94.40%`), **`82/82 (100.0%)` perfect deterministic executable code pass rate**, and **3.8× lower latency** than Base (`9.42s` vs `35.70s` on `vLLM TP=4`).

- **Hugging Face (Full Merged BF16 `v4.0`, ~105.8 GiB, canonical 33 shards)**: [`scclabs/Infra-LLM-Qwen4-35B-A3B`](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B) (`main` / tag `v4.0`; `v2.0` archived on tag `v2.0`)
- **Code, Training Recipes, Verifiers, Platform Manifests & 100-Task Eval Traces**: [https://github.com/scclabs/infra-llm](https://github.com/scclabs/infra-llm)
- **License**: Apache License 2.0
- **Architecture**: `Qwen4MoeForConditionalGeneration` (BF16 merged weights including 20.5B PLE/Engram embedding table, `1,435` weight keys, `128` ngram keys)
- **Dual-Mode Support**: Trained jointly on both **Thinking-ON (`<think>...</think>`)** deep root-cause reasoning and **Thinking-OFF (`<think></think>`)** fast, thorough production answers.

---

## Benchmark Results (100 Held-Out Tasks — PURE BARE WEIGHTS, ZERO RAG)

Evaluated apples-to-apples on Day-0 `vLLM Qwen4 TP=4` (`max_tokens=6144`, `temperature=0.2`, Non-Thinking mode, **ZERO RAG**, deterministic executable verification via `gofmt -e`, `yaml.safe_load_all`, `bash -n`, and JSON validation):

| Model / Variant (**ZERO RAG**) | InfraBench v1 (40) | InfraBench v2 Extra-40 (40) | InfraBench-HPC 20 (20) | **100-Task Bare Avg** | Exec Pass (82) | Avg Latency |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemini 4 Carbon (Blind Reference) | **97.20%** (`32/32`) | — | — | — | `32/32` (`100.0%`) | — |
| Base `Qwen/Qwen4-35B-A3B` | `76.80%` (`17/32`) | `74.43%` (`24/34`) | `79.75%` (`10/16`) | `76.44%` | `51/82` (`62.2%`) | `35.70s` |
| `Infra-LLM v3` (Bare) | `94.00%` (`31/32`) | `82.83%` (`32/34`) | `93.80%` (`16/16`) | `89.49%` | `79/82` (`96.3%`) | `14.42s` |
| `Infra-LLM v4` Stage B (Bare) | `92.30%` (`31/32`) | `82.10%` (`34/34`) | `92.00%` (`16/16`) | `88.16%` | `81/82` (`98.8%`) | `7.70s` |
| `Infra-LLM v4` Soup-55/45 (Bare) | `93.70%` (`30/32`) | `84.80%` (`33/34`) | `94.20%` (`16/16`) | `90.24%` | `79/82` (`96.3%`) | `11.08s` |
| **`Infra-LLM v4` Champion (Stage C, Bare)** | **`95.30%` (`32/32`)** | **`86.05%` (`34/34`)** | **`94.40%` (`16/16`)** | **`91.42%` (+14.98)** | **`82/82` (`100.0%`!)** | **`9.42s` (3.8×)** |

### Highlights Across 18 Infrastructure & HPC Domains (ZERO RAG)
- **`InfraBench v1` (`95.30%`, `32/32` exec)**: `infra-dev-go-iac` **`100.0%`**, `kubernetes-scheduling-ops` **`96.8%`**, `linux-storage-ebpf` **`95.2%`**, `ai-infra-rdma-gpu` **`89.2%`** — within **`1.9 pp`** of Gemini 4 Carbon (`97.20%`) using pure bare weights.
- **`InfraBench v2 Extra-40` (`86.05%`, `34/34` exec, `+3.22 pp` bare gain over v3)**: `linux-os` **`94.0%`**, `network` (Cilium/RDMA) **`94.0%`**, `gpu-sre` **`94.0%`**, `inference` (vLLM/SGLang/llm-d) **`94.0%`**, `k8s-core` **`88.0%`**, `storage` (3FS/Ceph/CSI) **`82.0%`**, `hpc` **`82.0%`**, `ai-infra` **`81.0%`**.
- **`InfraBench-HPC 20` (`94.40%`, `16/16` exec, `+14.65 pp` vs Base)**: `hpc-slurm` **`97.6%`**, `hpc-perf-conv` **`97.6%`**, `hpc-fabric-mpi` **`91.2%`**, `hpc-storage` **`91.2%`**.

---

## Training Pipeline (`Infra-LLM v4`)

1. **Stage A — Deep Parametric Domain CPT (`swift pt`, `r=256, alpha=512`, ~880M trainable params, 3 epochs = 486 steps)**: Continued pre-training on **`5,187` sanitized infrastructure & HPC chunks (`~5.76M` tokens)** covering official upstream docs (`SchedMD/slurm`, `open-mpi/ompi`, `openpmix`, `openucx`, `spack`, `TACC/Lmod`, `nebius/soperator`, `NVIDIA/pyxis`, `NVIDIA/enroot`, `apptainer`, `hpc/ior`, `kubevirt`, `3FS`, `rook`, `Cilium`, `Spiderpool`, `kueue`, `vllm`, `llm-d`, `verl`, `agent-sandbox`, `containerd/nri`), `489` resolved upstream bugfix PRs/Issues, and production Kubernetes/storage cookbooks (`2h 49m` on 8× RTX 5090 with `/dev/shm` tmpfs PLE caching).
2. **Stage B — Active-Reading "RAG-to-Weights" + Deep HPC Dual-Mode RFT (`swift sft`, `r=96, alpha=192`, 3 epochs = 309 steps)**: Trained on **`3,276`** verified dual-mode trajectories (including `+1,000` newly synthesized HPC & RAG-to-Weights trajectories with `2,304/2,304` code blocks deterministically verified and `0` contamination against all 100 held-out InfraBench tasks), converging monotonically to **`eval_loss = 0.8191` / `eval_token_acc = 78.64%`** (`1h 54m` on 8× RTX 5090 using custom `_ChunkedCrossEntropySum` autograd saving `-4.50 GiB` VRAM).
3. **Stage B.5 — Linear Weight-Space Model Soup (`recipes/merge/model_soup.py`)**: fp32 shard-by-shard linear blend (`0.55 × v4 Stage B + 0.45 × v3 Stage B`), combining `v4`'s deep `r=256` HPC/Cilium/R2W parametric weights and `98.8%` code precision with `v3`'s thoroughness prior (`90.24%` bare).
4. **Stage C — High-Margin On-Policy Verifiable RLVR-DPO/RPO (`swift rlhf`, `r=32, alpha=64, beta=0.1, rpo_alpha=0.8`, 2 epochs)**: Sampled on-policy rollouts across `200` strictly disjoint verifiable RLVR prompts (`160` 10-domain + `40` HPC), strictly filtered to **`64` high-margin pairs** (`chosen = 0.9000`, `rejected = 0.6652`, `margin = +0.2348`, zero brevity compression bias), pushing bare-weight accuracy to **`91.42%`** and eliminating every remaining code/truncation failure (**`82/82 = 100.0%`** exec pass).

Full experiment logs, recipes, and ablations are available at [scclabs/infra-llm](https://github.com/scclabs/infra-llm/blob/main/experiments/log/2026-12-22-006-m6-infra-llm-v4.md).

---

## Quickstart: High-Throughput Serving with vLLM (~215 tok/s on 4× RTX 5090)

Serve **Infra-LLM v4** directly with official Day-0 **vLLM Qwen4** (`vllm/vllm-openai:qwen4`) using Tensor Parallelism (`TP=4`), pinned host-RAM offloading for the 20.5B PLE/Engram table, Prefix Caching, and the native `qwen4` reasoning parser:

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
- **VRAM footprint**: `~17.0 GiB` weights + `~1.2 GiB` CUDA graphs + `~9.4 GiB` KV cache per GPU (`~37.4 GiB` aggregate KV cache per 4-GPU instance); requires `>= 128 GiB` host RAM for CPU-offloaded PLE/Engram table.

### OpenAI-Compatible API Usage

#### 1. Fast Production Mode (Thinking-OFF, recommended for SRE, HPC & Go/YAML coding)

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
            "content": "Slurm 24.05 + OpenMPI 5.0 + InfiniBand NDR 集群中出现 PMIx 超时与 UCX 回退 TCP，请给出完整根因排查与 sbatch/UCX 修复配置。",
        },
    ],
    temperature=0.2,
    max_tokens=8192,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(resp.choices[0].message.content)
```

#### 2. Deep Reasoning Mode (Thinking-ON with vLLM Native `thinking_token_budget`)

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

- **Specialized Domain**: Optimized specifically for Linux, storage (Lustre/GPFS/BeeGFS/Ceph/3FS/CSI), networking (eBPF/Cilium/RoCEv2/InfiniBand/UCX), Kubernetes/Go Operators/NRI, Slurm/MPI/Spack/Pyxis HPC, GPU clusters, distributed training, LLM serving, and Agent Sandbox infrastructure.
- **Language-Model-Only Merged Weights**: Trained on text/code infrastructure tasks; deploy with `--language-model-only` in vLLM.
- **Operational Safety**: Always dry-run (`bash -n`, `kubectl diff`, staging cluster) before applying generated commands, sysctl changes, Slurm configs, or Kubernetes manifests in production.

---

## Citation & Acknowledgments

Built on top of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) using [`ms-swift`](https://github.com/modelscope/ms-swift), [`vLLM`](https://github.com/vllm-project/vllm), and the [`scclabs`](https://github.com/scclabs) Kubernetes AI platform.

```bibtex
@misc{infra-llm-v4-2026,
  title  = {Infra-LLM v4: Standalone Zero-RAG Infrastructure & HPC Specialist LLM},
  author = {scclabs},
  year   = {2026},
  url    = {https://github.com/scclabs/infra-llm}
}
```
