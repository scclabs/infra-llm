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

# Infra-LLM v2 (`Qwen4-35B-A3B` Infrastructure Specialist)

**Infra-LLM v2** is an open-source, domain-specialized reasoning and engineering LLM fine-tuned from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (MoE, ~3.8B active parameters + 20.5B Per-Layer N-gram/Engram table) for **Linux Kernel, Storage, Networking/eBPF, RoCEv2/RDMA, Kubernetes Operations, GPU Cluster SRE, and Infrastructure Development (Go Operators / IaC / Bash)**.

Trained end-to-end on a single 8× RTX 5090 node (`bz1-dev1`) using the cloud-native [`scclabs`](https://github.com/scclabs) AI training & serving stack, **Infra-LLM v2** closes **71.2%** of the gap between base `Qwen4-35B-A3B` and frontier general models (**Gemini 4 Carbon**) on **InfraBench v1**, while more than doubling executable code verification accuracy (**84.4%** vs **37.5%**) and cutting response verbosity by **38.6%**.

- **Hugging Face (Full Merged BF16, 33 shards, ~105.8 GiB)**: [`scclabs/Infra-LLM-Qwen4-35B-A3B`](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B)
- **Hugging Face (Compact Standalone LoRA, `r=96`, ~631 MB)**: [`scclabs/Infra-LLM-Qwen4-35B-A3B-LoRA`](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B-LoRA)
- **Code, Recipes, Platform Manifests & Eval Traces**: [https://github.com/scclabs/infra-llm](https://github.com/scclabs/infra-llm)
- **License**: Apache License 2.0
- **Architecture**: `Qwen4MoeForConditionalGeneration` (BF16 merged weights, 33 safetensors shards, ~105.8 GiB including 20.5B PLE/Engram embedding table)
- **Dual-Mode Support**: Trained jointly on both **Thinking-ON (`<think>...</think>`)** deep root-cause reasoning and **Thinking-OFF (`<think></think>`)** concise production answers.

---

## Benchmark Results (InfraBench v1)

Evaluated across **40 held-out production infrastructure tasks** (**32** with deterministic executable verification via `gofmt -e`, `yaml.safe_load_all`, and `bash -n`):

| Model / Stage | Overall | Checklist | Exec Pass (`gofmt`/`yaml`/`bash -n`) | Perfect `1.00` | Avg Chars (Non-Thinking) | AI Infra / RDMA | Linux / eBPF | K8s Ops | Infra Dev (Go/IaC) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemini 4 Carbon (Blind Teacher Ceiling) | **97.2%** | 96.0% | 32/32 (100.0%) | 32/40 | — | 93.6% | 96.4% | 98.8% | 100.0% |
| Base `Qwen/Qwen4-35B-A3B` (Zero-shot) | 67.3% | 82.5% | 12/32 (37.5%) | 10/40 | 9,803 | 58.0% | 63.6% | 74.8% | 72.8% |
| M3 `Infra-LLM SFT v1` (FSDP2 LoRA) | 74.8% (+7.5) | 89.0% (+6.5) | 15/32 (46.9%) | 12/40 | 9,296 | 76.8% | 74.4% | 74.0% | 74.0% |
| **M4b `Infra-LLM v2` (Final)** | **88.6% (+21.3)** | **91.0% (+8.5)** | **27/32 (84.4%)** | **24/40** | **6,016 (-38.6%)** | **82.0% (+24.0)** | **88.4% (+24.8)** | **91.2% (+16.4)** | **92.8% (+20.0)** |

### Key Gains Over Base `Qwen/Qwen4-35B-A3B`
- **+46.9 pp** executable syntax/build pass rate (`12/32 → 27/32`, **2.25×** higher)
- **+24.8 pp** on Linux Kernel, Storage & eBPF Networking (`63.6% → 88.4%`)
- **+24.0 pp** on AI Infrastructure, GPU Xid & RoCEv2/NCCL (`58.0% → 82.0%`)
- **+20.0 pp** on Infrastructure Development: Go Operators & IaC (`72.8% → 92.8%`)
- **+16.4 pp** on Kubernetes Operations & Scheduling (`74.8% → 91.2%`)
- **-38.6%** average response length in non-thinking mode (`9,803 → 6,016` chars), drastically reducing truncation and wall-clock latency

---

## Training Method

1. **Grounded Data Synthesis & Sandbox Verification**: Synthesized multi-domain SRE & Infra-Dev trajectories covering AI Infra/RDMA (30%), Linux/Storage/eBPF (25%), Kubernetes Ops (25%), and Go/IaC Dev (20%), filtered through deterministic syntax/compiler checks (`gofmt -e`, `yaml.safe_load_all`, `bash -n`).
2. **Stage A — Dual-Mode Verified RFT**: FSDP2 LoRA (`r=64`, `alpha=128`, `all-linear`, `group_by_length=true`) over `558` train / `42` val dual-mode samples (`244` Thinking-ON `<think>...</think>` + `244` Thinking-OFF `<think></think>` + `70` verified on-policy RLVR winners), achieving `eval_loss = 0.9136` and `eval_token_acc = 76.60%` on 8× RTX 5090 (`56m 21s`, peak `30.44 GiB` VRAM).
3. **Stage B — Anchored On-Policy RLVR-DPO/RPO**: Extracted `35` high-margin (`+0.306`) on-policy preference pairs scored by deterministic executable verifiers, followed by anchored DPO/RPO (`beta=0.1`, `rpo_alpha=0.5`, `lr=1.5e-5`, `5m 23s`).
4. **Full BF16 Weight Merge**: Merged LoRA adapters cleanly back into full `Qwen4-35B-A3B` BF16 weights (`1,435` weight keys, `128` PLE N-gram shards preserved).

Full training recipes and experiment logs are available in [scclabs/infra-llm](https://github.com/scclabs/infra-llm/blob/main/experiments/log/2026-12-20-004-m4-rlvr-v2.md).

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
