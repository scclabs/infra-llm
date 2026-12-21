---
language:
  - zh
  - en
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
base_model: Qwen/Qwen4-35B-A3B
tags:
  - lora
  - peft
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
---

# Infra-LLM v2 — Standalone LoRA Adapter (`r=96`, ~631 MB)

This repository provides the **compact standalone PEFT LoRA adapter (`630.7 MB`, BF16, `r=96`, `alpha=192`, 594 linear modules)** for **Infra-LLM v2** on top of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).

It mathematically combines **Stage A Dual-Mode Verified RFT** (`r=64`, `alpha=128`, scale `2.0`) and **Stage B Anchored On-Policy RLVR-DPO** (`r=32`, `alpha=64`, scale `2.0`) into a single exact `r=96, alpha=192` adapter (`W_final = W_base + 2.0 * [B_A, B_B] @ [A_A; A_B]`), verified against the evaluated full merged checkpoint (`min cosine similarity >= 0.99993`, `worst BF16 diff <= 1 ULP`).

- **Full Merged BF16 Weights (ready to run directly in vLLM)**: [`scclabs/Infra-LLM-Qwen4-35B-A3B`](https://huggingface.co/scclabs/Infra-LLM-Qwen4-35B-A3B)
- **Code, Recipes, Platform Manifests & Eval Traces**: [https://github.com/scclabs/infra-llm](https://github.com/scclabs/infra-llm)
- **License**: Apache License 2.0

## Benchmark Results (InfraBench v1 — 40 Held-Out Tasks, 32 Executable)

| Model | Overall | Checklist | Exec Pass (`gofmt`/`yaml`/`bash -n`) | AI Infra / RDMA | Linux / eBPF | K8s Ops | Infra Dev (Go/IaC) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemini 4 Carbon (Ceiling) | **97.2%** | 96.0% | 32/32 (100.0%) | 93.6% | 96.4% | 98.8% | 100.0% |
| Base `Qwen/Qwen4-35B-A3B` | 67.3% | 82.5% | 12/32 (37.5%) | 58.0% | 63.6% | 74.8% | 72.8% |
| **Infra-LLM v2 (This Adapter)** | **88.6% (+21.3)** | **91.0% (+8.5)** | **27/32 (84.4%)** | **82.0% (+24.0)** | **88.4% (+24.8)** | **91.2% (+16.4)** | **92.8% (+20.0)** |

## Usage

### Option 1: Merge with `ms-swift` / `peft` (recommended for maximum vLLM speed)

```bash
swift export \
  --model Qwen/Qwen4-35B-A3B \
  --model_type qwen4_moe \
  --adapters scclabs/Infra-LLM-Qwen4-35B-A3B-LoRA \
  --merge_lora true \
  --device_map cpu \
  --output_dir ./infra-llm-v2-merged
```

Then serve at **~215 tok/s** on 4× RTX 5090 with official Day-0 vLLM Qwen4:

```bash
vllm serve ./infra-llm-v2-merged \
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

### Option 2: Load Directly with `peft`

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen4-35B-A3B", torch_dtype=torch.bfloat16, trust_remote_code=True
)
model = PeftModel.from_pretrained(base, "scclabs/Infra-LLM-Qwen4-35B-A3B-LoRA")
```
