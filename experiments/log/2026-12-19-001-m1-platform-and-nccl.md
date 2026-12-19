# Experiment Log 001 — M1 Platform Readiness, NCCL Preflight, DataDock & ImageBuild

- **Date**: 2026-12-19 → 2026-12-20
- **Cluster**: `bz1-dev1` (8× RTX 5090 / 256 GiB VRAM / 1006 GiB RAM on `gn-10-243-145-105`)
- **Objective**: Provision all `scclabs` platform prerequisites end-to-end, fix every upstream platform component bug discovered during dogfooding, validate 8-GPU NCCL bandwidth, publish our verified Carbon CoT + RLVR corpus to DataDock, build the Day-0 Qwen4-35B-A3B training/serving image via `scclabs/imgbuild`, and sync `Qwen/Qwen4-35B-A3B` (105.9 GiB) into ModelHub.

## 1. 8-GPU RTX 5090 Intra-Node NCCL Preflight (`scclabs/training`)

- **Manifest**: `TrainTask/nccl-preflight-8gpu-1node` on `gn-10-243-145-105` (`gpu-5090-8x`)
- **Result**: **PASS (23s, 0 errors)**
  - Average bus bandwidth (`busbw`): **33.15 GB/s**
  - Peak bus bandwidth (`busbw`): **37.11 GB/s**
  - Auto-injected `/dev/shm`: **450 GiB**
  - `ulimit -l`: **`unlimited`** (`PLAT-002` verified resolved)

## 2. Grounded Corpus & InfraBench v1 Baseline

- **Verified SFT Corpus (`data/processed/{train,val}.jsonl`)**: **265 / 265 samples** (0 rejected by `verify_dataset.py`; 244 train / 21 val):
  - AI Infra & RDMA/GPU: 60 samples (89/89 bash, 46/46 yaml, 20/20 py, 2/2 go)
  - Linux, Storage & eBPF: 60 samples (99/99 bash, 12/12 yaml, 4/4 go)
  - Kubernetes Ops & Scheduling: 60 samples (77/77 bash, 64/64 yaml, 8/8 go)
  - Infra Dev (Go & IaC): 60 samples (70/70 gofmt, 14/14 yaml, 9/9 bash)
  - General Replay: 25 samples (18/18 py executed, 7/7 go vet)
- **RLVR Verifiable Pool (`data/processed/rlvr_grpo_swift.jsonl`)**: 60 verifiable tasks (51/60 with deterministic executable checks: `gofmt -e`, `yaml.safe_load_all`, `bash -n`) + static Linux `amd64` `gofmt` installed at `/checkpoints/bin/gofmt` on `infra-llm-checkpoints`.
- **DataDock Publication (`ClusterDataset/infra-cot-sft`)**: Published cleanly to `shared-vast-cs` (`datadock-vast-cs-rw`, 200 GiB) as `v2` (`6 files, 5.3 MiB, defaultVersion: v2, state: Ready`) and verified live ROX Shadow PVC injection via `datadock.scclabs.dev/mounts`.
- **Held-Out InfraBench v1 Ceiling (`eval/results/gemini-4-carbon-infrabench-v1.json`)**:
  - **Gemini 4 Carbon (Blind)**: **97.2%** overall (32/32 exec passed; AI Infra `93.6%`, Linux/Net `96.4%`, K8s `98.8%`, Infra Dev `100.0%`).

## 3. Day-0 Qwen4 Image Build (`scclabs/imgbuild`)

- **Manifest**: [`platform/imgbuild/imagebuild-train.yaml`](../../platform/imgbuild/imagebuild-train.yaml)
- **Artifact**: `cr.dev1.bz1.paratera.com:7443/infra-llm/train-qwen4:v0.1.0` (`sha256:642d4481e71d113da5e99dbbb9d8774a28614178bb4d98937a83e5e1c21655ef`, 9.60 GB)
- **Key Findings & Fixes**:
  - Built directly atop Harbor-local `cr.dev1.bz1.paratera.com:7443/maas/vllm/vllm-openai:v0.27.1` (`torch==2.13.0+cu130`, CUDA 13.0 Blackwell `sm_120`).
  - Omitted `--upgrade` in `uv pip install` so CUDA 13.0 `torch` / `triton` / `nvidia-*-cu13` wheels remained intact, installing exact Day-0 Qwen4 stack: `transformers==5.26.0`, `ms-swift==4.6.2`, `peft==0.22.0`, `trl==0.29.1`, `liger-kernel==0.8.7`, `flash-linear-attention==0.6.2`, `tiktoken==0.14.0`, `tokenizers==0.23.3`, `huggingface-hub==2.8.0`.
  - Pre-flight image verification (`verify-swift-462` & `inspect-swift-args`) verified native `Qwen4MoeForConditionalGeneration`, `_pin_qwen4_exp_ple_ngram_on_host` (`NGRAM_EMBEDDING_CPU_OFFLOAD=1` with `--fsdp fsdp2`), `--tuner_type lora`, `--experts_impl grouped_mm`, `--freeze_vit true`, `--freeze_aligner true`, and `swift.rewards.orm.ORM` registration of `infra_verifiable`.

## 4. Upstream `scclabs` Platform PRs Merged & Deployed During M1

| Issue | Repo | PR(s) | Release & `bz1-dev1` Rollout |
| --- | --- | --- | --- |
| `PLAT-005` | `scclabs/modelhub` | [#15](https://github.com/scclabs/modelhub/pull/15), [#16](https://github.com/scclabs/modelhub/pull/16) | `v0.3.1` (Helm rev 6): Transformers v5 nested `text_config` + `.py` `RequiresTrustRemoteCode` + 15s progress logs |
| `PLAT-006` | `scclabs/imgbuild` | [#59](https://github.com/scclabs/imgbuild/pull/59), [#60](https://github.com/scclabs/imgbuild/pull/60) | `v0.6.3` (Helm rev 38): 18-attempt `blobRetryTransport` (~290s total) for Harbor pull-through cache |
| `PLAT-003` | `scclabs/infersvc` | [#95](https://github.com/scclabs/infersvc/pull/95) | `v0.6.0` (Helm rev 20): Native ModelHub v0.3 `ClusterModel`/`Model` Shadow PVC adapter + `WarmingCache` 15s requeue |
| `PLAT-008` | `scclabs/modelhub` | [#17](https://github.com/scclabs/modelhub/pull/17), [#18](https://github.com/scclabs/modelhub/pull/18) | `v0.3.2` (Helm rev 7): Per-file 8× retry + HTTP `Range` `.part` resume + `backoffLimit=5`; verified live resuming `2.5 GiB` on `model-00008-of-00033.safetensors` |
| `PLAT-009`–`011` | `scclabs/infersvc` | [#96](https://github.com/scclabs/infersvc/pull/96) | `v0.6.1` (Helm rev 21): Workspace `ExternalName` EPP policy fallback + auto `Service` backend, `ModelRoute` `sectionName` & default Gateway (`gateway-system/shared:https`), early `WarmingCache` persistence; verified `qwen4-35b-a3b-eval` in `WarmingCache` & `HTTPRoute` `Accepted=True` |
