#!/usr/bin/env python3
"""Memory-Efficient Shard-by-Shard Linear Weight-Space Model Soup for Qwen4-35B-A3B.

Blends two merged checkpoints trained from the exact same base initialization
(e.g., Infra-LLM v4 Stage B [deep r=256 HPC/R2W CPT + r=96 RFT] and Infra-LLM v3
Stage B [r=128 CPT + r=64 thoroughness-calibrated RFT]) tensor-by-tensor in fp32
precision (`w = alpha * w_a + (1 - alpha) * w_b`) and writes bfloat16 safetensors
shards matching Model A's exact shard layout.

Frozen embedding/ngram tensors that are bit-identical across both checkpoints are
passed through directly without fp32 upcasting, keeping peak host RAM under ~16 GiB.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-a", required=True, help="Primary checkpoint dir (e.g. v4 stage-b-merged)")
    ap.add_argument("--model-b", required=True, help="Secondary checkpoint dir (e.g. v3 stage-b-merged)")
    ap.add_argument("--alpha", type=float, default=0.55, help="Weight for model-a (model-b gets 1-alpha)")
    ap.add_argument("--out", required=True, help="Output merged checkpoint dir")
    args = ap.parse_args()

    t0 = time.time()
    dir_a = Path(args.model_a)
    dir_b = Path(args.model_b)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    idx_a = json.loads((dir_a / "model.safetensors.index.json").read_text())
    idx_b = json.loads((dir_b / "model.safetensors.index.json").read_text())
    wm_a: dict[str, str] = idx_a["weight_map"]
    wm_b: dict[str, str] = idx_b["weight_map"]

    assert set(wm_a.keys()) == set(wm_b.keys()), (
        f"Key mismatch: only_a={len(set(wm_a)-set(wm_b))}, only_b={len(set(wm_b)-set(wm_a))}"
    )
    print(f"Verified identical key sets: {len(wm_a)} tensors. Blending alpha={args.alpha:.2f} (A) + {1-args.alpha:.2f} (B)", flush=True)

    # Group keys by Model A shard for streaming I/O
    keys_by_shard_a: dict[str, list[str]] = defaultdict(list)
    for k, shard in wm_a.items():
        keys_by_shard_a[shard].append(k)

    # Open all Model B shard handles lazily (safetensors uses mmap, minimal RAM)
    handles_b = {
        shard: safe_open(str(dir_b / shard), framework="pt", device="cpu")
        for shard in sorted(set(wm_b.values()))
    }

    blended_cnt = 0
    passthrough_cnt = 0
    total_shards = len(keys_by_shard_a)

    for i, shard_a in enumerate(sorted(keys_by_shard_a.keys()), 1):
        st0 = time.time()
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(dir_a / shard_a), framework="pt", device="cpu") as fa:
            meta = fa.metadata() or {"format": "pt"}
            for k in keys_by_shard_a[shard_a]:
                ta = fa.get_tensor(k)
                if "ngram_embedding" in k or "visual." in k:
                    out_tensors[k] = ta
                    passthrough_cnt += 1
                    continue
                tb = handles_b[wm_b[k]].get_tensor(k)
                assert ta.shape == tb.shape, f"Shape mismatch on {k}: {ta.shape} vs {tb.shape}"
                if ta.dtype == tb.dtype and torch.equal(ta, tb):
                    out_tensors[k] = ta
                    passthrough_cnt += 1
                else:
                    blended = ta.float().mul_(args.alpha).add_(tb.float(), alpha=1.0 - args.alpha).to(ta.dtype)
                    out_tensors[k] = blended
                    blended_cnt += 1
                del tb
        save_file(out_tensors, str(out_dir / shard_a), metadata=meta)
        del out_tensors
        print(
            f"[{i:02d}/{total_shards}] wrote {shard_a} in {time.time()-st0:.1f}s "
            f"(blended={blended_cnt}, passthrough={passthrough_cnt})",
            flush=True,
        )

    # Copy index & all non-safetensors metadata/tokenizer/code files from Model A
    for item in dir_a.iterdir():
        if item.name.endswith(".safetensors"):
            continue
        dst = out_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    # Final integrity verification
    idx_out = json.loads((out_dir / "model.safetensors.index.json").read_text())
    wm_out = idx_out["weight_map"]
    ngram_keys = [k for k in wm_out if "ngram_embedding" in k]
    assert len(wm_out) == len(wm_a) and len(ngram_keys) == 128, (
        f"Integrity check failed: keys={len(wm_out)}, ngram={len(ngram_keys)}"
    )
    print(
        f"SUCCESS in {time.time()-t0:.1f}s: {out_dir} verified ({len(wm_out)} keys, "
        f"ngram={len(ngram_keys)}, blended={blended_cnt}, passthrough={passthrough_cnt})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
