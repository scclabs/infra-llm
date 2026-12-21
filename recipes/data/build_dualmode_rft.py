#!/usr/bin/env python3
"""Build Dual-Mode (Thinking + Non-Thinking) Verified RFT Dataset for Qwen4-35B-A3B.

Root-cause finding from M3 SFT v1 + M4a RLVR-DPO v1 error analysis:
  - 244/244 M3 SFT samples contained `<think>...</think>` reasoning traces.
  - Under `enable_thinking=False` inference (`<think></think>` prefix), the model had
    never seen non-thinking verified trajectories during SFT, so it retained Base
    Qwen4's ~9,800-char verbosity habit and truncated mid-code-block on 14/32 tasks
    even while achieving 89.0% technical checklist accuracy.

This script builds a dual-mode verified corpus (`train_dualmode_rft.jsonl`,
`val_dualmode_rft.jsonl`) that aligns BOTH Qwen4 modes natively via `ms-swift`'s
`add_non_thinking_prefix=True`:
  1. 244 Grounded Carbon CoT trajectories (thinking ON: `<think>...</think>` + answer)
  2. 244 Grounded Carbon Direct trajectories (thinking OFF: concise post-`</think>`
     answer, avg ~3,842 chars, auto-wrapped with `<think></think>` by `qwen4_moe`)
  3. 35×2 upsampled On-Policy Verified RLVR `exec=True` Chosen completions from M4
     (thinking OFF: avg 4,366 chars, mean verifiable reward 0.936, `gofmt`/`yaml`/`bash -n`
     verified on the 60-task RLVR prompt pool disjoint from InfraBench v1).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

THINK_STRIP_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

DIRECT_SYSTEM = (
    "You are a Principal Infrastructure & AI Infrastructure Engineer specializing in "
    "Linux kernel, storage, networking/eBPF/RoCEv2, Kubernetes, GPU clusters, and Go operators. "
    "Provide rigorous, concrete, production-ready diagnosis and code."
)


def strip_thinking(text: str) -> str:
    return THINK_STRIP_RE.sub("", text or "").strip()


def make_direct_sample(row: dict) -> dict | None:
    msgs = row.get("messages", [])
    if len(msgs) < 2:
        return None
    ans = strip_thinking(msgs[-1]["content"])
    if len(ans) < 200:
        return None
    new_msgs = []
    for m in msgs[:-1]:
        if m["role"] == "system":
            new_msgs.append({"role": "system", "content": DIRECT_SYSTEM})
        else:
            new_msgs.append(m)
    new_msgs.append({"role": "assistant", "content": ans})
    return {
        "id": f"{row.get('id', 'sft')}-direct",
        "domain": row.get("domain", "unknown"),
        "mode": "direct",
        "messages": new_msgs,
    }


def main() -> int:
    root = Path("/Users/wutz/dev/infra-llm")
    train_sft = [json.loads(l) for l in open(root / "data/processed/train.jsonl", encoding="utf-8") if l.strip()]
    val_sft = [json.loads(l) for l in open(root / "data/processed/val.jsonl", encoding="utf-8") if l.strip()]
    dpo_pairs = [
        json.loads(l)
        for l in open(root / "data/processed/rlvr_onpolicy_dpo.jsonl", encoding="utf-8")
        if l.strip()
    ]

    dual_train: list[dict] = []
    # 1. Original 244 thinking-ON Carbon CoT trajectories
    for r in train_sft:
        dual_train.append(
            {
                "id": f"{r.get('id', 'sft')}-cot",
                "domain": r.get("domain", "unknown"),
                "mode": "thinking",
                "messages": r["messages"],
            }
        )
    # 2. 244 non-thinking direct Carbon verified answers
    direct_cnt = 0
    for r in train_sft:
        d = make_direct_sample(r)
        if d:
            dual_train.append(d)
            direct_cnt += 1
    # 3. 35×2 upsampled on-policy verified RLVR chosen completions (non-thinking)
    rft_cnt = 0
    for rep in range(2):
        for p in dpo_pairs:
            dual_train.append(
                {
                    "id": f"{p['id']}-rft{rep}",
                    "domain": p["domain"],
                    "mode": "rlvr_onpolicy_rft",
                    "messages": p["messages"],
                }
            )
            rft_cnt += 1

    rng = random.Random(42)
    rng.shuffle(dual_train)

    dual_val: list[dict] = []
    for r in val_sft:
        dual_val.append(
            {
                "id": f"{r.get('id', 'val')}-cot",
                "domain": r.get("domain", "unknown"),
                "mode": "thinking",
                "messages": r["messages"],
            }
        )
        d = make_direct_sample(r)
        if d:
            dual_val.append(d)

    out_train = root / "data/processed/train_dualmode_rft.jsonl"
    out_val = root / "data/processed/val_dualmode_rft.jsonl"
    with open(out_train, "w", encoding="utf-8") as f:
        for row in dual_train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out_val, "w", encoding="utf-8") as f:
        for row in dual_val:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"Built dual-mode RFT dataset: train={len(dual_train)} "
        f"(thinking={len(train_sft)}, direct={direct_cnt}, rlvr_onpolicy_rft={rft_cnt}), "
        f"val={len(dual_val)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
