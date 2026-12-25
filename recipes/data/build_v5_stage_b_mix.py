#!/usr/bin/env python3
"""Build the exact 50% Gemini-Carbon / 50% v4-Replay dual-mode Stage B RFT curriculum.

Uses exact provenance from `data/v5/carbon_*.jsonl` + `data/v4/packaged/train_v4_dualmode.jsonl`
through the exact same decontamination, syntax-verification, and zero-leak filters as
`build_v5_dataset.py` so Stage B receives 100.0% of all 1,225 verified Gemini Carbon (High)
train trajectories plus 1,225 stratified verified v4 dual-mode replay trajectories (exact
2,450 train rows = 350 microbatches / 87.5 optimizer steps across 2 epochs on 14 GPUs),
plus a 98-sample (= exact 7 microbatches on 14 GPUs) Carbon-heavy stratified validation set.
"""

from __future__ import annotations

import glob
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v5_dataset as b5  # noqa: E402

ROOT = Path("/Users/wutz/dev/infra-llm")
PKG_DIR = ROOT / "data/v5/packaged"


def main() -> int:
    n_bench, benches = b5.load_benchmark_ngrams()
    carbon_files = sorted(glob.glob(str(ROOT / "data/v5/carbon_*.jsonl")))
    seen_prompts: set[str] = set()
    carbon_rows: list[dict] = []
    replay_rows: list[dict] = []

    def ingest(path: Path, source: str, bucket: list[dict]) -> None:
        if not path.exists():
            return
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            norm = b5.normalize_sample(obj, source)
            if norm is None:
                continue
            full_txt = norm["messages"][1]["content"] + "\n" + norm["messages"][2]["content"]
            if b5.LEAK_RE.search(full_txt):
                continue
            if b5.is_contaminated(norm["messages"][1]["content"], benches):
                continue
            ok, _, _ = b5.verify_code_blocks(norm["messages"][2]["content"])
            if not ok:
                continue
            key = hashlib.sha256(
                (norm["mode"] + "|" + norm["messages"][1]["content"]).encode("utf-8")
            ).hexdigest()[:24]
            if key in seen_prompts:
                continue
            seen_prompts.add(key)
            bucket.append(norm)

    for cf in carbon_files:
        ingest(Path(cf), f"carbon/{Path(cf).stem}", carbon_rows)
    ingest(ROOT / "data/v4/packaged/train_v4_dualmode.jsonl", "v4_replay", replay_rows)

    # Exact same stratified split logic as build_v5_dataset.py (seed 42) so val/train match v7
    rng = random.Random(42)
    all_rows = carbon_rows + replay_rows
    rng.shuffle(all_rows)

    by_dom: dict[str, list[dict]] = defaultdict(list)
    for r in all_rows:
        by_dom[r["domain"]].append(r)

    val_rows: list[dict] = []
    train_carbon: list[dict] = []
    train_replay: list[dict] = []
    target_val = min(300, max(120, len(all_rows) // 16))
    for dom, items in sorted(by_dom.items()):
        items_sorted = sorted(
            items, key=lambda x: (0 if x["source"].startswith("carbon") else 1, rng.random())
        )
        n_v = max(8, round(target_val * len(items) / max(len(all_rows), 1)))
        n_v = min(n_v, max(1, len(items) // 5))
        val_rows.extend(items_sorted[:n_v])
        for r in items_sorted[n_v:]:
            if r["source"].startswith("carbon"):
                train_carbon.append(r)
            else:
                train_replay.append(r)

    # Balance replay by mode so the combined 2,450 train mix stays ~50/50 think vs direct
    c_think = sum(1 for r in train_carbon if r["mode"] == "think")
    c_direct = len(train_carbon) - c_think
    target_total = 2450
    need_replay = max(0, target_total - len(train_carbon))
    target_think = target_total // 2
    need_r_think = max(0, min(need_replay, target_think - c_think))
    need_r_direct = need_replay - need_r_think

    r_think = [r for r in train_replay if r["mode"] == "think"]
    r_direct = [r for r in train_replay if r["mode"] == "direct"]
    rng.shuffle(r_think)
    rng.shuffle(r_direct)
    selected_replay = r_think[:need_r_think] + r_direct[:need_r_direct]
    if len(selected_replay) < need_replay:
        leftover = r_think[need_r_think:] + r_direct[need_r_direct:]
        rng.shuffle(leftover)
        selected_replay.extend(leftover[: need_replay - len(selected_replay)])

    stage_b_train = train_carbon + selected_replay
    rng.shuffle(stage_b_train)

    # Carbon-heavy stratified 98-sample validation set (exact 7 microbatches on 14 GPUs)
    val_by_dom: dict[str, list[dict]] = defaultdict(list)
    for r in val_rows:
        val_by_dom[r["domain"]].append(r)
    stage_b_val: list[dict] = []
    # Prefer Carbon validation samples across all 10 domains first
    val_carbon = [r for r in val_rows if r["source"].startswith("carbon")]
    val_replay = [r for r in val_rows if not r["source"].startswith("carbon")]
    rng.shuffle(val_carbon)
    rng.shuffle(val_replay)
    # Stratified 84 Carbon + 14 Replay = 98 val rows
    by_c_dom: dict[str, list[dict]] = defaultdict(list)
    for r in val_carbon:
        by_c_dom[r["domain"]].append(r)
    for dom in sorted(by_c_dom):
        items = by_c_dom[dom]
        k = max(4, round(84 * len(items) / max(len(val_carbon), 1)))
        stage_b_val.extend(items[:k])
    if len(stage_b_val) > 84:
        rng.shuffle(stage_b_val)
        stage_b_val = stage_b_val[:84]
    stage_b_val.extend(val_replay[: 98 - len(stage_b_val)])
    rng.shuffle(stage_b_val)

    out_train = PKG_DIR / "train_v5_carbon50_2450.jsonl"
    out_val = PKG_DIR / "val_v5_carbon98.jsonl"
    with out_train.open("w", encoding="utf-8") as f:
        for r in stage_b_train:
            f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
    with out_val.open("w", encoding="utf-8") as f:
        for r in stage_b_val:
            f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")

    summary = {
        "benchmarks_checked": n_bench,
        "train_total": len(stage_b_train),
        "train_carbon": len(train_carbon),
        "train_replay": len(selected_replay),
        "train_by_mode": dict(Counter(r["mode"] for r in stage_b_train)),
        "train_by_domain": dict(Counter(r["domain"] for r in stage_b_train).most_common()),
        "val_total": len(stage_b_val),
        "val_carbon": sum(1 for r in stage_b_val if r["source"].startswith("carbon")),
        "val_replay": sum(1 for r in stage_b_val if not r["source"].startswith("carbon")),
        "val_by_mode": dict(Counter(r["mode"] for r in stage_b_val)),
        "val_by_domain": dict(Counter(r["domain"] for r in stage_b_val).most_common()),
    }
    (PKG_DIR / "stage_b_mix_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
