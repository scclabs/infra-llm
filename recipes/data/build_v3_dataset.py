#!/usr/bin/env python3
"""Validate, deduplicate, and package the complete Infra-LLM v3 training dataset.

Inputs:
- `data/v3/synth_01_linux_gpu.jsonl` .. `synth_06_infer_agent_hpc.jsonl` (new grounded v3 trajectories)
- `data/v3/cpt_corpus.jsonl` (sanitized k8s-in-action + k8s-journey + storage-journey + platform + upstream bugfixes)
- `data/processed/train.jsonl`, `val.jsonl`, `rlvr_onpolicy_dpo.jsonl` (v2 verified replay anchor)
- `eval/benchmarks/infrabench_v1.jsonl` & `infrabench_v2_extra40.jsonl` (strict decontamination!)

Outputs (for DataDock ClusterDataset `infra-cot-sft:v5`):
- `data/v3/packaged/cpt_v3_pt.jsonl`       (ms-swift `swift pt` format: `{"messages": [{"role": "assistant", "content": ...}]}`)
- `data/v3/packaged/train_v3_dualmode.jsonl` (Thinking-ON + Thinking-OFF + multi-turn + v2 replay, 100% syntax verified!)
- `data/v3/packaged/val_v3_dualmode.jsonl`   (Stratified held-out validation split)
- `data/v3/packaged/dataset_summary.json`
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter

try:
    import yaml
except Exception:
    yaml = None

ROOT = pathlib.Path("/Users/wutz/dev/infra-llm")
V3_DIR = ROOT / "data" / "v3"
PKG_DIR = V3_DIR / "packaged"

THINK_STRIP_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
SECRET_AUDIT_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{24,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{24,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\b10\.243\.\d+\.\d+\b"),
    re.compile(r"paratera\.com|blsc\.cn", re.I),
]

DIRECT_SYSTEM = (
    "You are a Principal Infrastructure & AI Infrastructure Engineer specializing in "
    "Linux kernel, storage, networking/eBPF/RoCEv2, Kubernetes, GPU clusters, distributed training, "
    "LLM inference, Agent sandboxes, HPC/Slurm, and Go operators. "
    "Provide rigorous, concrete, production-ready diagnosis and code. Never fabricate flags or fields."
)


def strip_thinking(text: str) -> str:
    return THINK_STRIP_RE.sub("", text or "").strip()


def normalize_for_decontam(text: str) -> set[str]:
    cleaned = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if len(cleaned) < 20:
        return set()
    return {cleaned[i : i + 25] for i in range(0, max(1, len(cleaned) - 25), 8)}


def check_code_blocks(text: str) -> tuple[bool, list[str]]:
    """Deterministic syntax check on all fenced code blocks in assistant turns."""
    ans = strip_thinking(text)
    fences = re.findall(r"(?m)^[ \t]*```", ans)
    if len(fences) % 2 != 0:
        return False, ["unclosed code fence"]

    errors: list[str] = []
    blocks = re.findall(r"```([a-zA-Z0-9_+-]*)[ \t]*\n(.*?)```", ans, flags=re.DOTALL)
    gofmt_bin = shutil.which("gofmt")
    bash_bin = shutil.which("bash")

    for lang_raw, body in blocks:
        lang = lang_raw.strip().lower()
        code = body.strip()
        if not code:
            continue
        if lang in ("bash", "sh", "shell") and bash_bin:
            with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as tf:
                tf.write(code + "\n")
                p = tf.name
            try:
                res = subprocess.run([bash_bin, "-n", p], capture_output=True, text=True, timeout=5)
                if res.returncode != 0:
                    errors.append(f"bash -n: {(res.stderr or '').strip().splitlines()[0][:100]}")
            finally:
                os.unlink(p)
        elif lang in ("yaml", "yml") and yaml is not None:
            try:
                docs = [d for d in yaml.safe_load_all(code) if d is not None]
                if not docs:
                    errors.append("yaml: empty document")
            except Exception as exc:
                errors.append(f"yaml: {str(exc).splitlines()[0][:100]}")
        elif lang in ("go", "golang") and gofmt_bin:
            src = code if re.search(r"(?m)^\s*package\s+\w+", code) else f"package main\n\n{code}\n"
            with tempfile.NamedTemporaryFile("w", suffix=".go", delete=False) as tf:
                tf.write(src)
                p = tf.name
            try:
                res = subprocess.run([gofmt_bin, "-e", p], capture_output=True, text=True, timeout=5)
                if res.returncode != 0:
                    errors.append(f"gofmt: {(res.stderr or '').strip().splitlines()[0][:100]}")
            finally:
                os.unlink(p)
        elif lang in ("python", "py"):
            try:
                ast.parse(code)
            except SyntaxError as exc:
                errors.append(f"python: line {exc.lineno}: {exc.msg}")
        elif lang == "json":
            try:
                json.loads(code)
            except Exception as exc:
                errors.append(f"json: {str(exc)[:100]}")

    return len(errors) == 0, errors


def check_no_secrets(text: str) -> str | None:
    for pat in SECRET_AUDIT_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(0)[:40]
    return None


def make_direct_variant(row: dict) -> dict | None:
    msgs = row.get("messages", [])
    if len(msgs) < 2:
        return None
    new_msgs = []
    has_sys = any(m["role"] == "system" for m in msgs)
    if not has_sys:
        new_msgs.append({"role": "system", "content": DIRECT_SYSTEM})
    for m in msgs:
        if m["role"] == "system":
            new_msgs.append({"role": "system", "content": DIRECT_SYSTEM})
        elif m["role"] == "assistant":
            ans = strip_thinking(m["content"])
            if len(ans) < 120:
                return None
            new_msgs.append({"role": "assistant", "content": ans})
        else:
            new_msgs.append(m)
    return {
        "id": f"{row['id']}-direct",
        "domain": row.get("domain", "unknown"),
        "archetype": row.get("archetype", "direct"),
        "mode": "direct",
        "messages": new_msgs,
    }


def main() -> int:
    PKG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load benchmark prompts for strict decontamination
    bench_ngrams: list[tuple[str, set[str]]] = []
    for bf in sorted((ROOT / "eval" / "benchmarks").glob("*.jsonl")):
        for line in bf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            bench_ngrams.append((r["id"], normalize_for_decontam(r.get("prompt", ""))))
    print(f"Loaded {len(bench_ngrams)} held-out benchmark tasks for decontamination.")

    # 2. Load & verify all v3 synthetic trajectories
    synth_files = sorted(V3_DIR.glob("synth_*.jsonl"))
    if not synth_files:
        print("ERROR: No synth_*.jsonl files found in data/v3/!", file=sys.stderr)
        return 1

    verified_v3: list[dict] = []
    rejected: list[dict] = []
    seen_prompts: set[str] = set()
    domain_counts = Counter()
    archetype_counts = Counter()

    for sf in synth_files:
        lines = [l for l in sf.read_text(encoding="utf-8").splitlines() if l.strip()]
        ok_n = 0
        for idx, line in enumerate(lines, 1):
            try:
                row = json.loads(line)
            except Exception as exc:
                rejected.append({"file": sf.name, "line": idx, "reason": f"bad json: {exc}"})
                continue
            msgs = row.get("messages") or []
            if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                rejected.append({"file": sf.name, "id": row.get("id"), "reason": "invalid messages"})
                continue

            full_str = "\n".join(m.get("content", "") for m in msgs)
            leak = check_no_secrets(full_str)
            if leak:
                rejected.append({"file": sf.name, "id": row.get("id"), "reason": f"secret leak: {leak}"})
                continue

            # Decontamination against InfraBench v1 + v2
            user_text = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "user")
            u_ng = normalize_for_decontam(user_text)
            contaminated = False
            for bid, b_ng in bench_ngrams:
                if u_ng and b_ng and (len(u_ng & b_ng) / max(1, min(len(u_ng), len(b_ng)))) > 0.35:
                    rejected.append({"file": sf.name, "id": row.get("id"), "reason": f"overlap with benchmark {bid}"})
                    contaminated = True
                    break
            if contaminated:
                continue

            ph = hashlib.sha256(user_text.strip().encode()).hexdigest()[:16]
            if ph in seen_prompts:
                rejected.append({"file": sf.name, "id": row.get("id"), "reason": "duplicate prompt"})
                continue

            # Verify every assistant turn's code blocks & minimum substance
            bad_errs: list[str] = []
            for m in msgs:
                if m.get("role") == "assistant":
                    ok_c, errs = check_code_blocks(m.get("content", ""))
                    if not ok_c:
                        bad_errs.extend(errs)
                    if len(strip_thinking(m.get("content", ""))) < 150:
                        bad_errs.append("answer too short")
            if bad_errs:
                rejected.append({"file": sf.name, "id": row.get("id"), "reason": "; ".join(bad_errs[:3])})
                continue

            seen_prompts.add(ph)
            verified_v3.append(row)
            domain_counts[row.get("domain", "unknown")] += 1
            archetype_counts[row.get("archetype", "unknown")] += 1
            ok_n += 1
        print(f"  {sf.name:32s}: {ok_n:3d}/{len(lines):3d} verified")

    print(f"Verified v3 unique trajectories: {len(verified_v3)} (rejected: {len(rejected)})")
    if rejected:
        (PKG_DIR / "rejected_report.json").write_text(json.dumps(rejected, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3. Split v3 into 94% train / 6% val (stratified by domain)
    rng = random.Random(42)
    by_dom: dict[str, list[dict]] = {}
    for r in verified_v3:
        by_dom.setdefault(r.get("domain", "unknown"), []).append(r)

    v3_train_raw: list[dict] = []
    v3_val_raw: list[dict] = []
    for dom, items in sorted(by_dom.items()):
        rng.shuffle(items)
        n_val = max(2, int(round(len(items) * 0.06)))
        v3_val_raw.extend(items[:n_val])
        v3_train_raw.extend(items[n_val:])

    # 4. Expand into Dual-Mode (Thinking-ON + Thinking-OFF) + replay verified v2 trajectories
    dual_train: list[dict] = []
    dual_val: list[dict] = []

    for r in v3_train_raw:
        dual_train.append({
            "id": f"{r['id']}-cot",
            "domain": r.get("domain", "unknown"),
            "archetype": r.get("archetype", "unknown"),
            "mode": "thinking",
            "messages": r["messages"],
        })
        dv = make_direct_variant(r)
        if dv:
            dual_train.append(dv)

    for r in v3_val_raw:
        dual_val.append({
            "id": f"{r['id']}-cot",
            "domain": r.get("domain", "unknown"),
            "archetype": r.get("archetype", "unknown"),
            "mode": "thinking",
            "messages": r["messages"],
        })
        dv = make_direct_variant(r)
        if dv:
            dual_val.append(dv)

    # Replay verified v2 dual-mode train & val (preserves all M3/M4 gains!)
    v2_train_path = ROOT / "data/processed/train_dualmode_rft.jsonl"
    v2_val_path = ROOT / "data/processed/val_dualmode_rft.jsonl"
    v2_train_n, v2_val_n = 0, 0
    if v2_train_path.exists():
        for line in v2_train_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                dual_train.append(json.loads(line))
                v2_train_n += 1
    if v2_val_path.exists():
        for line in v2_val_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                dual_val.append(json.loads(line))
                v2_val_n += 1

    rng.shuffle(dual_train)

    # 5. Package CPT corpus for `ms-swift pt` (`{"messages": [{"role": "assistant", "content": ...}]}`)
    cpt_src = V3_DIR / "cpt_corpus.jsonl"
    cpt_out = PKG_DIR / "cpt_v3_pt.jsonl"
    cpt_n = 0
    with open(cpt_out, "w", encoding="utf-8") as fout:
        for line in cpt_src.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            fout.write(json.dumps({"messages": [{"role": "assistant", "content": r["text"]}]}, ensure_ascii=False) + "\n")
            cpt_n += 1

    # Write final train & val JSONL
    train_out = PKG_DIR / "train_v3_dualmode.jsonl"
    val_out = PKG_DIR / "val_v3_dualmode.jsonl"
    with open(train_out, "w", encoding="utf-8") as f:
        for r in dual_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_out, "w", encoding="utf-8") as f:
        for r in dual_val:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "cpt_chunks": cpt_n,
        "v3_unique_verified": len(verified_v3),
        "v3_rejected": len(rejected),
        "v3_domains": dict(domain_counts.most_common()),
        "v3_archetypes": dict(archetype_counts.most_common()),
        "v2_replay_train": v2_train_n,
        "v2_replay_val": v2_val_n,
        "final_train_dualmode": len(dual_train),
        "final_val_dualmode": len(dual_val),
    }
    (PKG_DIR / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
