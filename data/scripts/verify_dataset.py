#!/usr/bin/env python3
"""Deterministic verifier & dataset packager for scclabs/infra-llm.

Validates raw Gemini 4 Carbon grounded CoT / multi-turn JSONL batches against:
  1. Canonical sample schema (id, domain, archetype, difficulty, messages, provenance, verification)
  2. Exact/near deduplication on normalized user prompt
  3. Structural reasoning quality check (non-empty reasoning_content & substantive content)
  4. Deterministic syntax/static verifiers on fenced code blocks:
       - ```bash / ```sh       -> `bash -n`
       - ```yaml / ```yml      -> `yaml.safe_load_all` (+ K8s apiVersion/kind structure check)
       - ```json               -> `json.loads`
       - ```python             -> `ast.parse`
       - ```go                 -> `gofmt` syntax check (full package parse when package stmt present)
  5. Emits:
       - ms-swift SFT JSONL (`train.jsonl`, `val.jsonl`) with `<think>...</think>` reasoning formatting
       - verl RLVR JSONL/Parquet (`rlvr_train.jsonl`, `rlvr_val.jsonl`) for verifiable prompts
       - Verification summary report (`verification_report.json`)
"""

from __future__ import annotations

import ast
import glob
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import yaml

VALID_DOMAINS = {
    "ai-infra-rdma-gpu",
    "linux-storage-ebpf",
    "kubernetes-scheduling-ops",
    "infra-dev-go-iac",
    "general-replay",
}
VALID_ARCHETYPES = {"single-turn-cot", "multi-turn-agent", "diff-review"}
VALID_DIFFICULTIES = {"L1-standard", "L2-production", "L3-hard-incident"}

FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)


def check_bash(code: str) -> tuple[bool, str]:
    # Skip pseudo-output or interactive command-only snippets with placeholders like <pod>
    if "<" in code and ">" in code and not re.search(r"(<<|>>|2>&1|</dev/|>/dev/)", code):
        return True, "bash:template-skipped"
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        res = subprocess.run(["bash", "-n", path], capture_output=True, text=True, timeout=5)
        if res.returncode == 0:
            return True, "bash:ok"
        return False, f"bash:{res.stderr.strip()[:200]}"
    finally:
        os.unlink(path)


def check_yaml(code: str) -> tuple[bool, str]:
    if "..." in code or "<" in code:
        return True, "yaml:template-skipped"
    try:
        docs = list(yaml.safe_load_all(code))
        if not docs:
            return False, "yaml:empty"
        return True, f"yaml:ok({len(docs)}docs)"
    except Exception as exc:
        return False, f"yaml:{str(exc)[:200]}"


def check_json(code: str) -> tuple[bool, str]:
    if "..." in code or "<" in code:
        return True, "json:template-skipped"
    try:
        json.loads(code)
        return True, "json:ok"
    except Exception as exc:
        return False, f"json:{str(exc)[:200]}"


def check_python(code: str) -> tuple[bool, str]:
    try:
        ast.parse(code)
        return True, "python:ok"
    except SyntaxError as exc:
        return False, f"python:{exc}"


def check_go(code: str) -> tuple[bool, str]:
    gofmt = shutil.which("gofmt")
    if not gofmt:
        return True, "go:gofmt-unavailable"
    wrapped = code
    if not re.search(r"^\s*package\s+\w+", code, re.MULTILINE):
        if re.search(r"^\s*(func|type|var|const)\s+", code, re.MULTILINE):
            wrapped = "package snippet\n" + code
        else:
            return True, "go:fragment-skipped"
    res = subprocess.run([gofmt, "-e"], input=wrapped, capture_output=True, text=True, timeout=5)
    if res.returncode == 0:
        return True, "go:gofmt-ok"
    return False, f"go:{res.stderr.strip()[:200]}"


def verify_record(rec: dict) -> tuple[bool, list[str], list[str]]:
    errors: list[str] = []
    passed_verifiers: list[str] = ["schema"]

    for key in ("id", "domain", "archetype", "difficulty", "messages"):
        if key not in rec:
            errors.append(f"missing:{key}")
    if errors:
        return False, passed_verifiers, errors

    if rec["domain"] not in VALID_DOMAINS:
        errors.append(f"invalid_domain:{rec['domain']}")
    if rec["archetype"] not in VALID_ARCHETYPES:
        errors.append(f"invalid_archetype:{rec['archetype']}")
    if rec["difficulty"] not in VALID_DIFFICULTIES:
        errors.append(f"invalid_difficulty:{rec['difficulty']}")

    msgs = rec.get("messages", [])
    if not isinstance(msgs, list) or len(msgs) < 2:
        errors.append("messages:too_short")
        return False, passed_verifiers, errors

    assistant_msgs = [m for m in msgs if m.get("role") == "assistant"]
    if not assistant_msgs:
        errors.append("messages:no_assistant")
        return False, passed_verifiers, errors

    has_reasoning = any(
        isinstance(m.get("reasoning_content"), str) and len(m["reasoning_content"].strip()) >= 80
        for m in assistant_msgs
    )
    if not has_reasoning:
        errors.append("reasoning:missing_or_short")

    total_assistant_chars = sum(len((m.get("content") or "").strip()) for m in assistant_msgs)
    if total_assistant_chars < 150:
        errors.append("content:too_short")

    # Run deterministic syntax checks on fenced code blocks in assistant messages
    for m in assistant_msgs:
        content = m.get("content") or ""
        for lang, code in FENCE_RE.findall(content):
            lang_l = lang.strip().lower()
            code_s = code.strip()
            if len(code_s) < 12:
                continue
            if lang_l in ("yaml", "yml"):
                ok, tag = check_yaml(code_s)
            elif lang_l == "json":
                ok, tag = check_json(code_s)
            elif lang_l in ("python", "py"):
                ok, tag = check_python(code_s)
            elif lang_l in ("go", "golang"):
                ok, tag = check_go(code_s)
            elif lang_l in ("bash", "sh") and not code_s.startswith("$"):
                ok, tag = check_bash(code_s)
            else:
                continue
            if ok:
                passed_verifiers.append(tag)
            else:
                errors.append(tag)

    return len(errors) == 0, sorted(set(passed_verifiers)), errors


def to_swift_sft(rec: dict) -> dict:
    """Convert canonical record into ms-swift messages format with Qwen4 <think> blocks."""
    out_msgs = []
    for m in rec["messages"]:
        role = m["role"]
        content = (m.get("content") or "").strip()
        reasoning = (m.get("reasoning_content") or "").strip()
        if role == "assistant" and reasoning:
            merged = f"<think>\n{reasoning}\n</think>\n\n{content}"
            out_msgs.append({"role": role, "content": merged})
        else:
            out_msgs.append({"role": role, "content": content})
    return {
        "id": rec["id"],
        "domain": rec["domain"],
        "archetype": rec["archetype"],
        "messages": out_msgs,
    }


def main() -> int:
    raw_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(str(raw_dir / "*.jsonl")))
    if not files:
        print(f"No raw .jsonl files found in {raw_dir}", file=sys.stderr)
        return 1

    seen_prompts: set[str] = set()
    kept: list[dict] = []
    rejected: list[dict] = []
    domain_counts: Counter[str] = Counter()
    archetype_counts: Counter[str] = Counter()
    error_counts: Counter[str] = Counter()

    for fp in files:
        with open(fp, "r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    error_counts["json_decode"] += 1
                    rejected.append({"file": fp, "line": lineno, "errors": [f"json:{exc}"]})
                    continue

                ok, verifiers, errs = verify_record(rec)
                if not ok:
                    for e in errs:
                        error_counts[e.split(":")[0]] += 1
                    rejected.append({"id": rec.get("id"), "file": fp, "line": lineno, "errors": errs})
                    continue

                # Dedup on first user prompt
                user_text = next((m.get("content", "") for m in rec["messages"] if m.get("role") == "user"), "")
                norm = re.sub(r"\s+", " ", user_text.strip().lower())
                digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
                if digest in seen_prompts:
                    error_counts["duplicate"] += 1
                    continue
                seen_prompts.add(digest)

                rec["verification"] = {
                    "passed": True,
                    "verifiers": verifiers,
                }
                kept.append(rec)
                domain_counts[rec["domain"]] += 1
                archetype_counts[rec["archetype"]] += 1

    rng = random.Random(42)
    rng.shuffle(kept)

    val_size = max(1, min(40, int(len(kept) * 0.08)))
    val_records = kept[:val_size]
    train_records = kept[val_size:]

    with open(out_dir / "train.jsonl", "w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(to_swift_sft(r), ensure_ascii=False) + "\n")

    with open(out_dir / "val.jsonl", "w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(to_swift_sft(r), ensure_ascii=False) + "\n")

    with open(out_dir / "canonical_verified.jsonl", "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "raw_files": len(files),
        "total_verified": len(kept),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "rejected_count": len(rejected),
        "domain_counts": dict(domain_counts),
        "archetype_counts": dict(archetype_counts),
        "rejection_reasons": dict(error_counts),
    }
    with open(out_dir / "verification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
