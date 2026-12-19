#!/usr/bin/env python3
"""Deterministic RLVR reward function for Infrastructure & AI Infra GRPO training.

Compatible with `verl` custom reward manager and standalone GRPO trainers.
Scores each rollout in [0.0, 1.0]:
  - Format bonus (0.10): valid `<think>...</think>` reasoning trace followed by substantive answer
  - Executable syntax verification (0.35 when exec_check present): `gofmt`, `yaml.safe_load_all`, `bash -n`
  - Technical checklist assertions (0.55 when exec_check present, else 0.90): domain root-cause & param match
  - Anti-pattern / hallucination penalty (-0.25 per match)
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile

import yaml

FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
THINK_RE = re.compile(r"<think>(.*?)</think>(.*)", re.DOTALL)


def _check_exec(kind: str, content: str) -> bool:
    blocks = FENCE_RE.findall(content)
    if kind == "yaml_valid":
        yml_blocks = [c.strip() for l, c in blocks if l.lower() in ("yaml", "yml")]
        if not yml_blocks:
            return False
        try:
            return all(bool(list(yaml.safe_load_all(b))) for b in yml_blocks)
        except Exception:
            return False
    if kind == "go_syntax":
        go_blocks = [c.strip() for l, c in blocks if l.lower() in ("go", "golang")]
        if not go_blocks:
            return False
        gofmt = shutil.which("gofmt")
        if not gofmt:
            return all("func " in b or "type " in b for b in go_blocks)
        for b in go_blocks:
            wrapped = b if re.search(r"^\s*package\s+\w+", b, re.MULTILINE) else "package snippet\n" + b
            res = subprocess.run([gofmt, "-e"], input=wrapped, capture_output=True, text=True, timeout=5)
            if res.returncode != 0:
                return False
        return True
    if kind == "bash_syntax":
        sh_blocks = [c.strip() for l, c in blocks if l.lower() in ("bash", "sh")]
        if not sh_blocks:
            return False
        for b in sh_blocks:
            with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as f:
                f.write(b)
                p = f.name
            try:
                res = subprocess.run(["bash", "-n", p], capture_output=True, text=True, timeout=5)
                if res.returncode != 0:
                    return False
            finally:
                os.unlink(p)
        return True
    return True


def compute_score(data_source: str, solution_str: str, ground_truth: dict, extra_info=None) -> float:
    """verl-compatible deterministic RLVR reward scorer."""
    m = THINK_RE.search(solution_str or "")
    if m and len(m.group(1).strip()) >= 80 and len(m.group(2).strip()) >= 100:
        format_bonus = 0.10
        reasoning = m.group(1)
        answer = m.group(2)
    else:
        format_bonus = 0.0
        reasoning = ""
        answer = solution_str or ""

    answer_lower = answer.lower()
    full_lower = (reasoning + "\n" + answer).lower()

    checklist = ground_truth.get("checklist", [])
    hits = 0
    for item in checklist:
        scope = full_lower if item.get("allow_in_reasoning", False) else answer_lower
        if any(re.search(pat, scope, re.IGNORECASE) for pat in item.get("any_of", [])):
            hits += 1
    checklist_score = hits / len(checklist) if checklist else 1.0

    penalties = sum(
        1 for anti in ground_truth.get("forbidden", []) if re.search(anti, answer_lower, re.IGNORECASE)
    )
    penalty_factor = max(0.0, 1.0 - 0.25 * penalties)

    exec_check = ground_truth.get("exec_check")
    if exec_check:
        exec_ok = 1.0 if _check_exec(exec_check, answer) else 0.0
        raw = format_bonus + 0.35 * exec_ok + 0.55 * checklist_score
    else:
        raw = format_bonus + 0.90 * checklist_score

    return round(min(1.0, max(0.0, raw * penalty_factor)), 4)
