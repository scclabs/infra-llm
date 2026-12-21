#!/usr/bin/env python3
"""Fetch high-signal resolved upstream Bugfix PRs & Issues from canonical Infra/AI-Infra repos.

Captures real symptom -> root cause -> fix causal chains via `gh api` (sanitized, Apache/MIT/GPL open repos).
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

OUT_FILE = pathlib.Path("/Users/wutz/dev/infra-llm/data/v3/upstream_bugfixes.jsonl")

REPOS = [
    ("kubernetes-sigs/kueue", "is:pr is:merged label:kind/bug sort:reactions-+1-desc", 25),
    ("kubernetes-sigs/jobset", "is:pr is:merged sort:reactions-+1-desc", 20),
    ("kubernetes-sigs/gateway-api-inference-extension", "is:pr is:merged sort:updated-desc", 25),
    ("cilium/cilium", "is:pr is:merged label:kind/bug sort:reactions-+1-desc", 25),
    ("vllm-project/vllm", "is:pr is:merged label:bug sort:reactions-+1-desc", 25),
    ("sgl-project/sglang", "is:pr is:merged label:bug sort:reactions-+1-desc", 20),
    ("NVIDIA/nccl", "is:issue is:closed sort:reactions-+1-desc", 20),
    ("NVIDIA/gpu-operator", "is:pr is:merged sort:reactions-+1-desc", 20),
    ("linux-rdma/rdma-core", "is:pr is:merged sort:reactions-+1-desc", 20),
    ("openucx/ucx", "is:pr is:merged sort:reactions-+1-desc", 20),
    ("nebius/soperator", "is:pr is:merged sort:updated-desc", 25),
    ("kagent-dev/kagent", "is:pr is:merged sort:updated-desc", 20),
    ("kubernetes/kubernetes", "is:pr is:merged label:sig/node label:kind/bug sort:reactions-+1-desc", 20),
    ("kubernetes/kubernetes", "is:pr is:merged label:sig/network label:kind/bug sort:reactions-+1-desc", 20),
    ("kubernetes/kubernetes", "is:pr is:merged label:sig/storage label:kind/bug sort:reactions-+1-desc", 20),
    ("kubernetes/kubernetes", "is:pr is:merged label:sig/scheduling label:kind/bug sort:reactions-+1-desc", 20),
]


def gh_search(repo: str, q: str, limit: int) -> list[dict]:
    full_q = f"repo:{repo} {q}"
    cmd = [
        "gh", "api", "-X", "GET", "search/issues",
        "-f", f"q={full_q}",
        "-f", f"per_page={limit}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        print(f"[WARN] {repo}: {res.stderr.strip()[:160]}", file=sys.stderr)
        return []
    data = json.loads(res.stdout)
    return data.get("items", [])


def main() -> int:
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for repo, q, limit in REPOS:
        items = gh_search(repo, q, limit)
        kept = 0
        for it in items:
            title = (it.get("title") or "").strip()
            body = (it.get("body") or "").strip()
            if len(body) < 180:
                continue
            # Trim boilerplate HTML comments & long logs
            import re
            body = re.sub(r"<!--[\s\S]*?-->", "", body).strip()
            if len(body) < 150:
                continue
            body = body[:3600]
            labels = [l.get("name", "") for l in (it.get("labels") or [])]
            text = (
                f"# Upstream Resolved Engineering Case ({repo} #{it['number']}): {title}\n"
                f"Labels: {', '.join(labels[:8])}\n"
                f"URL: {it.get('html_url', '')}\n\n"
                f"## Problem Statement, Root Cause & Fix Summary\n\n{body}\n"
            )
            rows.append({
                "repo": repo,
                "number": it["number"],
                "title": title,
                "text": text,
            })
            kept += 1
        print(f"Fetched {kept:2d}/{len(items):2d} high-signal cases from {repo}", flush=True)

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Total upstream bugfix cases saved: {len(rows)} -> {OUT_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
