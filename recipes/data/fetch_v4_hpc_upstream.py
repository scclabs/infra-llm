#!/usr/bin/env python3
"""Fetch upstream HPC & Core-Infrastructure docs, releases, and resolved Bugfix PRs/Issues
via authenticated `gh` CLI (5,000 req/hr) to build the deep parametric CPT corpus for Infra-LLM v4.

Outputs:
  - data/v4/upstream_hpc_docs.jsonl     (official upstream Markdown/RST/man docs from HPC & AI Infra repos)
  - data/v4/upstream_hpc_issues.jsonl   (high-signal resolved Bugfix PRs/Issues across HPC & Infra repos)
"""

from __future__ import annotations

import base64
import concurrent.futures
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/wutz/dev/infra-llm")
OUT_DIR = ROOT / "data/v4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Official upstream documentation paths to pull cleanly from GitHub repos
DOC_REPOS: list[tuple[str, str, list[str], int]] = [
    # (repo, domain, path_prefixes, max_files)
    ("nebius/soperator", "hpc", ["docs/", "README.md"], 45),
    ("NVIDIA/pyxis", "hpc", ["README.md"], 5),
    ("NVIDIA/enroot", "hpc", ["doc/", "README.md"], 25),
    ("openucx/ucx", "hpc", ["docs/source/", "README.md"], 35),
    ("open-mpi/ompi", "hpc", ["docs/"], 55),
    ("openpmix/openpmix", "hpc", ["docs/"], 35),
    ("apptainer/apptainer", "hpc", ["README.md", "INSTALL.md", "CHANGELOG.md"], 5),
    ("hpc/ior", "hpc", ["README.md", "doc/"], 15),
    ("TACC/Lmod", "hpc", ["docs/source/"], 30),
    ("SchedMD/slurm", "hpc", ["doc/man/man5/", "doc/man/man1/", "doc/html/"], 45),
    ("spack/spack", "hpc", ["lib/spack/docs/"], 40),
    ("deepseek-ai/3FS", "storage", ["docs/", "README.md"], 25),
    ("rook/rook", "storage", ["Documentation/Storage-Configuration/", "Documentation/Troubleshooting/"], 35),
    ("kubernetes-sigs/kueue", "ai_infra", ["site/content/en/docs/concepts/", "site/content/en/docs/tasks/"], 40),
    ("volcano-sh/volcano", "ai_infra", ["docs/design/", "docs/user-guide/"], 30),
    ("kubernetes-sigs/gateway-api-inference-extension", "inference", ["site-src/"], 30),
    ("llm-d/llm-d", "inference", ["docs/", "guides/", "README.md"], 30),
    ("sgl-project/sglang", "inference", ["docs/backend/", "docs/references/"], 30),
    ("vllm-project/vllm", "inference", ["docs/serving/", "docs/configuration/", "docs/features/"], 30),
    ("containerd/nri", "agent_infra", ["README.md", "docs/"], 15),
    ("kagent-dev/kagent", "agent_infra", ["README.md", "docs/"], 20),
    ("kubernetes-sigs/agent-sandbox", "agent_infra", ["docs/", "README.md", "site/"], 25),
    ("kubernetes-sigs/jobset", "training", ["site/content/en/docs/", "README.md"], 20),
    ("NVIDIA/nccl", "training", ["README.md"], 5),
    ("volcengine/verl", "training", ["docs/"], 30),
    ("kubevirt/kubevirt", "hpc", ["docs/"], 25),
]

# 2. High-signal closed/merged Bugfix PRs & Issues (heavy HPC + weak bare-weight domains)
ISSUE_REPOS: list[tuple[str, str, str, int]] = [
    ("SchedMD/slurm", "hpc", "is:issue is:closed", 25),
    ("nebius/soperator", "hpc", "is:pr is:merged", 35),
    ("NVIDIA/pyxis", "hpc", "is:issue is:closed", 25),
    ("NVIDIA/enroot", "hpc", "is:issue is:closed", 25),
    ("open-mpi/ompi", "hpc", "is:issue is:closed label:bug", 30),
    ("pmodels/mpich", "hpc", "is:issue is:closed", 25),
    ("openucx/ucx", "hpc", "is:issue is:closed label:Bug", 30),
    ("openpmix/openpmix", "hpc", "is:issue is:closed", 25),
    ("ofiwg/libfabric", "hpc", "is:issue is:closed", 25),
    ("apptainer/apptainer", "hpc", "is:issue is:closed", 25),
    ("spack/spack", "hpc", "is:issue is:closed label:bug", 25),
    ("hpc/ior", "hpc", "is:issue is:closed", 15),
    ("linux-rdma/rdma-core", "network", "is:pr is:merged", 25),
    ("ceph/ceph", "storage", "is:pr is:merged label:bug", 25),
    ("rook/rook", "storage", "is:issue is:closed label:bug", 25),
    ("deepseek-ai/3FS", "storage", "is:issue is:closed", 25),
    ("volcano-sh/volcano", "ai_infra", "is:issue is:closed kind/bug", 25),
    ("kubernetes-sigs/kueue", "ai_infra", "is:pr is:merged label:kind/bug", 25),
    ("kubernetes-sigs/gateway-api-inference-extension", "inference", "is:pr is:merged", 25),
    ("llm-d/llm-d", "inference", "is:pr is:merged", 20),
    ("kubernetes-sigs/agent-sandbox", "agent_infra", "is:pr is:merged", 25),
    ("containerd/nri", "agent_infra", "is:pr is:merged", 20),
    ("kagent-dev/kagent", "agent_infra", "is:pr is:merged", 20),
    ("kubevirt/kubevirt", "hpc", "is:pr is:merged label:kind/bug", 20),
    ("volcengine/verl", "training", "is:pr is:merged", 25),
]

GOOD_EXTS = (".md", ".rst", ".txt", ".5", ".1", ".8", ".shtml")


def gh_api(endpoint: str) -> dict | list | None:
    try:
        out = subprocess.check_output(
            ["gh", "api", endpoint],
            stderr=subprocess.DEVNULL,
            timeout=20,
        )
        return json.loads(out.decode("utf-8", errors="replace"))
    except Exception:
        return None


def strip_html_tags(s: str) -> str:
    s = re.sub(r"<script.*?</script>|<style.*?</style>", " ", s, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def fetch_docs_for_repo(spec: tuple[str, str, list[str], int]) -> list[dict]:
    repo, domain, prefixes, max_files = spec
    meta = gh_api(f"repos/{repo}")
    if not isinstance(meta, dict):
        return []
    branch = meta.get("default_branch") or "main"
    tree = gh_api(f"repos/{repo}/git/trees/{branch}?recursive=1")
    if not isinstance(tree, dict) or "tree" not in tree:
        return []

    candidates: list[str] = []
    for node in tree["tree"]:
        if node.get("type") != "blob":
            continue
        p = node.get("path") or ""
        sz = int(node.get("size") or 0)
        if sz < 450 or sz > 180_000:
            continue
        if not any(p.startswith(pref) or p == pref for pref in prefixes):
            continue
        if not p.lower().endswith(GOOD_EXTS):
            continue
        if any(skip in p.lower() for skip in ("changelog", "release_notes", "i18n/", "zh-cn/", "ja/", "ko/", "test", "vendor/", "node_modules/")):
            if p != "CHANGELOG.md":
                continue
        candidates.append(p)

    # Prefer rich conceptual/config/reference docs (medium-to-large files)
    candidates = candidates[:max_files]
    docs: list[dict] = []
    for path in candidates:
        blob = gh_api(f"repos/{repo}/contents/{path}?ref={branch}")
        if not isinstance(blob, dict) or blob.get("encoding") != "base64":
            continue
        try:
            text = base64.b64decode(blob["content"]).decode("utf-8", errors="ignore")
        except Exception:
            continue
        if path.lower().endswith(".shtml"):
            text = strip_html_tags(text)
        text = text.strip()
        if len(text) < 400:
            continue
        docs.append(
            {
                "repo": repo,
                "domain": domain,
                "path": path,
                "source": f"upstream-docs/{repo}",
                "content": text,
            }
        )
    print(f"[docs] {repo:48s} ({domain:11s}): {len(docs):2d}/{len(candidates):2d} docs", flush=True)
    return docs


def fetch_issues_for_repo(spec: tuple[str, str, str, int]) -> list[dict]:
    repo, domain, qual, per_page = spec
    import urllib.parse

    q = urllib.parse.quote(f"repo:{repo} {qual}")
    data = gh_api(f"search/issues?q={q}&sort=comments&order=desc&per_page={per_page}")
    if not isinstance(data, dict):
        return []
    rows: list[dict] = []
    for item in data.get("items") or []:
        body = (item.get("body") or "").strip()
        title = (item.get("title") or "").strip()
        if len(body) < 200 or not title:
            continue
        num = item.get("number")
        kind = "PR" if "pull_request" in item else "Issue"
        labels = [l.get("name", "") for l in (item.get("labels") or []) if isinstance(l, dict)]
        # Truncate overly long logs while preserving root cause & fix discussion
        body_clean = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL).strip()[:4500]
        rows.append(
            {
                "repo": repo,
                "domain": domain,
                "number": num,
                "kind": kind,
                "title": title,
                "labels": labels[:6],
                "url": item.get("html_url", ""),
                "body": body_clean,
            }
        )
    print(f"[issues] {repo:46s} ({domain:11s}): {len(rows):2d} items", flush=True)
    return rows


def main() -> int:
    all_docs: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(fetch_docs_for_repo, DOC_REPOS):
            all_docs.extend(res)

    docs_out = OUT_DIR / "upstream_hpc_docs.jsonl"
    with open(docs_out, "w", encoding="utf-8") as f:
        for d in all_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"Wrote {len(all_docs)} upstream docs -> {docs_out} ({docs_out.stat().st_size // 1024} KiB)", flush=True)

    all_issues: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(fetch_issues_for_repo, ISSUE_REPOS):
            all_issues.extend(res)

    issues_out = OUT_DIR / "upstream_hpc_issues.jsonl"
    with open(issues_out, "w", encoding="utf-8") as f:
        for r in all_issues:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(all_issues)} upstream issues/PRs -> {issues_out} ({issues_out.stat().st_size // 1024} KiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
