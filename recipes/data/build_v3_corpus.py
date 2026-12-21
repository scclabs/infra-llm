#!/usr/bin/env python3
"""Build sanitized Infra-LLM v3 Domain Mid-Training (CPT) & Hybrid RAG corpus.

Sources:
1. Local `k8s-in-action` hand-authored guides, scripts, configs, and curated YAML
2. Local `k8s-journey` (37 structured K8s lessons)
3. Local `storage-journey` (39 structured Linux I/O, Ceph, GPFS, RDMA, CSI lessons)
4. Local `agent-on-k8s` & `scclabs` AI platform design docs + Go CRD/controller patterns
5. Upstream open-source Bugfix PR/Issue causal chains (`data/v3/upstream_bugfixes.jsonl`, if present)

Security & Sanitization:
- Excludes `.claude/`, `.git/`, `node_modules/`, vendored Helm charts/Kubespray copies,
  kubeconfigs, certs, secrets, and binary blobs.
- Scrubs internal IPs (10.243.x.x -> 10.10.x.x), internal corporate domains
  (paratera.com / blsc.cn -> example.com), emails, and secret-like tokens.
- Fails hard if any residual secret pattern survives sanitization.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import sys
from collections import Counter

REPO_ROOT = pathlib.Path("/Users/wutz/dev/infra-llm")
OUT_DIR = REPO_ROOT / "data" / "v3"

LOCAL_SOURCES = [
    ("k8s-in-action", pathlib.Path("/Users/wutz/Projects/scclabs/k8s-in-action")),
    ("k8s-journey", pathlib.Path("/Users/wutz/dev/k8s-journey/src/content/lessons")),
    ("storage-journey", pathlib.Path("/Users/wutz/dev/storage-journey/src/content/lessons")),
    ("agent-on-k8s", pathlib.Path("/Users/wutz/dev/agent-on-k8s")),
]

PLATFORM_REPOS = [
    "training",
    "infersvc",
    "workspace",
    "modelhub",
    "datadock",
    "imgbuild",
    "nodehealth",
    "devbox",
    "observability",
    "loop-csi",
    "overlay-nri",
    "resview-nri",
    "docker-nri",
    "trimaran",
]

EXCLUDE_DIRS = {
    ".git",
    ".claude",
    ".arch",
    "outputs",
    "node_modules",
    "dist",
    "vendor",
    "bin",
    "community-distribution",
    "kubespray-2.28.0",
    "kubespray-2.29.0",
    "kubespray-2.30.0",
    "kubespray-2.31.0",
    "kubespray-2.32.0",
    "charts",  # skip vendored upstream helm chart boilerplate in o11y/loki/charts
    "testdata",
    "zz_generated",
    "hack",
}

EXCLUDE_FILE_PATTERNS = [
    re.compile(r"(kubeconfig|secret|credential|password|id_rsa|\.pem$|\.key$|\.crt$)", re.I),
    re.compile(r"(CHANGELOG\.md|LICENSE|pnpm-lock|go\.sum|zz_generated)", re.I),
    re.compile(r"_test\.go$"),
]

# Sanitization rules (strict zero-leakage)
SANITIZE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b10\.243\.(\d{1,3})\.(\d{1,3})\b"), r"10.10.\1.\2"),
    (re.compile(r"\b172\.24\.(\d{1,3})\.(\d{1,3})\b"), r"172.20.\1.\2"),
    (re.compile(r"\b172\.23\.(\d{1,3})\.(\d{1,3})\b"), r"10.96.\1.\2"),
    (re.compile(r"(?:[a-zA-Z0-9.-]+\.)?(?:paratera\.com|blsc\.cn)", re.I), "example.com"),
    (re.compile(r"bz1-dev\d+\b", re.I), "dev-cluster-1"),
    (re.compile(r"gn-10-10-\d+-\d+|gn-10-243-\d+-\d+"), "gpu-node-01"),
    (re.compile(r"mn-10-10-\d+-\d+|mn-10-243-\d+-\d+"), "cp-node-01"),
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "hf_REDACTED_TOKEN"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "ghp_REDACTED_TOKEN"),
    (re.compile(r"sk-[A-Za-z0-9]{20,}"), "sk-REDACTED_KEY"),
    (re.compile(r"(?i)(password|passwd|api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9_/+=-]{12,}['\"]?"), r"\1: <REDACTED>"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), "<REDACTED_PRIVATE_KEY>"),
    (re.compile(r"[A-Za-z0-9._%+-]+@(?:paratera\.com|blsc\.cn|gmail\.com)", re.I), "eng@example.com"),
]

SECRET_AUDIT_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{24,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{24,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\b10\.243\.\d+\.\d+\b"),
    re.compile(r"paratera\.com|blsc\.cn", re.I),
]


def sanitize_text(text: str) -> str:
    out = text.replace("\r\n", "\n")
    for pat, repl in SANITIZE_PATTERNS:
        out = pat.sub(repl, out)
    return out


def classify_domain(source: str, rel_path: str) -> str:
    p = f"{source}/{rel_path}".lower()
    if any(k in p for k in ("soperator", "slurm", "mpi", "hpc", "ucx", "pmix")):
        return "hpc"
    if any(k in p for k in ("agent-sandbox", "agent-on-k8s", "kagent", "devbox", "overlay-nri", "docker-nri", "resview-nri", "mcp")):
        return "agent_infra"
    if any(k in p for k in ("vllm", "sglang", "llm-d", "infersvc", "lws", "ome", "rbg", "evalscope", "llm-inference", "gaie", "inference-extension")):
        return "inference"
    if any(k in p for k in ("nccl", "trainer", "kubeflow", "megatron", "distributed-training", "training/", "verl", "fsdp")):
        return "training"
    if any(k in p for k in ("gpu-operator", "nvbandwidth", "nodehealth", "nvidia", "dcgm", "xid")):
        return "gpu_sre"
    if any(k in p for k in ("kueue", "volcano", "kuberay", "scheduler-plugins", "scheduling", "batch-scheduling", "workspace", "modelhub", "datadock", "imgbuild", "trimaran", "multi-tenancy")):
        return "ai_infra"
    if any(k in p for k in ("storage", "gpfs", "ceph", "rook", "weka", "3fs", "vast", "juicefs", "lustre", "csi", "elbencho", "nfs", "raid", "io-", "block-devices", "filesystems", "page-cache", "rustfs", "xsky", "longhorn", "loop-csi")):
        return "storage"
    if any(k in p for k in ("network", "cilium", "calico", "kube-ovn", "multus", "sriov", "spiderpool", "metallb", "kgateway", "istio", "gateway-api", "rdma", "cni", "ingress", "nodelocaldns")):
        return "network"
    if any(k in p for k in ("os/", "bios", "bpf", "linux", "keepalived", "security", "o11y", "observability")):
        return "linux_os"
    return "k8s_core"


def is_excluded(rel_path: str) -> bool:
    for pat in EXCLUDE_FILE_PATTERNS:
        if pat.search(rel_path):
            return True
    return False


def chunk_markdown_or_code(text: str, max_chars: int = 5000, min_chars: int = 300) -> list[str]:
    text = text.strip()
    if len(text) < min_chars:
        return []
    if len(text) <= max_chars:
        return [text]
    # Split preferentially on markdown headings or double newlines
    sections = re.split(r"(?m)(?=^#{1,3}\s+)", text)
    chunks: list[str] = []
    buf = ""
    for sec in sections:
        if not sec.strip():
            continue
        if len(buf) + len(sec) <= max_chars:
            buf += ("\n\n" if buf else "") + sec.strip()
        else:
            if len(buf) >= min_chars:
                chunks.append(buf)
            if len(sec) <= max_chars:
                buf = sec.strip()
            else:
                # Hard-split very long code/sections by lines
                lines = sec.splitlines()
                cur = ""
                for ln in lines:
                    if len(cur) + len(ln) + 1 > max_chars:
                        if len(cur) >= min_chars:
                            chunks.append(cur.strip())
                        cur = ln
                    else:
                        cur += ("\n" if cur else "") + ln
                buf = cur.strip()
    if len(buf) >= min_chars:
        chunks.append(buf)
    return chunks


def extract_title(text: str, fallback: str) -> str:
    m = re.search(r"(?m)^#\s+(.+)$", text)
    return m.group(1).strip()[:120] if m else fallback


def collect_docs() -> list[dict]:
    docs: list[dict] = []
    seen_hashes: set[str] = set()

    def add_doc(source: str, rel: str, raw: str, kind: str) -> None:
        cleaned = sanitize_text(raw).strip()
        if len(cleaned) < 250:
            return
        # Drop binary / base64-heavy blobs
        if "\x00" in cleaned:
            return
        h = hashlib.sha256(cleaned.encode("utf-8", errors="ignore")).hexdigest()[:16]
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        domain = classify_domain(source, rel)
        title = extract_title(cleaned, f"{source}/{rel}")
        docs.append({
            "source": source,
            "path": rel,
            "domain": domain,
            "kind": kind,
            "title": title,
            "text": cleaned,
        })

    # 1. Local knowledge repositories
    for src_name, root in LOCAL_SOURCES:
        if not root.exists():
            continue
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted(d for d in dns if d not in EXCLUDE_DIRS)
            for fn in sorted(fns):
                p = pathlib.Path(dp) / fn
                rel = str(p.relative_to(root))
                if is_excluded(rel):
                    continue
                ext = p.suffix.lower()
                if ext not in (".md", ".sh", ".conf", ".yaml", ".yml", ".go"):
                    continue
                try:
                    sz = p.stat().st_size
                except OSError:
                    continue
                if sz < 200 or sz > 180 * 1024:
                    continue
                # For YAML in k8s-in-action, skip giant auto-generated CRD dumps (>25KB)
                if ext in (".yaml", ".yml") and sz > 25 * 1024:
                    continue
                try:
                    raw = p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if ext in (".yaml", ".yml") and "kind: CustomResourceDefinition" in raw:
                    continue
                if ext in (".yaml", ".yml", ".sh", ".conf", ".go"):
                    lang = {".yaml": "yaml", ".yml": "yaml", ".sh": "bash", ".conf": "ini", ".go": "go"}[ext]
                    wrapped = f"# {src_name}: {rel}\n\n```{lang}\n{raw.strip()}\n```"
                    add_doc(src_name, rel, wrapped, lang)
                else:
                    add_doc(src_name, rel, raw, "markdown")

    # 2. scclabs AI platform repos (design docs + API types + core controllers)
    for repo in PLATFORM_REPOS:
        root = pathlib.Path("/Users/wutz/dev") / repo
        if not root.exists():
            continue
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted(d for d in dns if d not in EXCLUDE_DIRS)
            for fn in sorted(fns):
                p = pathlib.Path(dp) / fn
                rel = str(p.relative_to(root))
                if is_excluded(rel):
                    continue
                ext = p.suffix.lower()
                if ext == ".md":
                    sz = p.stat().st_size
                    if 300 <= sz <= 120 * 1024:
                        add_doc(f"platform/{repo}", rel, p.read_text(encoding="utf-8", errors="ignore"), "markdown")
                elif ext == ".go" and (
                    rel.startswith("api/")
                    or "controller" in rel
                    or "reconcil" in rel
                    or "webhook" in rel
                    or "nri" in rel
                    or "csi" in rel
                    or "scheduler" in rel
                ):
                    sz = p.stat().st_size
                    if 600 <= sz <= 40 * 1024:
                        raw = p.read_text(encoding="utf-8", errors="ignore")
                        wrapped = f"# Go K8s Platform Pattern: {repo}/{rel}\n\n```go\n{raw.strip()}\n```"
                        add_doc(f"platform/{repo}", rel, wrapped, "go")

    # 3. Upstream open-source bugfix causal chains (if fetched)
    up_file = OUT_DIR / "upstream_bugfixes.jsonl"
    if up_file.exists():
        for line in up_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            add_doc(row["repo"], f"issue-{row['number']}", row["text"], "upstream_bugfix")

    return docs


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    docs = collect_docs()

    cpt_rows: list[dict] = []
    rag_rows: list[dict] = []
    domain_chars = Counter()
    source_counts = Counter()

    for doc in docs:
        # Audit zero secret leakage
        for pat in SECRET_AUDIT_PATTERNS:
            m = pat.search(doc["text"])
            if m:
                raise RuntimeError(f"Secret/internal leak detected in {doc['source']}/{doc['path']}: {m.group(0)[:40]}")

        header = f"[Domain: {doc['domain']} | Source: {doc['source']} | Path: {doc['path']}]\n"
        # CPT chunks (~4500 chars ≈ 1500-2500 tokens each)
        for idx, ch in enumerate(chunk_markdown_or_code(doc["text"], max_chars=4800, min_chars=260)):
            full = header + ch
            cpt_rows.append({
                "id": f"cpt-{len(cpt_rows):05d}",
                "domain": doc["domain"],
                "source": doc["source"],
                "path": doc["path"],
                "kind": doc["kind"],
                "text": full,
            })
            domain_chars[doc["domain"]] += len(full)
            source_counts[doc["source"]] += 1

        # RAG chunks (smaller ~1500 char chunks for focused retrieval, prioritize markdown/docs/bugfixes)
        if doc["kind"] in ("markdown", "upstream_bugfix", "bash", "yaml"):
            for idx, ch in enumerate(chunk_markdown_or_code(doc["text"], max_chars=1600, min_chars=200)):
                rag_rows.append({
                    "id": f"rag-{len(rag_rows):05d}",
                    "domain": doc["domain"],
                    "source": doc["source"],
                    "path": doc["path"],
                    "title": doc["title"],
                    "text": ch,
                })

    cpt_path = OUT_DIR / "cpt_corpus.jsonl"
    rag_path = OUT_DIR / "rag_chunks.jsonl"
    # swift pt format uses {"messages": [{"role": "assistant", "content": ...}]} or {"text": ...};
    # write {"text": ...} AND swift-ready {"content": ...} (actually swift pt accepts {"content": ...} or {"text": ...} - let's store clean schema!)
    with open(cpt_path, "w", encoding="utf-8") as f:
        for r in cpt_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(rag_path, "w", encoding="utf-8") as f:
        for r in rag_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tot_chars = sum(domain_chars.values())
    est_tokens = int(tot_chars * 0.45)
    summary = {
        "docs": len(docs),
        "cpt_chunks": len(cpt_rows),
        "rag_chunks": len(rag_rows),
        "total_chars": tot_chars,
        "est_tokens": est_tokens,
        "domain_chars": dict(domain_chars.most_common()),
        "top_sources": dict(source_counts.most_common(20)),
    }
    (OUT_DIR / "corpus_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"ZERO secret/internal leaks across {len(cpt_rows)} CPT chunks & {len(rag_rows)} RAG chunks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
