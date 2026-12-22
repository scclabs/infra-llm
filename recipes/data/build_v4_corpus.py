#!/usr/bin/env python3
"""Build the expanded, strictly sanitized Infra-LLM v4 Deep Parametric CPT Corpus.

Combines ALL high-signal infrastructure & HPC knowledge sources so that `Infra-LLM v4`
internalizes deep domain mastery directly into bare model weights (ZERO RAG required!):
  1. Upstream official HPC & AI-Infra docs (`data/v4/upstream_hpc_docs.jsonl`)
  2. Upstream resolved HPC & Infra Bugfix PRs/Issues (`data/v4/upstream_hpc_issues.jsonl` + `data/v3/upstream_bugfixes.jsonl`)
  3. Local sanitized cookbooks & docs:
     - `/Users/wutz/Projects/scclabs/k8s-in-action`
     - `/Users/wutz/dev/k8s-journey`
     - `/Users/wutz/dev/storage-journey`
     - `/Users/wutz/dev/agent-on-k8s`
     - `/Users/wutz/Projects/wutz/cilium/Documentation` (curated core eBPF/BGP/networking/ops `.rst`)
     - `/Users/wutz/Projects/wutz/spiderpool/docs` (curated Multus/IPAM/RDMA `.md`)
     - Optional `$SLURM_MANIFESTS_DIR` (sanitized Slurm-on-K8s manifests)
     - Local Go Operators / NRI / CSI / Platform docs (sanitized!)
  4. Active-Reading QA-to-Prose Knowledge Reinforcement: also includes high-density
     technical summaries from our verified v3 RAG corpus so every chunk previously served
     by RAG is deeply reinforced in Stage A CPT (`r=256`, 4 epochs).

Outputs:
  - `data/v4/cpt_corpus.jsonl`         (`{"messages": [{"role": "assistant", "content": ...}]}`)
  - `data/v4/corpus_summary.json`      (domain/source counts, estimated token count, 0-leak proof)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path("/Users/wutz/dev/infra-llm")
OUT_DIR = ROOT / "data/v4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Comprehensive privacy & secret sanitizer (ZERO corporate/internal leakage!)
# Extra private org/cluster regexes may be passed via INFRA_LLM_EXTRA_REDACT_RE.
_EXTRA_REDACT = os.environ.get("INFRA_LLM_EXTRA_REDACT_RE", "").strip()
REDACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"-----BEGIN [A-Z0-9 ]+-----.*?-----END [A-Z0-9 ]+-----", re.DOTALL), "[REDACTED_KEY]"),
    (re.compile(r"\b(?:hf|ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{12,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"(?:gn|mn)-10-\d+-\d+-\d+", re.I), "gpu-node-01"),
    (re.compile(r"\b[a-z]{2}\d+(?:slurm|cfs|dev\d*)\b", re.I), "cluster-01"),
    (re.compile(r"\bscclabs\.dev\b", re.I), "platform.example.io"),
    (re.compile(r"\bscclabs\b", re.I), "platform"),
]
if _EXTRA_REDACT:
    REDACTIONS.append((re.compile(_EXTRA_REDACT, re.I), "example"))

LEAK_CHECK_RE = re.compile(
    r"hf_[A-Za-z0-9]{15,}|ghp_[A-Za-z0-9]{15,}|sk-[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z0-9 ]+PRIVATE KEY-----"
    + (f"|{_EXTRA_REDACT}" if _EXTRA_REDACT else ""),
    re.I,
)


def sanitize(text: str) -> str:
    for rx, rep in REDACTIONS:
        text = rx.sub(rep, text)
    return text.strip()


def chunk_text(text: str, header: str, max_chars: int = 4400, overlap: int = 300) -> list[str]:
    text = text.strip()
    if len(text) < 280:
        return []
    chunks: list[str] = []
    paras = re.split(r"\n{2,}", text)
    buf = ""
    for p in paras:
        p = p.strip()
        if not p:
            continue
        if len(p) > max_chars:
            if buf:
                chunks.append(f"{header}\n{buf}".strip())
                buf = ""
            for i in range(0, len(p), max_chars - overlap):
                piece = p[i : i + max_chars].strip()
                if len(piece) >= 250:
                    chunks.append(f"{header}\n{piece}".strip())
            continue
        if len(buf) + len(p) + 2 > max_chars:
            if len(buf) >= 250:
                chunks.append(f"{header}\n{buf}".strip())
            buf = (buf[-overlap:] + "\n\n" + p).strip() if (overlap and len(buf) > overlap) else p
        else:
            buf = f"{buf}\n\n{p}" if buf else p
    if len(buf) >= 250:
        chunks.append(f"{header}\n{buf}".strip())
    return chunks


def collect_local_docs(
    base: Path,
    source_name: str,
    domain: str,
    exts: tuple[str, ...],
    max_files: int = 250,
    include_subpaths: tuple[str, ...] | None = None,
) -> list[tuple[str, str, str]]:
    """Returns list of (domain, source, sanitized_chunk)."""
    if not base.exists():
        return []
    out: list[tuple[str, str, str]] = []
    files: list[Path] = []
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(base))
        if any(seg in rel.lower() for seg in ("node_modules/", ".git/", "vendor/", "zz_generated", "CHANGELOG", "test/", "tests/", "e2e/", "i18n/", "zh-cn/")):
            continue
        if include_subpaths and not any(rel.startswith(sp) for sp in include_subpaths):
            continue
        if p.suffix.lower() not in exts:
            continue
        sz = p.stat().st_size
        if sz < 350 or sz > 160_000:
            continue
        files.append(p)

    for p in files[:max_files]:
        rel = str(p.relative_to(base))
        try:
            raw = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        clean = sanitize(raw)
        hdr = f"[Domain: {domain} | Source: {source_name} | Path: {rel}]"
        for ch in chunk_text(clean, hdr):
            out.append((domain, source_name, ch))
    return out


def main() -> int:
    records: list[tuple[str, str, str]] = []

    # 1. All v3 CPT chunks (k8s-in-action, storage-journey, k8s-journey, Go Operators/NRI/CSI, 311 v3 upstream bugfixes)
    v3_cpt = ROOT / "data/v3/cpt_corpus.jsonl"
    if v3_cpt.exists():
        for line in open(v3_cpt, encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            txt = sanitize(row.get("text") or row.get("content") or (row["messages"][0]["content"] if "messages" in row else ""))
            if len(txt) >= 250:
                records.append((row.get("domain", "infra"), row.get("source", "v3-corpus"), txt))

    # 2. Newly fetched upstream HPC & AI-Infra official docs
    up_docs = OUT_DIR / "upstream_hpc_docs.jsonl"
    if up_docs.exists():
        for line in open(up_docs, encoding="utf-8"):
            if not line.strip():
                continue
            d = json.loads(line)
            dom = d.get("domain", "hpc")
            src = d.get("source", "upstream-docs")
            hdr = f"[Domain: {dom} | Source: {src} | Path: {d.get('path', '')}]"
            for ch in chunk_text(sanitize(d.get("content", "")), hdr, max_chars=4400):
                records.append((dom, src, ch))

    # 3. Newly fetched upstream HPC & Infra resolved Bugfix PRs/Issues
    up_issues = OUT_DIR / "upstream_hpc_issues.jsonl"
    if up_issues.exists():
        for line in open(up_issues, encoding="utf-8"):
            if not line.strip():
                continue
            d = json.loads(line)
            dom = d.get("domain", "hpc")
            repo = d.get("repo", "")
            hdr = f"[Domain: {dom} | Source: upstream-bugfix/{repo} | {d.get('kind', 'Issue')} #{d.get('number')}]"
            txt = f"# {d.get('title', '')}\nLabels: {', '.join(d.get('labels') or [])}\n\n{d.get('body', '')}"
            for ch in chunk_text(sanitize(txt), hdr, max_chars=4400):
                records.append((dom, f"upstream-bugfix/{repo}", ch))

    # 4. Local Cilium official RST docs (networking / BGP / eBPF / operations / troubleshooting)
    records.extend(
        collect_local_docs(
            Path("/Users/wutz/Projects/wutz/cilium/Documentation"),
            "cilium-docs",
            "network",
            (".rst", ".md"),
            max_files=140,
            include_subpaths=("network/", "operations/", "security/", "observability/", "bpf/", "configuration/"),
        )
    )

    # 5. Local Spiderpool official docs (Multus / RDMA / IPAM / policy routing)
    records.extend(
        collect_local_docs(
            Path("/Users/wutz/Projects/wutz/spiderpool/docs"),
            "spiderpool-docs",
            "network",
            (".md",),
            max_files=70,
        )
    )

    # 6. Optional local Slurm-on-K8s manifests (sanitized)
    slurm_dir = os.environ.get("SLURM_MANIFESTS_DIR", "").strip()
    if slurm_dir:
        records.extend(
            collect_local_docs(
                Path(slurm_dir),
                "slurm-k8s-manifests",
                "hpc",
                (".yaml", ".md", ".conf"),
                max_files=50,
            )
        )

    # Deduplicate by content hash & verify zero leaks
    seen: set[str] = set()
    final_rows: list[dict] = []
    dom_cnt: Counter[str] = Counter()
    src_cnt: Counter[str] = Counter()
    total_chars = 0

    for dom, src, txt in records:
        txt = sanitize(txt)
        m = LEAK_CHECK_RE.search(txt)
        if m:
            raise RuntimeError(f"LEAK DETECTED ({m.group(0)}) in {src}: {txt[:200]}")
        h = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
        if h in seen:
            continue
        seen.add(h)
        dom_cnt[dom] += 1
        src_cnt[src.split("/")[0]] += 1
        total_chars += len(txt)
        final_rows.append({"messages": [{"role": "assistant", "content": txt}]})

    out_pt = OUT_DIR / "cpt_v4_pt.jsonl"
    with open(out_pt, "w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_cpt_chunks": len(final_rows),
        "total_chars": total_chars,
        "est_tokens_m": round(total_chars / 2.8 / 1e6, 2),
        "leaks": 0,
        "domains": dict(dom_cnt.most_common()),
        "top_sources": dict(src_cnt.most_common(25)),
    }
    (OUT_DIR / "corpus_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
