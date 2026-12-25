#!/usr/bin/env python3
"""Build the massive, strictly sanitized Infra-LLM v5 (Qwen3.5-122B-A10B) CPT Corpus.

Scale target: ~25M-50M+ high-density pure technical tokens (5-10x larger than v4!)
combining:
  1. ALL curated local production infrastructure & AI-Infra repositories:
     - /Users/wutz/dev/k8s-in-action (docs, shell scripts, python scripts, hand-authored YAML <= 24KB)
     - /Users/wutz/Projects/wutz/{kubepath,netpath,storpath,agentpath,rlforge,storforge,wutz.dev,infra-skills,llm-d-infra}
     - /Users/wutz/dev/{k8s-journey,storage-journey,agent-on-k8s}
     - /Users/wutz/Projects/wutz/cilium/Documentation & spiderpool/docs
     - All 19 local AI/Infra Go Operator / NRI / CSI / Platform repos (sanitized docs + core Go)
  2. Deep sparse-cloned official upstream documentation across Linux Kernel, K8s,
     Storage, Networking, AI Infra, Distributed Training, Inference, Agent Sandbox,
     and Supercomputing HPC (Slurm, OpenMPI, PMIx, UCX, Spack, Lmod, soperator,
     Pyxis, Enroot, Apptainer, IOR, 3FS, Rook, KubeVirt, Kueue, Volcano, vLLM,
     SGLang, llm-d, GAIE, verl, JobSet, LWS, containerd NRI, Agent Sandbox, Kata,
     Firecracker, Linux kernel mm/net/bpf/rdma/cgroup-v2/fs).
  3. Resolved upstream Bugfix PRs/Issues from v3 + v4 caches.

Outputs:
  - data/v5/cpt_v5_massive.jsonl   (`{"messages": [{"role": "assistant", "content": ...}]}`)
  - data/v5/cpt_v5_summary.json    (domain/source counts, token estimates, 0-leak verification)
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path("/Users/wutz/dev/infra-llm")
V5_DIR = ROOT / "data/v5"
GIT_DIR = V5_DIR / "upstream_git"
V5_DIR.mkdir(parents=True, exist_ok=True)
GIT_DIR.mkdir(parents=True, exist_ok=True)

# Privacy & secret sanitizer (configurable extra org redactions via env var)
_EXTRA_REDACT = os.environ.get("INFRA_LLM_EXTRA_REDACT_RE", "").strip()
REDACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"-----BEGIN [A-Z0-9 ]+-----.*?-----END [A-Z0-9 ]+-----", re.DOTALL), "[REDACTED_KEY]"),
    (re.compile(r"\b(?:hf|ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{12,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"(?:gn|mn)-10-\d+-\d+-\d+", re.I), "gpu-node-01"),
    (re.compile(r"\b[a-z]{2}\d+(?:slurm|cfs|dev\d*)\b", re.I), "cluster-01"),
    (re.compile(r"10\.243\.\d+\.\d+"), "10.0.10.10"),
    (re.compile(r"10\.243\."), "10.0."),
    (re.compile(r"172\.24\.\d+\.\d+"), "10.244.1.10"),
    (re.compile(r"172\.24\."), "10.244."),
    (re.compile(r"100\.127\.\d+\.\d+"), "10.0.20.10"),
]
if _EXTRA_REDACT:
    REDACTIONS.append((re.compile(r"\b[a-z0-9.-]*(?:" + _EXTRA_REDACT + r")[a-z0-9.-]*\b", re.I), "example.io"))
    REDACTIONS.append((re.compile(_EXTRA_REDACT, re.I), "example"))

_LEAK_PARTS = [
    r"10\.243\.",
    r"172\.24\.",
    r"\bhf_[A-Za-z0-9]{15,}\b",
    r"\bghp_[A-Za-z0-9]{15,}\b",
    r"\bsk-[A-Za-z0-9_-]{20,}\b",
]
if _EXTRA_REDACT:
    _LEAK_PARTS.insert(0, _EXTRA_REDACT)
LEAK_CHECK_RE = re.compile("|".join(_LEAK_PARTS), re.I)

SKIP_DIR_PARTS = {
    ".git", "vendor", "node_modules", ".next", "dist", "build", ".astro", "_build",
    "__pycache__", "crds", "testdata", "hack", "images", "assets", "public", "static",
    "locales", "i18n", "zh-cn", "ja", "ko", "fr", "de", "es", "pt", "ru",
}

# Sparse upstream documentation repositories: (repo, sparse_paths, domain, exts, max_files)
UPSTREAM_REPOS: list[tuple[str, list[str], str, tuple[str, ...], int]] = [
    # Supercomputing HPC
    ("SchedMD/slurm", ["doc/html", "doc/man"], "hpc", (".shtml", ".html", ".md", ".1", ".5", ".8"), 350),
    ("open-mpi/ompi", ["docs"], "hpc", (".rst", ".md"), 250),
    ("openpmix/openpmix", ["docs"], "hpc", (".rst", ".md"), 180),
    ("openucx/ucx", ["docs"], "hpc", (".md", ".rst"), 100),
    ("spack/spack", ["lib/spack/docs"], "hpc", (".rst", ".md"), 180),
    ("TACC/Lmod", ["docs/source"], "hpc", (".rst", ".md"), 120),
    ("nebius/soperator", ["docs", "README.md"], "hpc", (".md", ".yaml"), 120),
    ("NVIDIA/pyxis", ["README.md", "doc"], "hpc", (".md",), 40),
    ("NVIDIA/enroot", ["doc", "README.md"], "hpc", (".md",), 50),
    ("apptainer/apptainer-userdocs", ["."], "hpc", (".rst", ".md"), 120),
    ("hpc/ior", ["doc", "README.md"], "hpc", (".rst", ".md"), 40),
    # Parallel Storage & CSI
    ("deepseek-ai/3FS", ["docs", "README.md"], "storage", (".md", ".toml"), 60),
    ("rook/rook", ["Documentation"], "storage", (".md",), 220),
    # AI Infra, Scheduling & Converged Compute
    ("kubernetes-sigs/kueue", ["site/content/en/docs"], "ai_infra", (".md",), 220),
    ("volcano-sh/volcano", ["docs"], "ai_infra", (".md",), 180),
    ("kubernetes-sigs/jobset", ["site/content/en/docs"], "ai_infra", (".md",), 80),
    ("kubernetes-sigs/lws", ["site/content/en/docs"], "ai_infra", (".md",), 60),
    ("kubevirt/user-guide", ["docs"], "hpc", (".md",), 160),
    # Distributed Training & RL
    ("NVIDIA/Megatron-LM", ["docs", "README.md"], "training", (".md", ".rst"), 120),
    ("NVIDIA/nccl", ["README.md", "docs"], "training", (".md", ".rst"), 60),
    ("volcengine/verl", ["docs"], "training", (".rst", ".md"), 160),
    # LLM Inference & Serving
    ("vllm-project/vllm", ["docs"], "inference", (".md", ".rst"), 280),
    ("sgl-project/sglang", ["docs"], "inference", (".md", ".rst"), 180),
    ("llm-d/llm-d", ["docs", "guides", "README.md"], "inference", (".md",), 120),
    ("kubernetes-sigs/gateway-api-inference-extension", ["site-src"], "inference", (".md",), 100),
    # Agent Infra, Sandboxing & containerd NRI
    ("containerd/nri", ["README.md", "docs", "plugins"], "agent_infra", (".md", ".go"), 60),
    ("kubernetes-sigs/agent-sandbox", ["docs", "README.md", "examples"], "agent_infra", (".md", ".yaml"), 80),
    ("kata-containers/kata-containers", ["docs"], "agent_infra", (".md",), 180),
    ("firecracker-microvm/firecracker", ["docs"], "agent_infra", (".md",), 120),
    # Linux Kernel official docs (mm, net, bpf, rdma, cgroup, sysctl, fs)
    (
        "torvalds/linux",
        [
            "Documentation/mm",
            "Documentation/networking",
            "Documentation/bpf",
            "Documentation/infiniband",
            "Documentation/admin-guide/cgroup-v2.rst",
            "Documentation/admin-guide/sysctl",
            "Documentation/admin-guide/mm",
            "Documentation/filesystems",
        ],
        "linux_os",
        (".rst", ".txt"),
        450,
    ),
]


def sanitize(text: str) -> str:
    for rx, rep in REDACTIONS:
        text = rx.sub(rep, text)
    return text.strip()


def clean_markup(text: str, ext: str) -> str:
    if ext in {".html", ".shtml"}:
        text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.S | re.I)
        text = re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"&nbsp;", " ", text)
        text = re.sub(r"&lt;", "<", text)
        text = re.sub(r"&gt;", ">", text)
        text = re.sub(r"&amp;", "&", text)
    elif ext in {".1", ".5", ".8"}:
        # Strip troff macros lightly while keeping content
        text = re.sub(r"^\.\\\"[^\n]*\n", "", text, flags=re.M)
        text = re.sub(r"^\.(?:TH|SH|SS|TP|PP|LP|IP|BR|BI|B|I)\s*", "\n", text, flags=re.M)
        text = re.sub(r"\\f[BIRP]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{3,}", "  ", text)
    return text.strip()


def chunk_text(text: str, header: str, max_chars: int = 5600, overlap: int = 350) -> list[str]:
    text = text.strip()
    if len(text) < 220:
        return []
    out: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            # Prefer clean paragraph/newline break
            cut = text.rfind("\n\n", start + max_chars // 2, end)
            if cut == -1:
                cut = text.rfind("\n", start + max_chars // 2, end)
            if cut != -1:
                end = cut
        chunk = text[start:end].strip()
        if len(chunk) >= 200:
            out.append(f"{header}\n\n{chunk}")
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return out


def clone_sparse(item: tuple[str, list[str], str, tuple[str, ...], int]) -> tuple[str, str]:
    repo, paths, domain, exts, max_files = item
    slug = repo.replace("/", "__")
    dest = GIT_DIR / slug
    if (dest / ".git").exists():
        return repo, "cached"
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", f"https://github.com/{repo}.git", str(dest)],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        subprocess.run(
            ["git", "-C", str(dest), "sparse-checkout", "set", "--no-cone", *paths],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        return repo, "cloned"
    except Exception as exc:
        return repo, f"err:{str(exc)[:120]}"


def collect_dir(
    base: Path,
    source_name: str,
    domain: str,
    exts: tuple[str, ...],
    max_files: int = 600,
    max_file_bytes: int = 180_000,
    yaml_max_bytes: int = 22_000,
) -> list[tuple[str, str, str]]:
    if not base.exists():
        return []
    files: list[Path] = []
    for f in base.rglob("*"):
        if not f.is_file():
            continue
        if any(p.lower() in SKIP_DIR_PARTS for p in f.parts):
            continue
        ext = f.suffix.lower()
        if ext not in exts:
            continue
        sz = f.stat().st_size
        if sz < 220 or sz > max_file_bytes:
            continue
        if ext in {".yaml", ".yml"} and sz > yaml_max_bytes:
            continue
        if f.name.endswith("_test.go") or "zz_generated" in f.name or "deepcopy" in f.name:
            continue
        files.append(f)
    # Prioritize docs (.md/.mdx/.rst) before code/yaml
    prio = {".md": 0, ".mdx": 0, ".rst": 1, ".txt": 2, ".shtml": 2, ".html": 2, ".1": 2, ".5": 2, ".8": 2, ".go": 3, ".py": 3, ".sh": 3, ".yaml": 4, ".yml": 4, ".toml": 4}
    files.sort(key=lambda p: (prio.get(p.suffix.lower(), 9), str(p)))
    rows: list[tuple[str, str, str]] = []
    for f in files[:max_files]:
        try:
            raw = f.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        raw = clean_markup(raw, f.suffix.lower())
        cleaned = sanitize(raw)
        if not cleaned or len(cleaned) < 220:
            continue
        rel = sanitize(str(f.relative_to(base)))
        header = f"# Source: {source_name} | Path: {rel} | Domain: {domain}"
        for ch in chunk_text(cleaned, header):
            rows.append((domain, source_name, ch))
    return rows


def main() -> int:
    print(f"=== [1/3] Sparse-cloning {len(UPSTREAM_REPOS)} official upstream AI-Infra/HPC/Kernel doc repos ===", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for repo, status in ex.map(clone_sparse, UPSTREAM_REPOS):
            print(f"  [{status:7s}] {repo}", flush=True)

    print("\n=== [2/3] Collecting ALL local infrastructure & AI-Infra projects ===", flush=True)
    records: list[tuple[str, str, str]] = []

    # 1. k8s-in-action (split by domain folder for accurate domain tagging!)
    kia = Path("/Users/wutz/dev/k8s-in-action")
    kia_map = [
        ("ai", "ai_infra"),
        ("storage", "storage"),
        ("network", "network"),
        ("k8s", "k8s_core"),
        ("compute", "ai_infra"),
        ("os", "linux_os"),
        ("o11y", "k8s_core"),
        ("db", "storage"),
        ("addons", "k8s_core"),
        ("base", "k8s_core"),
        ("security", "k8s_core"),
    ]
    for sub, dom in kia_map:
        records.extend(collect_dir(kia / sub, f"k8s-in-action/{sub}", dom, (".md", ".sh", ".py", ".yaml", ".yml"), max_files=500))

    # 2. User's curated engineering knowledge sites (*path / *forge / journey / infra-skills / llm-d-infra)
    local_sites = [
        ("/Users/wutz/dev/k8s-journey", "k8s-journey", "k8s_core", (".md", ".mdx", ".yaml", ".sh"), 200),
        ("/Users/wutz/dev/storage-journey", "storage-journey", "storage", (".md", ".mdx", ".yaml", ".sh"), 200),
        ("/Users/wutz/dev/agent-on-k8s", "agent-on-k8s", "agent_infra", (".md", ".yaml", ".go"), 100),
        ("/Users/wutz/Projects/wutz/kubepath", "kubepath", "k8s_core", (".md", ".mdx"), 200),
        ("/Users/wutz/Projects/wutz/netpath", "netpath", "network", (".md", ".mdx"), 200),
        ("/Users/wutz/Projects/wutz/storpath", "storpath", "storage", (".md", ".mdx"), 200),
        ("/Users/wutz/Projects/wutz/agentpath", "agentpath", "agent_infra", (".md", ".mdx"), 200),
        ("/Users/wutz/Projects/wutz/rlforge", "rlforge", "training", (".md", ".mdx"), 200),
        ("/Users/wutz/Projects/wutz/storforge", "storforge", "storage", (".md", ".mdx"), 200),
        ("/Users/wutz/Projects/wutz/wutz.dev", "wutz-dev", "ai_infra", (".md", ".mdx"), 300),
        ("/Users/wutz/Projects/wutz/infra-skills", "infra-skills", "ai_infra", (".md", ".mdx", ".sh", ".py"), 100),
        ("/Users/wutz/Projects/wutz/llm-d-infra", "llm-d-infra", "inference", (".md", ".yaml", ".sh"), 100),
        ("/Users/wutz/Projects/wutz/cilium/Documentation", "cilium-docs", "network", (".rst", ".md"), 550),
        ("/Users/wutz/Projects/wutz/spiderpool/docs", "spiderpool-docs", "network", (".md",), 200),
    ]
    for path, name, dom, exts, mf in local_sites:
        records.extend(collect_dir(Path(path), name, dom, exts, max_files=mf))

    # 3. All 19 local AI/Infra Go Operator / NRI / CSI / Platform repos (sanitized docs + core Go)
    platform_repos = [
        ("training", "training"),
        ("inference", "inference"),
        ("modeldock", "ai_infra"),
        ("datadock", "ai_infra"),
        ("workspace", "ai_infra"),
        ("nodehealth", "gpu_sre"),
        ("observability", "gpu_sre"),
        ("devbox", "agent_infra"),
        ("imgbuild", "ai_infra"),
        ("loop-csi", "storage"),
        ("overlay-nri", "agent_infra"),
        ("docker-nri", "agent_infra"),
        ("resview-nri", "agent_infra"),
        ("storplan", "storage"),
        ("arcio", "storage"),
        ("kubeport", "network"),
        ("voltrash", "storage"),
        ("sshgw", "network"),
        ("scc-k8s-v2", "k8s_core"),
    ]
    for rname, dom in platform_repos:
        records.extend(collect_dir(Path("/Users/wutz/dev") / rname, f"platform-go/{rname}", dom, (".md", ".go"), max_files=180))

    # 4. All sparse-cloned upstream official docs
    for repo, paths, dom, exts, mf in UPSTREAM_REPOS:
        slug = repo.replace("/", "__")
        dest = GIT_DIR / slug
        if dest.exists():
            records.extend(collect_dir(dest, f"upstream/{repo}", dom, exts, max_files=mf))

    # 5. Resolved upstream Bugfix PRs/Issues from v3 + v4 caches
    for bf_path in [ROOT / "data/v3/upstream_bugfixes.jsonl", ROOT / "data/v4/upstream_hpc_issues.jsonl"]:
        if bf_path.exists():
            for line in bf_path.open(encoding="utf-8"):
                if not line.strip():
                    continue
                obj = json.loads(line)
                txt = sanitize(obj.get("text") or obj.get("content") or "")
                dom = obj.get("domain", "ai_infra")
                if len(txt) >= 200:
                    records.append((dom, f"bugfix/{bf_path.stem}", txt))

    print(f"\n=== [3/3] Deduplicating & zero-leak auditing {len(records)} raw chunks ===", flush=True)
    seen: set[str] = set()
    final_rows: list[dict] = []
    dom_cnt: Counter[str] = Counter()
    src_cnt: Counter[str] = Counter()
    total_chars = 0
    leaks = 0

    for dom, src, text in records:
        if LEAK_CHECK_RE.search(text):
            leaks += 1
            continue
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
        if h in seen:
            continue
        seen.add(h)
        final_rows.append({"messages": [{"role": "assistant", "content": text}]})
        dom_cnt[dom] += 1
        src_cnt[src.split("/")[0]] += 1
        total_chars += len(text)

    assert leaks == 0, f"ERROR: {leaks} chunks still matched leak regex!"
    out_jsonl = V5_DIR / "cpt_v5_massive.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    est_tokens = int(total_chars / 2.8)
    summary = {
        "num_chunks": len(final_rows),
        "total_chars": total_chars,
        "est_tokens": est_tokens,
        "size_mib": round(out_jsonl.stat().st_size / 1024 / 1024, 2),
        "leaks": leaks,
        "by_domain": dict(dom_cnt.most_common()),
        "by_source_group": dict(src_cnt.most_common()),
    }
    (V5_DIR / "cpt_v5_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== v5 MASSIVE CPT CORPUS SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
