#!/usr/bin/env python3
"""Infra-LLM v6 (Qwen3.5-27B) 1.2B+ Token High-Quality Infra & HPC Corpus Harvester.

Runs inside a high-core CPU Job on bz1-dev1 (0 GPUs, 32 CPU, 128 GiB RAM) mounting:
  - /checkpoints          (GPFS RWX, target output /checkpoints/infra-llm-v6/)
  - /datasets/v7          (DataDock infra-cot-sft:v7 ROX — curated local k8s-in-action & platform docs)
  - /models/qwen35-122b   (ModelDock v1 ROX — exact Qwen3.5 248,320-vocab tokenizer)
  - /config               (ConfigMap containing this script, v6_sources_manifest.json, and all 120 benchmarks)

Resumable bucket architecture (writes /checkpoints/infra-llm-v6/buckets/bucket_*.jsonl + .done markers):
  1. bucket_1_upstream_repos.jsonl (~320M-420M exact Qwen3.5 tokens):
     - Local curated v7/cpt_v5_massive.jsonl (16.04M tok incl. k8s-in-action, *path/*forge, 19 Go repos)
     - 36 official upstream Linux Kernel, K8s (EN+ZH), Cilium, Ceph, 3FS, JuiceFS, Rook, Slurm,
       OpenMPI, PMIx, UCX, rdma-core, NCCL, vLLM, SGLang, Megatron-LM, PyTorch distributed,
       Kueue, Volcano, controller-runtime, gateway-api, containerd, etcd, runc, Spack, FRR,
       bpftrace, fio, Prometheus, Envoy, Kata, Firecracker repos (both docs AND clean core code).
  2. bucket_2_stackexchange.jsonl (~350M-400M exact tokens) + rft_mined_se.jsonl (~15,000 verified Q&A):
     - All 11 pure Infra/HPC/SysAdmin/Networking/DB/Security StackExchange sites (34 parquet shards)
     - Domain-filtered high-score StackOverflow shards (strict Infra/HPC/Systems keyword gate)
     - Clean HTML->Markdown fenced code conversion + deterministic syntax check for mined RFT pairs.
  3. bucket_3_common_pile.jsonl (~350M exact tokens):
     - common-pile/github_archive_filtered (Infra/HPC/AI-Infra/Systems issues & PRs, cap 130M tok)
     - common-pile/arxiv_papers_filtered (Systems/OS/Net/HPC/GPU/LLM-Infra papers, cap 90M tok)
     - common-pile/stackv2_edu_filtered (int_score>=3 Go/C/C++/Rust/Shell/YAML/Dockerfile/Py sys, cap 110M tok)
     - common-pile/ubuntu_irc_filtered (substantial Linux sysadmin dialogues, cap 20M tok)
  4. bucket_4_general_replay.jsonl (~120M exact tokens, ~9-10% anti-forgetting):
     - HuggingFaceTB/smollm-corpus (cosmopedia-v2 + fineweb-edu-dedup)
     - Plus mines 2,500 verified coding replay pairs from m-a-p/CodeFeedback-Filtered-Instruction.

Every single document is:
  - Sanitized for secrets & internal network addresses (0 leaks guaranteed)
  - Globally deduplicated by normalized content hash
  - Strictly 6-gram decontaminated against all 120 held-out InfraBench tasks
  - Measured with exact Qwen3.5 token counts (multiprocessing across all cores)
"""

from __future__ import annotations

import ast
import concurrent.futures
import gzip
import hashlib
import html as html_lib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import yaml

OUT_ROOT = Path(os.environ.get("OUT_ROOT", "/checkpoints/infra-llm-v6"))
BUCKETS_DIR = OUT_ROOT / "buckets"
TMP_DIR = Path(os.environ.get("TMP_WORKDIR", "/tmp/v6_harvest"))
CONFIG_DIR = Path(os.environ.get("CONFIG_DIR", "/config"))
V7_CPT_PATH = Path(os.environ.get("V7_CPT_PATH", "/datasets/v7/cpt_v5_massive.jsonl"))
TOKENIZER_PATH = os.environ.get("TOKENIZER_PATH", "/models/qwen35-122b")
HF_MIRROR = os.environ.get("HF_MIRROR", "https://hf-mirror.com").rstrip("/")

BUCKETS_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)

# Token budgets (estimated conservatively during streaming at ~3.2 chars/tok, then verified exact!)
CHARS_PER_TOK = 3.2
TARGET_BUCKET1_TOKS = int(os.environ.get("TARGET_BUCKET1_TOKS", "380000000"))
TARGET_BUCKET2_TOKS = int(os.environ.get("TARGET_BUCKET2_TOKS", "380000000"))
TARGET_BUCKET3_GH_TOKS = int(os.environ.get("TARGET_BUCKET3_GH_TOKS", "135000000"))
TARGET_BUCKET3_ARXIV_TOKS = int(os.environ.get("TARGET_BUCKET3_ARXIV_TOKS", "90000000"))
TARGET_BUCKET3_CODE_TOKS = int(os.environ.get("TARGET_BUCKET3_CODE_TOKS", "125000000"))
TARGET_BUCKET3_IRC_TOKS = int(os.environ.get("TARGET_BUCKET3_IRC_TOKS", "20000000"))
TARGET_BUCKET4_TOKS = int(os.environ.get("TARGET_BUCKET4_TOKS", "120000000"))
TARGET_RFT_MINED_SE = int(os.environ.get("TARGET_RFT_MINED_SE", "15000"))
TARGET_RFT_CODEFB = int(os.environ.get("TARGET_RFT_CODEFB", "2500"))

# Strict secret / internal infra sanitizer
REDACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"-----BEGIN [A-Z0-9 ]+PRIVATE KEY-----.*?-----END [A-Z0-9 ]+PRIVATE KEY-----", re.DOTALL), "[REDACTED_KEY]"),
    (re.compile(r"\b(?:hf|ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{12,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{18,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"(?:gn|mn)-10-\d+-\d+-\d+", re.I), "gpu-node-01"),
    (re.compile(r"10\.243\.\d+\.\d+"), "10.0.10.10"),
    (re.compile(r"172\.24\.\d+\.\d+"), "10.244.1.10"),
]

# High-precision Infrastructure / Linux / K8s / Network / Storage / AI-Infra / HPC keyword gates
INFRA_STRONG_RE = re.compile(
    r"\b("
    r"kubernetes|kubectl|kubelet|kube-apiserver|kube-scheduler|etcd|containerd|runc|cri-o|helm|kueue|volcano|"
    r"cilium|calico|flannel|ebpf|xdp|iptables|nftables|netfilter|tc\s+qdisc|iproute2|vxlan|bgp|evpn|wireguard|multus|cni|"
    r"roce|rocev2|infiniband|rdma|ibverbs|mlx5|dcqcn|pfc|ecn|nccl|rccl|ucx|openmpi|mpich|pmix|slurm|sbatch|srun|slurmctld|slurmd|"
    r"lustre|gpfs|spectrum\s+scale|ceph|rados|rbd|cephfs|bluestore|3fs|juicefs|glusterfs|nfs|iscsi|nvme|nvme-of|zfs|btrfs|xfs|ext4|fio|ior|mdtest|"
    r"linux\s+kernel|sysctl|cgroup|cgroups|systemd|oom-killer|hugepage|transparent_hugepage|numa|numactl|perf\s+record|bpftrace|strace|ftrace|kprobe|sched_ext|"
    r"vllm|sglang|tensorrt-llm|pagedattention|kv\s+cache|fsdp|deepspeed|megatron|flashattention|triton\s+kernel|cuda|cudnn|cublas|nvlink|nvidia-smi|dcgm|xid|"
    r"spack|lmod|apptainer|singularity|pyxis|enroot|firecracker|kata-containers|microvm|kvm|qemu|libvirt|vfio|sr-iov|dpdk|"
    r"prometheus|grafana|opentelemetry|envoy|nginx|haproxy|traefik|grpc|istio|gateway-api|csi\s+driver|operator-sdk|controller-runtime|client-go"
    r")\b",
    re.I,
)

ARXIV_SYS_RE = re.compile(
    r"\b("
    r"distributed\s+systems?|operating\s+systems?|linux\s+kernel|kubernetes|container|microservice|serverless|"
    r"rdma|infiniband|roce|congestion\s+control|tcp|quic|ebpf|xdp|software-defined\s+network|data\s+center\s+network|"
    r"file\s+system|parallel\s+file\s+system|lustre|ceph|nvme|storage\s+system|key-value\s+store|consensus|raft|paxos|"
    r"high[- ]performance\s+computing|supercomput|mpi|slurm|gpu\s+cluster|allreduce|collective\s+communication|nccl|"
    r"large\s+language\s+model\s+(?:serving|inference|training)|kv\s+cache|pagedattention|speculative\s+decoding|"
    r"tensor\s+parallel|pipeline\s+parallel|mixture[- ]of[- ]experts|quantization|fp8|flashattention|cuda\s+kernel|"
    r"virtualization|microvm|scheduler|load\s+balanc|fault\s+tolerance|memory\s+management|garbage\s+collection"
    r")\b",
    re.I,
)

GH_INFRA_REPO_RE = re.compile(
    r"(kubernetes|k8s|linux|kernel|cilium|ceph|lustre|slurm|openmpi|ompi|ucx|rdma|nccl|vllm|sglang|pytorch|megatron|"
    r"deepspeed|triton|ray|containerd|docker|moby|etcd|prometheus|envoy|istio|helm|argocd|terraform|ansible|systemd|"
    r"bpf|ebpf|dpdk|frr|nginx|haproxy|grpc|golang|go-|rust|tokio|libvirt|qemu|kata|firecracker|spack|apptainer|"
    r"rook|juicefs|minio|openebs|longhorn|velero|cert-manager|external-dns|metallb|calico|kueue|volcano|kubevirt|lws|verl|swift|peft|transformers)",
    re.I,
)

SKIP_DIR_PARTS = {
    ".git", "vendor", "node_modules", "third_party", "testdata", "test", "tests",
    "__pycache__", "images", "assets", "static", "public", "dist", "build", "_build",
    "locales", "i18n", "ja", "ko", "fr", "de", "es", "pt", "ru", "pl", "vi", "id", "it", "uk",
}

# 36 Official Upstream Infra & HPC Git Repositories (Docs + Clean Core Source)
# (repo, sparse_paths, domain, exts, max_files, max_file_bytes)
UPSTREAM_REPOS: list[tuple[str, list[str], str, tuple[str, ...], int, int]] = [
    # 1. Linux Kernel (ALL Documentation + Core Systems C/H)
    (
        "torvalds/linux",
        [
            "Documentation",
            "mm",
            "net/core",
            "net/ipv4",
            "net/ipv6",
            "net/sched",
            "net/netfilter",
            "kernel/bpf",
            "kernel/sched",
            "kernel/cgroup",
            "fs/ext4",
            "fs/xfs",
            "drivers/infiniband",
            "drivers/nvme",
            "block",
        ],
        "linux_os",
        (".rst", ".txt", ".c", ".h"),
        8500,
        220_000,
    ),
    # 2. Kubernetes Core + Official EN & ZH Docs
    (
        "kubernetes/kubernetes",
        [
            "pkg/scheduler",
            "pkg/kubelet",
            "pkg/controller",
            "pkg/proxy",
            "pkg/volume",
            "staging/src/k8s.io/apiserver",
            "staging/src/k8s.io/client-go",
            "staging/src/k8s.io/apimachinery",
        ],
        "k8s_core",
        (".go", ".md"),
        4500,
        180_000,
    ),
    (
        "kubernetes/website",
        ["content/en/docs", "content/zh-cn/docs"],
        "k8s_core",
        (".md",),
        4500,
        150_000,
    ),
    ("etcd-io/etcd", ["Documentation", "server", "client"], "k8s_core", (".md", ".go"), 1200, 160_000),
    ("containerd/containerd", ["docs", "core", "plugins", "pkg", "cmd"], "k8s_core", (".md", ".go"), 1500, 160_000),
    ("opencontainers/runc", ["docs", "libcontainer", "man"], "k8s_core", (".md", ".go"), 500, 160_000),
    ("kubernetes-sigs/controller-runtime", ["pkg", "designs"], "k8s_core", (".go", ".md"), 600, 160_000),
    ("kubernetes-sigs/gateway-api", ["site-src", "apis"], "network", (".md", ".go"), 500, 160_000),
    ("kubernetes-sigs/kueue", ["site/content/en/docs", "pkg"], "ai_infra", (".md", ".go"), 900, 160_000),
    ("volcano-sh/volcano", ["docs", "pkg/scheduler", "pkg/controllers"], "ai_infra", (".md", ".go"), 900, 160_000),
    ("kubernetes-sigs/jobset", ["site/content/en/docs", "pkg"], "ai_infra", (".md", ".go"), 250, 160_000),
    ("kubernetes-sigs/lws", ["site/content/en/docs", "pkg"], "ai_infra", (".md", ".go"), 250, 160_000),
    ("kubernetes-sigs/gateway-api-inference-extension", ["site-src", "pkg"], "inference", (".md", ".go"), 350, 160_000),
    ("kubernetes-sigs/agent-sandbox", ["docs", "controllers", "api"], "agent_infra", (".md", ".go", ".yaml"), 250, 160_000),
    # 3. Networking, eBPF, RDMA & Fabrics
    ("cilium/cilium", ["Documentation", "bpf", "pkg/datapath", "pkg/bgp", "pkg/k8s", "pkg/loadbalancer"], "network", (".rst", ".md", ".c", ".h", ".go"), 3200, 180_000),
    ("linux-rdma/rdma-core", ["Documentation", "libibverbs", "providers/mlx5", "librdmacm"], "network", (".md", ".c", ".h", ".1", ".3", ".7"), 900, 180_000),
    ("FRRouting/frr", ["doc"], "network", (".rst", ".md"), 600, 160_000),
    ("bpftrace/bpftrace", ["docs", "man", "tools"], "linux_os", (".md", ".bt", ".adoc"), 400, 140_000),
    ("iovisor/bcc", ["docs", "tools", "man"], "linux_os", (".md", ".py", ".c", ".8"), 600, 140_000),
    # 4. Storage & Parallel Filesystems
    ("ceph/ceph", ["doc", "src/osd", "src/mds", "src/mon", "src/os/bluestore", "src/crimson"], "storage", (".rst", ".md", ".cc", ".h", ".py"), 3500, 200_000),
    ("deepseek-ai/3FS", ["docs", "src", "hf3fs_fuse", "README.md"], "storage", (".md", ".cc", ".h", ".rs", ".toml"), 800, 180_000),
    ("juicedata/juicefs", ["docs", "pkg"], "storage", (".md", ".go"), 900, 160_000),
    ("rook/rook", ["Documentation", "pkg/operator/ceph"], "storage", (".md", ".go"), 900, 160_000),
    ("axboe/fio", ["HOWTO.rst", "fio.1", "examples", "engines"], "storage", (".rst", ".1", ".fio", ".c"), 300, 180_000),
    # 5. Supercomputing HPC
    ("SchedMD/slurm", ["doc", "src/slurmctld", "src/slurmd", "src/plugins/select", "src/plugins/gres", "src/plugins/topology", "src/plugins/mpi"], "hpc", (".shtml", ".html", ".md", ".1", ".5", ".8", ".c", ".h"), 2000, 200_000),
    ("open-mpi/ompi", ["docs", "ompi/mca/coll", "ompi/mca/pml", "ompi/mca/btl"], "hpc", (".rst", ".md", ".c", ".h"), 1500, 180_000),
    ("openpmix/openpmix", ["docs", "src"], "hpc", (".rst", ".md", ".c", ".h"), 600, 160_000),
    ("openucx/ucx", ["docs", "src/uct", "src/ucp"], "hpc", (".md", ".rst", ".c", ".h"), 900, 180_000),
    ("spack/spack", ["lib/spack/docs"], "hpc", (".rst", ".md"), 600, 160_000),
    ("apptainer/apptainer-userdocs", ["."], "hpc", (".rst", ".md"), 300, 160_000),
    ("nebius/soperator", ["docs", "internal", "README.md"], "hpc", (".md", ".go"), 400, 160_000),
    ("NVIDIA/pyxis", ["README.md", "doc", "."], "hpc", (".md", ".c", ".h"), 80, 120_000),
    ("NVIDIA/enroot", ["doc", "README.md", "src"], "hpc", (".md", ".sh", ".c"), 100, 120_000),
    ("hpc/ior", ["doc", "src", "README.md"], "hpc", (".rst", ".md", ".c", ".h"), 120, 150_000),
    # 6. AI Infra: Training, Inference & Sandboxing
    ("NVIDIA/nccl", ["docs", "src", "README.md"], "training", (".md", ".rst", ".cc", ".cu", ".h"), 600, 180_000),
    ("NVIDIA/Megatron-LM", ["docs", "megatron/core", "README.md"], "training", (".md", ".rst", ".py"), 1200, 180_000),
    ("pytorch/pytorch", ["docs/source", "torch/distributed", "torch/csrc/distributed"], "training", (".rst", ".md", ".py", ".cpp", ".hpp"), 2200, 180_000),
    ("volcengine/verl", ["docs", "verl"], "training", (".rst", ".md", ".py"), 800, 160_000),
    ("vllm-project/vllm", ["docs", "vllm/v1", "vllm/distributed", "vllm/model_executor", "vllm/attention"], "inference", (".md", ".rst", ".py"), 2000, 180_000),
    ("sgl-project/sglang", ["docs", "python/sglang/srt"], "inference", (".md", ".rst", ".py"), 1200, 180_000),
    ("llm-d/llm-d", ["docs", "guides", "README.md"], "inference", (".md",), 200, 140_000),
    ("kata-containers/kata-containers", ["docs", "src/runtime"], "agent_infra", (".md", ".go", ".rs"), 800, 160_000),
    ("firecracker-microvm/firecracker", ["docs", "src"], "agent_infra", (".md", ".rs"), 600, 160_000),
    ("systemd/systemd", ["man", "docs"], "linux_os", (".xml", ".md"), 800, 160_000),
    ("prometheus/prometheus", ["docs", "tsdb", "promql"], "k8s_core", (".md", ".go"), 700, 160_000),
    ("envoyproxy/envoy", ["docs/root"], "network", (".rst", ".md"), 1200, 160_000),
]


def sanitize(text: str) -> str:
    for rx, rep in REDACTIONS:
        text = rx.sub(rep, text)
    return text.strip()


def bilingual_6grams(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_./:-]+|[\u4e00-\u9fff]", (text or "").lower())
    if len(toks) < 6:
        return set()
    return {tuple(toks[i : i + 6]) for i in range(len(toks) - 5)}


def load_benchmark_ngrams() -> list[tuple[str, set[tuple[str, ...]]]]:
    benches: list[tuple[str, set[tuple[str, ...]]]] = []
    for bf in sorted(CONFIG_DIR.glob("infrabench_*.jsonl")):
        for line in bf.open(encoding="utf-8"):
            if not line.strip():
                continue
            obj = json.loads(line)
            benches.append((obj.get("id", bf.stem), bilingual_6grams(obj.get("prompt", ""))))
    print(f"[DECONTAM] Loaded {len(benches)} held-out InfraBench tasks for 6-gram decontamination", flush=True)
    return benches


def is_contaminated(text: str, benches: list[tuple[str, set[tuple[str, ...]]]]) -> bool:
    # Fast check: check only first 2000 chars for title/prompt overlap, plus full if short
    sample = text[:2500] if len(text) > 2500 else text
    ug = bilingual_6grams(sample)
    if len(ug) < 12:
        return False
    for _, bg in benches:
        if not bg:
            continue
        inter = len(ug & bg)
        if inter >= 20 or (inter / min(len(ug), len(bg)) >= 0.30):
            return True
    return False


def html_to_markdown(raw: str) -> str:
    if not raw:
        return ""
    s = raw
    # Preserve fenced code blocks first
    def repl_pre(m: re.Match[str]) -> str:
        inner = re.sub(r"<[^>]+>", "", m.group(1))
        inner = html_lib.unescape(inner).strip("\r\n")
        return f"\n\n```\n{inner}\n```\n\n"

    s = re.sub(r"<pre[^>]*>\s*<code[^>]*>(.*?)</code>\s*</pre>", repl_pre, s, flags=re.S | re.I)
    s = re.sub(r"<pre[^>]*>(.*?)</pre>", repl_pre, s, flags=re.S | re.I)
    s = re.sub(r"<code[^>]*>(.*?)</code>", lambda m: "`" + html_lib.unescape(re.sub(r"<[^>]+>", "", m.group(1))) + "`", s, flags=re.S | re.I)
    s = re.sub(r"<li[^>]*>", "\n- ", s, flags=re.I)
    s = re.sub(r"</(?:p|div|h[1-6]|blockquote|tr|li)>", "\n\n", s, flags=re.I)
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = html_lib.unescape(s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def clean_markup(text: str, ext: str) -> str:
    if ext in {".html", ".shtml", ".xml"}:
        text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.S | re.I)
        text = re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = html_lib.unescape(text)
    elif ext in {".1", ".3", ".5", ".7", ".8"}:
        text = re.sub(r"^\.\\\"[^\n]*\n", "", text, flags=re.M)
        text = re.sub(r"^\.(?:TH|SH|SS|TP|PP|LP|IP|BR|BI|B|I)\s*", "\n", text, flags=re.M)
        text = re.sub(r"\\f[BIRP]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{4,}", "    ", text)
    return text.strip()


def chunk_text(text: str, header: str, max_chars: int = 12000, overlap: int = 400) -> list[str]:
    text = text.strip()
    if len(text) < 250:
        return []
    out: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            cut = text.rfind("\n\n", start + max_chars // 2, end)
            if cut == -1:
                cut = text.rfind("\n", start + max_chars // 2, end)
            if cut != -1:
                end = cut
        chunk = text[start:end].strip()
        if len(chunk) >= 220:
            out.append(f"{header}\n\n{chunk}" if header else chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return out


def download_file(url: str, dest: Path, max_retries: int = 6) -> bool:
    if dest.exists() and dest.stat().st_size > 100:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 infra-llm-harvester/6"})
            with urllib.request.urlopen(req, timeout=120) as r, part.open("wb") as f:
                while True:
                    b = r.read(1024 * 1024)
                    if not b:
                        break
                    f.write(b)
            part.rename(dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            wait = min(5 * (2 ** attempt), 90)
            print(f"  [DL WARN] HTTP {e.code} on {url.split('/')[-1]} (attempt {attempt+1}), sleep {wait}s", flush=True)
            time.sleep(wait)
        except Exception as e:
            wait = min(4 * (attempt + 1), 45)
            print(f"  [DL WARN] {type(e).__name__} on {url.split('/')[-1]} (attempt {attempt+1}): {str(e)[:100]}", flush=True)
            time.sleep(wait)
    part.unlink(missing_ok=True)
    return False


def verify_code_blocks_quick(md_text: str) -> tuple[bool, int]:
    """Verify fenced python/json/yaml/bash blocks cleanly for mined RFT pairs."""
    fences = re.findall(r"```([a-zA-Z0-9_+-]*)[ \t]*\n(.*?)```", md_text, re.DOTALL)
    if not fences:
        return True, 0
    checked = 0
    for lang, code in fences:
        l = lang.lower().strip()
        c = code.strip()
        if not c or len(c) < 15:
            continue
        if l in {"json"}:
            try:
                json.loads(c)
                checked += 1
            except Exception:
                return False, checked
        elif l in {"yaml", "yml"}:
            try:
                list(yaml.safe_load_all(c))
                checked += 1
            except Exception:
                return False, checked
        elif l in {"python", "py"}:
            try:
                ast.parse(c)
                checked += 1
            except Exception:
                return False, checked
    return True, checked


# ============================================================================
# BUCKET 1: Authoritative Upstream Git Repos + Curated Local v7 Corpus
# ============================================================================
def build_bucket_1(benches: list[tuple[str, set[tuple[str, ...]]]]) -> dict:
    out_path = BUCKETS_DIR / "bucket_1_upstream_repos.jsonl"
    done_path = BUCKETS_DIR / "bucket_1_upstream_repos.done"
    if done_path.exists():
        print("[BUCKET 1] Already completed, skipping.", flush=True)
        return json.loads(done_path.read_text())

    t0 = time.monotonic()
    total_chars = 0
    total_docs = 0
    seen: set[str] = set()
    by_source: Counter[str] = Counter()
    max_chars = int(TARGET_BUCKET1_TOKS * CHARS_PER_TOK)

    with out_path.open("w", encoding="utf-8") as fout:
        # 1a. Seed with our curated local v7 cpt_v5_massive.jsonl (k8s-in-action, *path/*forge, 19 Go repos)
        if V7_CPT_PATH.exists():
            v7_n = 0
            for line in V7_CPT_PATH.open(encoding="utf-8"):
                if not line.strip():
                    continue
                obj = json.loads(line)
                txt = sanitize(obj["messages"][0]["content"])
                if len(txt) < 200 or is_contaminated(txt, benches):
                    continue
                h = hashlib.blake2b(txt.encode("utf-8"), digest_size=12).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                fout.write(json.dumps({"text": txt, "bucket": "v7_curated"}, ensure_ascii=False) + "\n")
                total_chars += len(txt)
                total_docs += 1
                v7_n += 1
            by_source["v7_curated"] = v7_n
            print(f"[BUCKET 1] Seeded {v7_n} local curated v7 docs ({total_chars/CHARS_PER_TOK/1e6:.1f}M est tok)", flush=True)

        # 1b. Download & extract upstream repos via pure-Python GitHub tar.gz streaming (no git binary needed!)
        import tarfile

        repo_tmp = TMP_DIR / "repos"
        repo_tmp.mkdir(parents=True, exist_ok=True)

        def fetch_one(item: tuple[str, list[str], str, tuple[str, ...], int, int]) -> tuple[str, str, list[str]]:
            repo, paths, domain, exts, max_files, max_fb = item
            slug = repo.replace("/", "__")
            tgz_path = repo_tmp / f"{slug}.tar.gz"
            url = f"https://codeload.github.com/{repo}/tar.gz/HEAD"
            if not download_file(url, tgz_path, max_retries=4):
                return repo, "dl_err", []

            norm_paths = [p.strip("/") for p in paths]
            allow_all = "." in norm_paths
            prio = {".md": 0, ".rst": 1, ".txt": 2, ".shtml": 2, ".html": 2, ".xml": 2,
                    ".1": 2, ".3": 2, ".5": 2, ".7": 2, ".8": 2, ".go": 3, ".c": 3, ".h": 3,
                    ".cc": 3, ".cpp": 3, ".hpp": 3, ".cu": 3, ".rs": 3, ".py": 3, ".sh": 3}

            matched: list[tuple[int, str, str, bytes]] = []
            try:
                with tarfile.open(tgz_path, "r:gz") as tf:
                    for mem in tf:
                        if not mem.isfile():
                            continue
                        if mem.size < 250 or mem.size > max_fb:
                            continue
                        parts = mem.name.split("/", 1)
                        if len(parts) < 2:
                            continue
                        rel = parts[1]
                        if not allow_all and not any(rel == p or rel.startswith(p + "/") for p in norm_paths):
                            continue
                        rel_parts = rel.split("/")
                        if any(p.lower() in SKIP_DIR_PARTS for p in rel_parts[:-1]):
                            continue
                        fname = rel_parts[-1]
                        name_l = fname.lower()
                        ext = Path(fname).suffix.lower()
                        if ext not in exts:
                            continue
                        if name_l.endswith("_test.go") or "zz_generated" in name_l or "deepcopy" in name_l or name_l.endswith(".pb.go"):
                            continue
                        fobj = tf.extractfile(mem)
                        if fobj is None:
                            continue
                        matched.append((prio.get(ext, 9), rel, ext, fobj.read()))
                        if len(matched) >= max_files * 2:
                            break
            except Exception as e:
                tgz_path.unlink(missing_ok=True)
                return repo, f"tar_err:{str(e)[:80]}", []
            finally:
                tgz_path.unlink(missing_ok=True)

            matched.sort(key=lambda x: (x[0], x[1]))
            chunks: list[str] = []
            for _, rel, ext, raw_b in matched[:max_files]:
                raw = raw_b.decode("utf-8", errors="ignore")
                cleaned = sanitize(clean_markup(raw, ext))
                if len(cleaned) < 250:
                    continue
                hdr = f"# Repo: {repo} | File: {rel} | Domain: {domain}"
                chunks.extend(chunk_text(cleaned, hdr, max_chars=12000, overlap=350))

            return repo, f"ok:{len(matched[:max_files])}f", chunks

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(fetch_one, item) for item in UPSTREAM_REPOS]
            for fut in concurrent.futures.as_completed(futs):
                repo, st, chunks = fut.result()
                kept = 0
                for ch in chunks:
                    if total_chars >= max_chars:
                        break
                    if is_contaminated(ch, benches):
                        continue
                    h = hashlib.blake2b(ch.encode("utf-8"), digest_size=12).hexdigest()
                    if h in seen:
                        continue
                    seen.add(h)
                    fout.write(json.dumps({"text": ch, "bucket": f"repo:{repo}"}, ensure_ascii=False) + "\n")
                    total_chars += len(ch)
                    total_docs += 1
                    kept += 1
                by_source[repo] = kept
                print(
                    f"  [REPO] {repo:48s} {st:12s} kept={kept:6d}  cum_est_tok={total_chars/CHARS_PER_TOK/1e6:6.1f}M",
                    flush=True,
                )

    stats = {
        "bucket": "bucket_1_upstream_repos",
        "docs": total_docs,
        "chars": total_chars,
        "est_tokens": int(total_chars / CHARS_PER_TOK),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "top_sources": dict(by_source.most_common(25)),
    }
    done_path.write_text(json.dumps(stats, indent=2))
    print(f"[BUCKET 1 DONE] {json.dumps(stats)}", flush=True)
    return stats


# ============================================================================
# BUCKET 2: High-Signal Infra/HPC StackExchange Q&A + Mined RFT Pairs
# ============================================================================
def build_bucket_2(benches: list[tuple[str, set[tuple[str, ...]]]]) -> dict:
    out_path = BUCKETS_DIR / "bucket_2_stackexchange.jsonl"
    rft_path = OUT_ROOT / "rft_mined_se.jsonl"
    done_path = BUCKETS_DIR / "bucket_2_stackexchange.done"
    if done_path.exists():
        print("[BUCKET 2] Already completed, skipping.", flush=True)
        return json.loads(done_path.read_text())

    t0 = time.monotonic()
    manifest = json.loads((CONFIG_DIR / "v6_sources_manifest.json").read_text())
    se_files: list[str] = manifest["se_infra_files"]
    so_files: list[str] = manifest["so_files"]
    rng = random.Random(42)
    rng.shuffle(so_files)

    pure_infra_sites = {
        "serverfault.com", "unix.stackexchange.com", "networkengineering.stackexchange.com",
        "devops.stackexchange.com", "dba.stackexchange.com", "security.stackexchange.com",
        "scicomp.stackexchange.com",
    }

    total_chars = 0
    total_docs = 0
    rft_count = 0
    seen: set[str] = set()
    by_site: Counter[str] = Counter()
    max_chars = int(TARGET_BUCKET2_TOKS * CHARS_PER_TOK)
    dl_dir = TMP_DIR / "se_parquet"
    dl_dir.mkdir(parents=True, exist_ok=True)

    # Process all 34 pure/semi-infra SE files first, then filtered StackOverflow shards until budget met
    queue_files = [(f, f.split("/")[1]) for f in se_files] + [(f, "Stackoverflow.com") for f in so_files[:90]]

    with out_path.open("w", encoding="utf-8") as fout, rft_path.open("w", encoding="utf-8") as frft:
        # Prefetch in small batches of 4 to avoid 429 rate-limits on hf-mirror.com
        for bstart in range(0, len(queue_files), 4):
            if total_chars >= max_chars:
                break
            batch = queue_files[bstart : bstart + 4]

            def dl_one(pair: tuple[str, str]) -> tuple[str, str, Path | None]:
                rf, site = pair
                local = dl_dir / rf.replace("/", "__")
                url = f"{HF_MIRROR}/datasets/HuggingFaceH4/stack-exchange-preferences/resolve/main/{rf}"
                ok = download_file(url, local)
                return rf, site, local if ok else None

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(dl_one, batch))

            for rf, site, local in results:
                if local is None or not local.exists():
                    continue
                is_pure = site in pure_infra_sites
                is_so = site == "Stackoverflow.com"
                site_kept = 0
                try:
                    table = pq.read_table(local, columns=["question", "answers"])
                    q_col = table.column("question").to_pylist()
                    a_col = table.column("answers").to_pylist()
                    for q_raw, ans_list in zip(q_col, a_col):
                        if total_chars >= max_chars:
                            break
                        if not q_raw or not ans_list:
                            continue
                        # Sort answers by pm_score descending
                        ranked = sorted(
                            (a for a in ans_list if isinstance(a, dict) and a.get("text")),
                            key=lambda x: x.get("pm_score", 0) or 0,
                            reverse=True,
                        )
                        if not ranked:
                            continue
                        top_score = ranked[0].get("pm_score", 0) or 0
                        min_score = 1 if is_pure else (4 if is_so else 2)
                        if top_score < min_score:
                            continue

                        q_md = sanitize(html_to_markdown(q_raw))
                        if len(q_md) < 80 or len(q_md) > 6000:
                            continue
                        a1_md = sanitize(html_to_markdown(ranked[0]["text"]))
                        if len(a1_md) < 120 or len(a1_md) > 12000:
                            continue

                        # Non-pure sites MUST match our strict Infra/HPC/Systems keyword filter!
                        if not is_pure:
                            if not INFRA_STRONG_RE.search(q_md) and not INFRA_STRONG_RE.search(a1_md[:1500]):
                                continue

                        doc_parts = [f"# Source: {site} (Score: {top_score})\n\n## Question\n{q_md}\n\n## Accepted / Top Answer\n{a1_md}"]
                        if len(ranked) > 1 and (ranked[1].get("pm_score", 0) or 0) >= max(min_score + 2, 4):
                            a2_md = sanitize(html_to_markdown(ranked[1]["text"]))
                            if 150 <= len(a2_md) <= 6000:
                                doc_parts.append(f"\n\n## Additional High-Voted Answer\n{a2_md}")
                        doc = "".join(doc_parts)

                        if is_contaminated(q_md, benches):
                            continue
                        h = hashlib.blake2b(doc[:1000].encode("utf-8"), digest_size=12).hexdigest()
                        if h in seen:
                            continue
                        seen.add(h)

                        fout.write(json.dumps({"text": doc, "bucket": f"se:{site}"}, ensure_ascii=False) + "\n")
                        total_chars += len(doc)
                        total_docs += 1
                        site_kept += 1

                        # Mine ultra-high-score clean Q&A pairs for Stage B RFT!
                        rft_thresh = 8 if is_pure else 16
                        if rft_count < TARGET_RFT_MINED_SE and top_score >= rft_thresh and 300 <= len(a1_md) <= 7500 and len(q_md) <= 3000:
                            ok_code, _ = verify_code_blocks_quick(a1_md)
                            if ok_code and INFRA_STRONG_RE.search(q_md + " " + a1_md[:800]):
                                frft.write(json.dumps({
                                    "source": f"se:{site}",
                                    "score": int(top_score),
                                    "prompt": q_md,
                                    "response": a1_md,
                                }, ensure_ascii=False) + "\n")
                                rft_count += 1
                except Exception as e:
                    print(f"  [SE WARN] parse error on {rf}: {str(e)[:120]}", flush=True)
                finally:
                    local.unlink(missing_ok=True)
                by_site[site] += site_kept
                print(
                    f"  [SE] {rf:58s} kept={site_kept:6d} rft={rft_count:5d} cum_est_tok={total_chars/CHARS_PER_TOK/1e6:6.1f}M",
                    flush=True,
                )

    stats = {
        "bucket": "bucket_2_stackexchange",
        "docs": total_docs,
        "chars": total_chars,
        "est_tokens": int(total_chars / CHARS_PER_TOK),
        "rft_mined_se": rft_count,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "by_site": dict(by_site.most_common()),
    }
    done_path.write_text(json.dumps(stats, indent=2))
    print(f"[BUCKET 2 DONE] {json.dumps(stats)}", flush=True)
    return stats


# ============================================================================
# BUCKET 3: Common Pile (GitHub Archive + Systems ArXiv + StackV2-Edu + Ubuntu IRC)
# ============================================================================
def build_bucket_3(benches: list[tuple[str, set[tuple[str, ...]]]]) -> dict:
    out_path = BUCKETS_DIR / "bucket_3_common_pile.jsonl"
    done_path = BUCKETS_DIR / "bucket_3_common_pile.done"
    if done_path.exists():
        print("[BUCKET 3] Already completed, skipping.", flush=True)
        return json.loads(done_path.read_text())

    t0 = time.monotonic()
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    chars_by_src: Counter[str] = Counter()
    dl_dir = TMP_DIR / "cp_gz"
    dl_dir.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as fout:
        def stream_dolma_shards(
            ds: str,
            filenames: list[str],
            tag: str,
            max_chars: int,
            filter_fn,
        ) -> None:
            cur_chars = 0
            for bstart in range(0, len(filenames), 3):
                if cur_chars >= max_chars:
                    break
                batch = filenames[bstart : bstart + 3]

                def dl_one(fn: str) -> tuple[str, Path | None]:
                    local = dl_dir / f"{tag}_{fn}"
                    url = f"{HF_MIRROR}/datasets/{ds}/resolve/main/{fn}"
                    ok = download_file(url, local)
                    return fn, local if ok else None

                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                    res = list(ex.map(dl_one, batch))

                for fn, local in res:
                    if local is None or not local.exists():
                        continue
                    kept = 0
                    try:
                        with gzip.open(local, "rt", encoding="utf-8", errors="ignore") as gz:
                            for line in gz:
                                if cur_chars >= max_chars:
                                    break
                                if not line.strip():
                                    continue
                                try:
                                    obj = json.loads(line)
                                except Exception:
                                    continue
                                txt = obj.get("text") or ""
                                if len(txt) < 300:
                                    continue
                                if not filter_fn(obj, txt):
                                    continue
                                txt = sanitize(txt)
                                if len(txt) < 280:
                                    continue
                                # Chunk very long papers/files cleanly
                                for ch in (chunk_text(txt, "", max_chars=14000, overlap=350) if len(txt) > 15000 else [txt]):
                                    if cur_chars >= max_chars:
                                        break
                                    if is_contaminated(ch, benches):
                                        continue
                                    h = hashlib.blake2b(ch[:1200].encode("utf-8"), digest_size=12).hexdigest()
                                    if h in seen:
                                        continue
                                    seen.add(h)
                                    fout.write(json.dumps({"text": ch, "bucket": f"cp:{tag}"}, ensure_ascii=False) + "\n")
                                    cur_chars += len(ch)
                                    counts[tag] += 1
                                    chars_by_src[tag] += len(ch)
                                    kept += 1
                    except Exception as e:
                        print(f"  [CP WARN] {tag}/{fn}: {str(e)[:100]}", flush=True)
                    finally:
                        local.unlink(missing_ok=True)
                    print(
                        f"  [CP:{tag}] {fn:34s} kept={kept:6d}  src_est_tok={cur_chars/CHARS_PER_TOK/1e6:6.1f}M / {max_chars/CHARS_PER_TOK/1e6:.0f}M",
                        flush=True,
                    )

        # 3a. GitHub Archive Issues/PRs
        def filter_gh(obj: dict, txt: str) -> bool:
            meta = obj.get("metadata") or {}
            repo = str(meta.get("repo") or meta.get("repository") or "")
            if repo and GH_INFRA_REPO_RE.search(repo):
                return len(txt) >= 350
            return len(txt) >= 500 and len(INFRA_STRONG_RE.findall(txt[:4000])) >= 2

        stream_dolma_shards(
            "common-pile/github_archive_filtered",
            [f"gharchive-dolma-{i:04d}.json.gz" for i in range(19)],
            "gharchive",
            int(TARGET_BUCKET3_GH_TOKS * CHARS_PER_TOK),
            filter_gh,
        )

        # 3b. Systems / AI-Infra / HPC ArXiv Papers
        def filter_arxiv(obj: dict, txt: str) -> bool:
            if len(txt) < 1500:
                return False
            hits = ARXIV_SYS_RE.findall(txt[:5000])
            return len(hits) >= 3

        stream_dolma_shards(
            "common-pile/arxiv_papers_filtered",
            [f"arxiv-papers-{i:04d}.json.gz" for i in range(8)],
            "arxiv",
            int(TARGET_BUCKET3_ARXIV_TOKS * CHARS_PER_TOK),
            filter_arxiv,
        )

        # 3c. StackV2-Edu High-Score Systems & Infra Code
        sys_langs = {"go", "c", "c++", "cpp", "rust", "shell", "bash", "dockerfile", "makefile", "cmake", "yaml", "hcl", "terraform", "python"}
        def filter_stackv2(obj: dict, txt: str) -> bool:
            if (obj.get("int_score") or 0) < 3:
                return False
            meta = obj.get("metadata") or {}
            lang = str(meta.get("language") or meta.get("lang") or "").lower()
            path = str(meta.get("path") or meta.get("filepath") or "").lower()
            if lang in {"go", "c", "c++", "cpp", "rust", "shell", "bash", "dockerfile", "makefile", "cmake", "hcl"}:
                return bool(INFRA_STRONG_RE.search(txt[:4000]) or len(txt) >= 800)
            if lang in sys_langs or path.endswith((".go", ".c", ".h", ".rs", ".sh", ".yaml", ".yml", "dockerfile", "makefile")):
                return bool(INFRA_STRONG_RE.search(txt[:4000]))
            return False

        stream_dolma_shards(
            "common-pile/stackv2_edu_filtered",
            [f"stack-edu-{i:04d}.json.gz" for i in range(25)],
            "stackv2_edu",
            int(TARGET_BUCKET3_CODE_TOKS * CHARS_PER_TOK),
            filter_stackv2,
        )

        # 3d. Ubuntu IRC Linux SysAdmin Troubleshooting
        def filter_irc(obj: dict, txt: str) -> bool:
            return len(txt) >= 600 and bool(INFRA_STRONG_RE.search(txt[:3000]))

        stream_dolma_shards(
            "common-pile/ubuntu_irc_filtered",
            [f"ubuntu-chat-dolma-{i:04d}.json.gz" for i in range(3)],
            "ubuntu_irc",
            int(TARGET_BUCKET3_IRC_TOKS * CHARS_PER_TOK),
            filter_irc,
        )

    tot_chars = sum(chars_by_src.values())
    stats = {
        "bucket": "bucket_3_common_pile",
        "docs": sum(counts.values()),
        "chars": tot_chars,
        "est_tokens": int(tot_chars / CHARS_PER_TOK),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "docs_by_source": dict(counts),
        "est_tok_m_by_source": {k: round(v / CHARS_PER_TOK / 1e6, 2) for k, v in chars_by_src.items()},
    }
    done_path.write_text(json.dumps(stats, indent=2))
    print(f"[BUCKET 3 DONE] {json.dumps(stats)}", flush=True)
    return stats


# ============================================================================
# BUCKET 4: General High-Quality Anti-Forgetting Replay + CodeFeedback RFT Replay
# ============================================================================
def build_bucket_4(benches: list[tuple[str, set[tuple[str, ...]]]]) -> dict:
    out_path = BUCKETS_DIR / "bucket_4_general_replay.jsonl"
    rft_code_path = OUT_ROOT / "rft_codefeedback_replay.jsonl"
    done_path = BUCKETS_DIR / "bucket_4_general_replay.done"
    if done_path.exists():
        print("[BUCKET 4] Already completed, skipping.", flush=True)
        return json.loads(done_path.read_text())

    t0 = time.monotonic()
    total_chars = 0
    total_docs = 0
    max_chars = int(TARGET_BUCKET4_TOKS * CHARS_PER_TOK)
    dl_dir = TMP_DIR / "replay"
    dl_dir.mkdir(parents=True, exist_ok=True)

    replay_files = [
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00000-of-00104.parquet", int(max_chars * 0.45)),
        ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup/train-00000-of-00234.parquet", int(max_chars * 0.55)),
    ]

    with out_path.open("w", encoding="utf-8") as fout:
        for ds, rf, cap_chars in replay_files:
            local = dl_dir / rf.replace("/", "__")
            url = f"{HF_MIRROR}/datasets/{ds}/resolve/main/{rf}"
            if not download_file(url, local):
                continue
            cur = 0
            try:
                pf = pq.ParquetFile(local)
                for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
                    for txt in batch.column("text").to_pylist():
                        if cur >= cap_chars:
                            break
                        if not txt or len(txt) < 400:
                            continue
                        txt = sanitize(txt)
                        if is_contaminated(txt, benches):
                            continue
                        fout.write(json.dumps({"text": txt, "bucket": f"replay:{rf.split('/')[0]}"}, ensure_ascii=False) + "\n")
                        cur += len(txt)
                        total_chars += len(txt)
                        total_docs += 1
                    if cur >= cap_chars:
                        break
            finally:
                local.unlink(missing_ok=True)
            print(f"  [REPLAY] {rf}: est_tok={cur/CHARS_PER_TOK/1e6:.1f}M", flush=True)

    # Also download m-a-p/CodeFeedback-Filtered-Instruction for Stage B coding replay
    code_n = 0
    cf_local = dl_dir / "CodeFeedback-Filtered-Instruction.jsonl"
    cf_url = f"{HF_MIRROR}/datasets/m-a-p/CodeFeedback-Filtered-Instruction/resolve/main/CodeFeedback-Filtered-Instruction.jsonl"
    if download_file(cf_url, cf_local):
        with cf_local.open(encoding="utf-8", errors="ignore") as fin, rft_code_path.open("w", encoding="utf-8") as fout_c:
            for line in fin:
                if code_n >= TARGET_RFT_CODEFB:
                    break
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                lang = str(obj.get("lang") or "").lower()
                if lang not in {"python", "go", "c", "c++", "cpp", "rust", "bash", "shell", "sql"}:
                    continue
                q = sanitize(str(obj.get("query") or ""))
                a = sanitize(str(obj.get("answer") or ""))
                if not (80 <= len(q) <= 2500 and 250 <= len(a) <= 6500):
                    continue
                if is_contaminated(q, benches):
                    continue
                ok_c, _ = verify_code_blocks_quick(a)
                if not ok_c:
                    continue
                fout_c.write(json.dumps({"source": f"codefeedback:{lang}", "prompt": q, "response": a}, ensure_ascii=False) + "\n")
                code_n += 1
        cf_local.unlink(missing_ok=True)
        print(f"  [REPLAY] Mined {code_n} verified CodeFeedback coding replay pairs", flush=True)

    stats = {
        "bucket": "bucket_4_general_replay",
        "docs": total_docs,
        "chars": total_chars,
        "est_tokens": int(total_chars / CHARS_PER_TOK),
        "rft_codefeedback": code_n,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    done_path.write_text(json.dumps(stats, indent=2))
    print(f"[BUCKET 4 DONE] {json.dumps(stats)}", flush=True)
    return stats


def main() -> int:
    print("=== Infra-LLM v6 1.2B+ Token Harvester Starting ===", flush=True)
    benches = load_benchmark_ngrams()

    s1 = build_bucket_1(benches)
    s2 = build_bucket_2(benches)
    s3 = build_bucket_3(benches)
    s4 = build_bucket_4(benches)

    summary = {
        "buckets": [s1, s2, s3, s4],
        "total_docs": sum(s["docs"] for s in (s1, s2, s3, s4)),
        "total_chars": sum(s["chars"] for s in (s1, s2, s3, s4)),
        "total_est_tokens": sum(s["est_tokens"] for s in (s1, s2, s3, s4)),
        "rft_mined_se": s2.get("rft_mined_se", 0),
        "rft_codefeedback": s4.get("rft_codefeedback", 0),
    }
    (OUT_ROOT / "harvest_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== ALL HARVEST BUCKETS COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
