#!/usr/bin/env python3
"""Bucket 3B: Strictly Disjoint Upper Shards of Common Pile Infra/Systems/HPC Corpus.

Streams from fast `hf-mirror.com` (zero GitHub TCP stalls) using strictly disjoint
shard indices beyond Bucket 3's early caps (`gharchive 0008..0018`, `stack-edu 0010..0024`,
`ubuntu-chat 0001..0002`), pre-seeding blake2b dedup hashes from `bucket_3_common_pile.jsonl`
so zero documents overlap!
Target: +425M est tokens (+200M gharchive infra issues/PRs + 200M stackv2_edu Go/C/C++/Rust/Shell/YAML/Py
+ 25M ubuntu_irc sysadmin) -> brings GPFS total safely over 1.10B+ genuine unique tokens.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

OUT_DIR = Path(os.environ.get("V6_OUT_DIR", "/checkpoints/infra-llm-v6/buckets"))
BENCH_DIR = Path(os.environ.get("BENCHMARKS_DIR", "/checkpoints/infra-llm-v6/local_assets/benchmarks"))
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
CHARS_PER_TOK = 3.2

TARGET_GH_TOKS = int(os.environ.get("TARGET_B3B_GH_TOKS", "150000000"))
TARGET_CODE_TOKS = int(os.environ.get("TARGET_B3B_CODE_TOKS", "150000000"))
TARGET_IRC_TOKS = int(os.environ.get("TARGET_B3B_IRC_TOKS", "20000000"))

LEAK_RE = re.compile(
    r"10\.243\.|172\.24\.|\bhf_[A-Za-z0-9]{15,}\b|\bghp_[A-Za-z0-9]{15,}\b|"
    r"\bsk-[A-Za-z0-9_-]{20,}\b|-----BEGIN [A-Z0-9 ]+PRIVATE KEY-----|paratera\.com|bz1-dev1",
    re.IGNORECASE,
)

GH_INFRA_REPO_RE = re.compile(
    r"(kubernetes|k8s|cilium|calico|ceph|rook|etcd|containerd|runc|docker|moby|"
    r"slurm|openmpi|open-mpi|openucx|ucx|pmix|lustre|spack|lmod|apptainer|singularity|"
    r"vllm|sglang|megatron|deepspeed|pytorch|nccl|triton|tensorrt|nvidia|cuda|rdma|"
    r"prometheus|envoy|istio|coredns|frr|bpftrace|ebpf|xdp|linux|systemd|kernel|"
    r"kueue|volcano|ray|juicefs|3fs|alluxio|kata|firecracker|qemu|libvirt|kubevirt|"
    r"terraform|ansible|helm|argocd|grafana|opentelemetry|jaeger|haproxy|nginx|netfilter)",
    re.IGNORECASE,
)

INFRA_STRONG_RE = re.compile(
    r"\b(kubernetes|kubelet|kube-apiserver|kube-scheduler|etcd|containerd|cgroup|cgroups|"
    r"systemd|ebpf|bpf|cilium|calico|iptables|nftables|conntrack|netfilter|bgp|vxlan|xdp|"
    r"rdma|roce|rocev2|infiniband|ibverbs|ucx|nccl|nvlink|gpudirect|pcie|numa|iommu|"
    r"ceph|bluestore|lustre|gpfs|nvme|io_uring|xfs|ext4|zfs|overlayfs|fuse|csi|pvc|"
    r"slurm|sbatch|srun|scontrol|openmpi|mpirun|pmix|spack|lmod|apptainer|enroot|pyxis|"
    r"vllm|sglang|pagedattention|fsdp|deepspeed|megatron|flashattention|triton|cuda|"
    r"o11y|prometheus|promql|envoy|grpc|raft|quorum|sysctl|vm\.|net\.core|dmesg|oom-killer)\b",
    re.IGNORECASE,
)


def bilingual_6grams(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_./:-]+|[\u4e00-\u9fff]", (text or "").lower())
    if len(toks) < 6:
        return set()
    return {tuple(toks[i : i + 6]) for i in range(len(toks) - 5)}


def load_benchmarks() -> list[tuple[str, set[tuple[str, ...]]]]:
    benches = []
    if BENCH_DIR.exists():
        for bf in sorted(BENCH_DIR.glob("*.jsonl")):
            if bf.name.startswith("."):
                continue
            for line in bf.open(encoding="utf-8", errors="ignore"):
                if not line.strip():
                    continue
                o = json.loads(line)
                p = o.get("prompt") or o.get("question") or ""
                benches.append((o.get("id", bf.stem), bilingual_6grams(p)))
    print(f"[B3B] Loaded {len(benches)} held-out InfraBench tasks for decontamination", flush=True)
    return benches


def is_contaminated(text: str, benches: list[tuple[str, set[tuple[str, ...]]]]) -> bool:
    if not benches:
        return False
    ug = bilingual_6grams(text[:4000])
    if not ug:
        return False
    for _, bg in benches:
        if not bg:
            continue
        inter = len(ug & bg)
        if inter >= 18 or (inter / min(len(ug), len(bg)) >= 0.25):
            return True
    return False


def chunk_text(txt: str, max_chars: int = 14000, overlap: int = 350) -> list[str]:
    if len(txt) <= max_chars:
        return [txt]
    out, i = [], 0
    while i < len(txt):
        out.append(txt[i : i + max_chars])
        if i + max_chars >= len(txt):
            break
        i += max_chars - overlap
    return out


def download_file(url: str, dest: Path, retries: int = 4) -> bool:
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "infra-llm-v6-harvester/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as out:
                while True:
                    buf = resp.read(1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
            return True
        except Exception as e:
            print(f"  [DL WARN] {dest.name} attempt {attempt}: {str(e)[:120]}", flush=True)
            dest.unlink(missing_ok=True)
            time.sleep(min(20, 3 * attempt))
    return False


def main() -> int:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "bucket_3b_extra_infra.jsonl"
    done_path = OUT_DIR / "bucket_3b_extra_infra.done"
    if done_path.exists():
        print(f"[B3B] Already done: {done_path.read_text()}", flush=True)
        return 0

    benches = load_benchmarks()
    seen: set[str] = set()

    # Seed dedup hashes from existing bucket_3_common_pile.jsonl so ZERO overlap!
    b3_path = OUT_DIR / "bucket_3_common_pile.jsonl"
    if b3_path.exists():
        t_seed = time.monotonic()
        with b3_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    txt = json.loads(line).get("text", "")
                    if txt:
                        seen.add(hashlib.blake2b(txt[:1200].encode("utf-8"), digest_size=12).hexdigest())
                except Exception:
                    continue
        print(f"[B3B] Pre-seeded {len(seen):,} dedup hashes from bucket_3 in {time.monotonic()-t_seed:.1f}s", flush=True)

    counts = Counter()
    chars_by_src = Counter()
    tmp_dir = Path("/tmp/b3b_shards")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as fout:
        def stream_shards(repo: str, filenames: list[str], tag: str, max_chars: int, filter_fn) -> None:
            cur_chars = 0
            for bstart in range(0, len(filenames), 3):
                if cur_chars >= max_chars:
                    break
                batch = filenames[bstart : bstart + 3]

                def dl_one(fn: str) -> tuple[str, Path | None]:
                    url = f"{HF_ENDPOINT}/datasets/{repo}/resolve/main/{fn}"
                    local = tmp_dir / f"{tag}_{fn}"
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
                                if len(txt) < 300 or not filter_fn(obj, txt):
                                    continue
                                if LEAK_RE.search(txt):
                                    continue
                                for ch in chunk_text(txt, max_chars=14000, overlap=350):
                                    if cur_chars >= max_chars:
                                        break
                                    if is_contaminated(ch, benches):
                                        continue
                                    h = hashlib.blake2b(ch[:1200].encode("utf-8"), digest_size=12).hexdigest()
                                    if h in seen:
                                        continue
                                    seen.add(h)
                                    fout.write(json.dumps({"text": ch, "bucket": f"cp3b:{tag}"}, ensure_ascii=False) + "\n")
                                    cur_chars += len(ch)
                                    counts[tag] += 1
                                    chars_by_src[tag] += len(ch)
                                    kept += 1
                    except Exception as e:
                        print(f"  [B3B WARN] {tag}/{fn}: {str(e)[:120]}", flush=True)
                    finally:
                        local.unlink(missing_ok=True)
                    print(
                        f"  [B3B:{tag}] {fn:34s} kept={kept:6d}  src_est_tok={cur_chars/CHARS_PER_TOK/1e6:6.1f}M / {max_chars/CHARS_PER_TOK/1e6:.0f}M",
                        flush=True,
                    )

        # 1. Disjoint upper GitHub Archive shards (0008..0018)
        def filter_gh(obj: dict, txt: str) -> bool:
            meta = obj.get("metadata") or {}
            repo = str(meta.get("repo") or meta.get("repository") or "")
            if repo and GH_INFRA_REPO_RE.search(repo):
                return len(txt) >= 350
            return len(txt) >= 500 and len(INFRA_STRONG_RE.findall(txt[:4000])) >= 2

        stream_shards(
            "common-pile/github_archive_filtered",
            [f"gharchive-dolma-{i:04d}.json.gz" for i in range(8, 19)],
            "gharchive",
            int(TARGET_GH_TOKS * CHARS_PER_TOK),
            filter_gh,
        )

        # 2. Disjoint upper StackV2-Edu shards (0010..0024)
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

        stream_shards(
            "common-pile/stackv2_edu_filtered",
            [f"stack-edu-{i:04d}.json.gz" for i in range(10, 25)],
            "stackv2_edu",
            int(TARGET_CODE_TOKS * CHARS_PER_TOK),
            filter_stackv2,
        )

        # 3. Disjoint upper Ubuntu IRC shards (0001..0002)
        def filter_irc(obj: dict, txt: str) -> bool:
            return len(txt) >= 600 and bool(INFRA_STRONG_RE.search(txt[:3000]))

        stream_shards(
            "common-pile/ubuntu_irc_filtered",
            [f"ubuntu-chat-dolma-{i:04d}.json.gz" for i in range(1, 3)],
            "ubuntu_irc",
            int(TARGET_IRC_TOKS * CHARS_PER_TOK),
            filter_irc,
        )

    tot_chars = sum(chars_by_src.values())
    stats = {
        "bucket": "bucket_3b_extra_infra",
        "docs": sum(counts.values()),
        "chars": tot_chars,
        "est_tokens": int(tot_chars / CHARS_PER_TOK),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "docs_by_source": dict(counts),
        "est_tok_m_by_source": {k: round(v / CHARS_PER_TOK / 1e6, 2) for k, v in chars_by_src.items()},
    }
    done_path.write_text(json.dumps(stats, indent=2))
    print(f"[BUCKET 3B DONE] {json.dumps(stats)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
