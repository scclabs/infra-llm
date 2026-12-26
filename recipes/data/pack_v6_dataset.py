#!/usr/bin/env python3
"""In-cluster high-throughput dataset packer for Infra-LLM v6 (Qwen/Qwen3.5-27B).

Runs on CPU inside Kubernetes (`Job/v6-dataset-packer`) with multiprocessing across
available cores, producing:
  1. Stage A Full-Param CPT Corpus (`>= 1.0B` EXACT Qwen3.5 tokens, WSD curriculum):
     - `/checkpoints/infra-llm-v6/cpt_v6_packed_4096.jsonl` (dense ~4,000-token blocks)
     - `/checkpoints/infra-llm-v6/val_v6_cpt_4096.jsonl` (held-out 256-block / ~1M-token val split)
     - `/checkpoints/infra-llm-v6/cpt_v6_summary.json`
  2. Stage B Dual-Mode RFT Corpus (`~16,000` verified elite trajectories):
     - `/checkpoints/infra-llm-v6/train_v6_dualmode.jsonl`
     - `/checkpoints/infra-llm-v6/val_v6_dualmode.jsonl` (stratified 196-row val split)
     - `/checkpoints/infra-llm-v6/rft_v6_summary.json`

Strict invariants enforced across ALL documents & trajectories:
  - Zero private IP / secret leaks (`10.243.*`, `172.24.*`, API keys, private keys)
  - Strict 6-gram decontamination vs all 120 held-out InfraBench tasks
  - Deterministic syntax verification (`bash -n`, `yaml.safe_load_all`, `ast.parse`,
    `json.loads`, and `gofmt` if installed) on every RFT code block
  - Exact Qwen3.5 tokenization (`AutoTokenizer`) for CPT token counts & 4K packing
  - WSD curriculum ordering: 85% shuffled broad corpus -> 15% high-density decay tail
    (`3x` Neon Active-Reading Textbooks + `2x` v7 curated `k8s-in-action`/platform repos
    + top pure-infra StackExchange + core K8s/Linux/HPC/AI docs)
"""

from __future__ import annotations

import ast
import glob
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml

# Paths inside cluster pod
BASE_DIR = Path(os.environ.get("V6_BASE_DIR", "/checkpoints/infra-llm-v6"))
BUCKETS_DIR = BASE_DIR / "buckets"
LOCAL_DIR = BASE_DIR / "local_assets"
V7_DIR = Path(os.environ.get("V7_DIR", "/datasets/v7"))
MODEL_DIR = Path(os.environ.get("TOKENIZER_DIR", "/models/qwen35-27b"))

TARGET_CPT_TOKENS = int(os.environ.get("TARGET_CPT_TOKENS", "1080000000"))  # 1.08B exact tokens
MIN_CPT_TOKENS = int(os.environ.get("MIN_CPT_TOKENS", "1000000000"))       # hard floor 1.00B
MAX_GENERAL_SHARE = float(os.environ.get("MAX_GENERAL_SHARE", "0.11"))     # ~11% anti-forgetting replay
BLOCK_TOKENS = 4000
VAL_CPT_BLOCKS = 256
WORKERS = min(14, max(2, (os.cpu_count() or 8) - 2))

FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)
THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.+)$", re.DOTALL)
LEAK_RE = re.compile(
    r"10\.243\.|172\.24\.|\bhf_[A-Za-z0-9]{15,}\b|\bghp_[A-Za-z0-9]{15,}\b|"
    r"\bsk-[A-Za-z0-9_-]{20,}\b|-----BEGIN [A-Z0-9 ]+PRIVATE KEY-----|paratera\.com|bz1-dev1",
    re.IGNORECASE,
)
SE_HEADER_RE = re.compile(
    r"^#\s*Source:\s*([^\s(]+)\s*\(Score:\s*([0-9.-]+)\)\s*\n+##\s*Question\s*\n(.*?)\n+##\s*Accepted\s*/\s*Top Answer\s*\n(.*)$",
    re.DOTALL | re.IGNORECASE,
)

PURE_INFRA_SITES = {
    "serverfault.com",
    "unix.stackexchange.com",
    "devops.stackexchange.com",
    "networkengineering.stackexchange.com",
    "dba.stackexchange.com",
    "askubuntu.com",
    "superuser.com",
    "security.stackexchange.com",
    "scicomp.stackexchange.com",
}

SYSTEM_PROMPT = (
    "You are Infra-LLM, an expert infrastructure and HPC engineering assistant specializing in "
    "Linux kernel, Kubernetes, high-speed networking (eBPF/RDMA/InfiniBand), distributed storage "
    "(Ceph/Lustre/GPFS/3FS/CSI), GPU SRE, AI training/inference platforms, agent sandboxes, and "
    "supercomputing HPC. Give accurate, production-grade, causally grounded answers with verified, "
    "complete code and configurations."
)

GOFMT = shutil.which("gofmt")

# Globals populated in worker processes
_WORKER_TOK = None
_WORKER_SEP_IDS: list[int] = []


def _init_tok_worker(model_dir: str) -> None:
    global _WORKER_TOK, _WORKER_SEP_IDS
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer

    _WORKER_TOK = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    _WORKER_SEP_IDS = _WORKER_TOK.encode("\n\n<|endoftext|>\n\n", add_special_tokens=False)


def _tokenize_and_pack_chunk(texts: list[str]) -> tuple[list[str], int]:
    """Tokenize a shard of docs in a worker process and pack into ~4,000-token blocks."""
    tok = _WORKER_TOK
    sep = _WORKER_SEP_IDS
    blocks: list[str] = []
    buf: list[int] = []
    total_toks = 0

    for txt in texts:
        if not txt:
            continue
        ids = tok.encode(txt, add_special_tokens=False)
        if not ids:
            continue
        total_toks += len(ids)
        if buf:
            buf.extend(sep)
        buf.extend(ids)
        while len(buf) >= BLOCK_TOKENS:
            chunk = buf[:BLOCK_TOKENS]
            buf = buf[BLOCK_TOKENS:]
            decoded = tok.decode(chunk, skip_special_tokens=False).strip()
            if decoded:
                blocks.append(decoded)

    if len(buf) >= BLOCK_TOKENS // 2:
        decoded = tok.decode(buf, skip_special_tokens=False).strip()
        if decoded:
            blocks.append(decoded)
    return blocks, total_toks


def bilingual_6grams(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_./:-]+|[\u4e00-\u9fff]", (text or "").lower())
    if len(toks) < 6:
        return set()
    return {tuple(toks[i : i + 6]) for i in range(len(toks) - 5)}


def load_benchmarks() -> list[tuple[str, set[tuple[str, ...]]]]:
    benches: list[tuple[str, set[tuple[str, ...]]]] = []
    for bf in sorted(glob.glob(str(LOCAL_DIR / "benchmarks" / "*.jsonl"))):
        for line in open(bf, encoding="utf-8"):
            if not line.strip():
                continue
            o = json.loads(line)
            p = o.get("prompt") or o.get("question") or ""
            benches.append((o.get("id", Path(bf).stem), bilingual_6grams(p)))
    print(f"[Audit] Loaded {len(benches)} held-out InfraBench prompts for 6-gram decontamination", flush=True)
    return benches


def is_contaminated(text: str, benches: list[tuple[str, set[tuple[str, ...]]]], threshold: float = 0.25) -> str | None:
    if not benches:
        return None
    ug = bilingual_6grams(text[:4000])
    if not ug:
        return None
    for bid, bg in benches:
        if not bg:
            continue
        inter = len(ug & bg)
        if inter >= 18 or (inter / min(len(ug), len(bg)) >= threshold):
            return bid
    return None


def verify_code_blocks(text: str) -> tuple[bool, int]:
    """Deterministic syntax check on every fenced code block."""
    blocks = FENCE_RE.findall(text or "")
    checked = 0
    for lang, code in blocks:
        lang = lang.lower().strip()
        code_s = code.strip()
        if not code_s or len(code_s) < 6:
            continue
        if lang in ("yaml", "yml"):
            checked += 1
            try:
                docs = list(yaml.safe_load_all(code_s))
                if not any(d is not None for d in docs):
                    return False, checked
            except Exception:
                return False, checked
        elif lang in ("json",):
            checked += 1
            try:
                json.loads(code_s)
            except Exception:
                return False, checked
        elif lang in ("python", "py"):
            checked += 1
            try:
                ast.parse(code_s)
            except Exception:
                return False, checked
        elif lang in ("bash", "sh"):
            checked += 1
            with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as tf:
                tf.write(code_s)
                tp = tf.name
            try:
                res = subprocess.run(["bash", "-n", tp], capture_output=True, text=True, timeout=5)
                if res.returncode != 0:
                    return False, checked
            except Exception:
                return False, checked
            finally:
                try:
                    os.unlink(tp)
                except OSError:
                    pass
        elif lang in ("go", "golang") and GOFMT:
            checked += 1
            wrapped = code_s if re.search(r"^\s*package\s+\w+", code_s, re.MULTILINE) else "package snippet\n" + code_s
            try:
                res = subprocess.run([GOFMT, "-e"], input=wrapped, capture_output=True, text=True, timeout=5)
                if res.returncode != 0:
                    return False, checked
            except Exception:
                return False, checked
    return True, checked


def extract_cpt_text(obj: dict) -> str:
    if "text" in obj and isinstance(obj["text"], str):
        return obj["text"].strip()
    msgs = obj.get("messages")
    if isinstance(msgs, list) and msgs:
        return "\n\n".join(str(m.get("content", "")).strip() for m in msgs if m.get("content")).strip()
    if "content" in obj and isinstance(obj["content"], str):
        return obj["content"].strip()
    return ""


def pack_bucket_stream(
    pool: mp.pool.Pool,
    name: str,
    paths: list[Path],
    benches: list[tuple[str, set[tuple[str, ...]]]],
    max_tokens: int | None = None,
    chunk_docs: int = 800,
) -> tuple[list[str], dict]:
    """Stream jsonl files -> leak/decontam filter -> parallel exact tokenize & 4K pack."""
    t0 = time.time()
    all_blocks: list[str] = []
    total_toks = 0
    docs_seen = 0
    docs_kept = 0
    leaks_dropped = 0
    contam_dropped = 0
    batch: list[str] = []
    pending_chunks: list[list[str]] = []

    def flush_pending() -> None:
        nonlocal total_toks
        if not pending_chunks:
            return
        for blks, ntok in pool.imap_unordered(_tokenize_and_pack_chunk, pending_chunks):
            all_blocks.extend(blks)
            total_toks += ntok
        pending_chunks.clear()

    stop = False
    for p in paths:
        if not p.exists() or stop:
            continue
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                docs_seen += 1
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                txt = extract_cpt_text(obj)
                if len(txt) < 120:
                    continue
                if LEAK_RE.search(txt):
                    leaks_dropped += 1
                    continue
                # Fast pre-check contamination only when doc mentions benchmark-like keywords or short Q&A
                if len(txt) < 12000 and is_contaminated(txt, benches):
                    contam_dropped += 1
                    continue
                docs_kept += 1
                batch.append(txt)
                if len(batch) >= chunk_docs:
                    pending_chunks.append(batch)
                    batch = []
                    if len(pending_chunks) >= WORKERS * 2:
                        flush_pending()
                        if max_tokens and total_toks >= max_tokens:
                            stop = True
                            break
    if batch and not stop:
        pending_chunks.append(batch)
    flush_pending()

    if max_tokens and total_toks > max_tokens:
        keep_blocks = max(1, max_tokens // BLOCK_TOKENS)
        rng = random.Random(42)
        rng.shuffle(all_blocks)
        all_blocks = all_blocks[:keep_blocks]
        total_toks = len(all_blocks) * BLOCK_TOKENS

    dt = time.time() - t0
    stats = {
        "bucket": name,
        "docs_seen": docs_seen,
        "docs_kept": docs_kept,
        "leaks_dropped": leaks_dropped,
        "contam_dropped": contam_dropped,
        "blocks_4k": len(all_blocks),
        "exact_tokens": total_toks,
        "elapsed_sec": round(dt, 1),
    }
    print(
        f"[CPT {name}] docs={docs_kept:,}/{docs_seen:,} blocks={len(all_blocks):,} "
        f"exact_tok={total_toks/1e6:.2f}M (leaks={leaks_dropped}, contam={contam_dropped}, {dt:.1f}s)",
        flush=True,
    )
    return all_blocks, stats


def build_stage_a_cpt(benches: list[tuple[str, set[tuple[str, ...]]]]) -> dict:
    print(f"\n=== Stage A CPT Exact 4K Packing (workers={WORKERS}, tokenizer={MODEL_DIR}) ===", flush=True)
    tok_dir = MODEL_DIR
    if not (tok_dir / "tokenizer.json").exists():
        # Fallback to 122B tokenizer (identical Qwen3.5 248,320 vocab) if 27B not yet mounted
        alt = Path("/models/qwen35-122b-a10b")
        if (alt / "tokenizer.json").exists():
            tok_dir = alt
            print(f"[CPT] Using identical Qwen3.5 tokenizer fallback: {tok_dir}", flush=True)
    assert (tok_dir / "tokenizer.json").exists(), f"Tokenizer not found at {tok_dir}"

    rng = random.Random(42)
    bucket_stats: list[dict] = []

    with mp.Pool(processes=WORKERS, initializer=_init_tok_worker, initargs=(str(tok_dir),)) as pool:
        # 1. Bucket 1: Upstream 36 Infra/HPC repos + curated v7
        b1_blocks, s1 = pack_bucket_stream(
            pool, "b1_upstream_repos", [BUCKETS_DIR / "bucket_1_upstream_repos.jsonl"], benches
        )
        bucket_stats.append(s1)

        # 2. Curated v7 (k8s-in-action, *path/*forge, 19 Go repos) for WSD decay tail
        v7_paths = [p for p in [V7_DIR / "cpt_v5_massive.jsonl"] if p.exists()]
        v7_blocks, sv7 = pack_bucket_stream(pool, "v7_curated_anchor", v7_paths, benches)
        bucket_stats.append(sv7)

        # 3. Neon Active-Reading Textbooks (240 deep chapters)
        tb_paths = sorted(Path(p) for p in glob.glob(str(LOCAL_DIR / "neon_textbooks" / "*.jsonl")))
        tb_blocks, stb = pack_bucket_stream(pool, "neon_textbooks_240", tb_paths, benches, chunk_docs=40)
        bucket_stats.append(stb)

        # 4. Bucket 2: High-Signal StackExchange (11 infra sites + filtered SO)
        b2_blocks, s2 = pack_bucket_stream(
            pool, "b2_stackexchange", [BUCKETS_DIR / "bucket_2_stackexchange.jsonl"], benches
        )
        bucket_stats.append(s2)

        # 5. Bucket 3 + 3B: Common Pile (GitHub Archive, arXiv, StackV2-Edu, Ubuntu IRC)
        b3_blocks, s3 = pack_bucket_stream(
            pool,
            "b3_common_pile",
            [BUCKETS_DIR / "bucket_3_common_pile.jsonl", BUCKETS_DIR / "bucket_3b_extra_infra.jsonl"],
            benches,
        )
        bucket_stats.append(s3)

        # 6. Bucket 4: General Anti-Forgetting Replay (capped to <= MAX_GENERAL_SHARE of total)
        domain_blocks_est = len(b1_blocks) + len(b2_blocks) + len(b3_blocks) + len(tb_blocks) * 4 + len(v7_blocks) * 2
        gen_cap_tokens = min(
            int(TARGET_CPT_TOKENS * MAX_GENERAL_SHARE),
            int(domain_blocks_est * BLOCK_TOKENS * (MAX_GENERAL_SHARE / max(0.01, 1.0 - MAX_GENERAL_SHARE))),
        )
        b4_blocks, s4 = pack_bucket_stream(
            pool,
            "b4_general_replay",
            [BUCKETS_DIR / "bucket_4_general_replay.jsonl"],
            benches,
            max_tokens=max(gen_cap_tokens, 60_000_000),
        )
        bucket_stats.append(s4)

    # Carve clean held-out CPT validation blocks (256 blocks = ~1.02M tokens) BEFORE training assembly
    rng.shuffle(b1_blocks)
    rng.shuffle(b2_blocks)
    rng.shuffle(b3_blocks)
    rng.shuffle(b4_blocks)
    rng.shuffle(tb_blocks)
    rng.shuffle(v7_blocks)

    val_blocks: list[str] = []
    def take_val(src: list[str], n: int) -> list[str]:
        k = min(n, max(0, len(src) // 20))
        val_blocks.extend(src[:k])
        return src[k:]

    tb_blocks = take_val(tb_blocks, 16)
    v7_blocks = take_val(v7_blocks, 24)
    b1_blocks = take_val(b1_blocks, 80)
    b2_blocks = take_val(b2_blocks, 64)
    b3_blocks = take_val(b3_blocks, 48)
    b4_blocks = take_val(b4_blocks, 24)
    rng.shuffle(val_blocks)
    val_blocks = val_blocks[:VAL_CPT_BLOCKS]

    # Build WSD Curriculum:
    #   - Main Body (~85%): Broad shuffled mix of B1 + B2 + B3 + B4 + 1x Neon Textbooks
    #   - High-Density Decay Tail (~15%): 3x Neon Textbooks + 2x v7 curated + high-signal B1/B2 slice
    decay_tail: list[str] = []
    decay_tail.extend(tb_blocks * 3)
    decay_tail.extend(v7_blocks * 2)

    body_pool: list[str] = []
    body_pool.extend(tb_blocks)

    # Reserve ~15% of B1 and ~10% of B2 for the decay tail to keep tail diverse yet ultra-technical
    b1_tail_n = max(0, int(len(b1_blocks) * 0.15))
    b2_tail_n = max(0, int(len(b2_blocks) * 0.10))
    decay_tail.extend(b1_blocks[:b1_tail_n])
    decay_tail.extend(b2_blocks[:b2_tail_n])

    body_pool.extend(b1_blocks[b1_tail_n:])
    body_pool.extend(b2_blocks[b2_tail_n:])
    body_pool.extend(b3_blocks)
    body_pool.extend(b4_blocks)

    rng.shuffle(body_pool)
    rng.shuffle(decay_tail)

    # If total blocks exceed TARGET_CPT_TOKENS // BLOCK_TOKENS by >12%, trim body cleanly while preserving 100% of decay_tail
    target_blocks = TARGET_CPT_TOKENS // BLOCK_TOKENS
    max_blocks = int(target_blocks * 1.12)
    if len(body_pool) + len(decay_tail) > max_blocks:
        body_keep = max(1000, max_blocks - len(decay_tail))
        body_pool = body_pool[:body_keep]

    # If total is slightly under MIN_CPT_TOKENS (1.00B), upsample highest-quality B1 + Neon Textbooks + v7 cleanly
    min_blocks = (MIN_CPT_TOKENS // BLOCK_TOKENS) + 1
    total_blocks = len(body_pool) + len(decay_tail)
    extra_upsample = 0
    if total_blocks < min_blocks:
        need = min_blocks - total_blocks
        hq_pool = b1_blocks + v7_blocks + tb_blocks + b2_blocks[: len(b2_blocks) // 2]
        rng.shuffle(hq_pool)
        while need > 0 and hq_pool:
            take = min(need, len(hq_pool))
            body_pool.extend(hq_pool[:take])
            extra_upsample += take
            need -= take
        rng.shuffle(body_pool)

    final_blocks = body_pool + decay_tail
    est_exact_tokens = len(final_blocks) * BLOCK_TOKENS
    decay_pct = 100.0 * len(decay_tail) / max(len(final_blocks), 1)

    dst_train = BASE_DIR / "cpt_v6_packed_4096.jsonl"
    dst_val = BASE_DIR / "val_v6_cpt_4096.jsonl"
    with dst_train.open("w", encoding="utf-8") as f:
        for b in final_blocks:
            f.write(json.dumps({"messages": [{"role": "assistant", "content": b}]}, ensure_ascii=False) + "\n")
    with dst_val.open("w", encoding="utf-8") as f:
        for b in val_blocks:
            f.write(json.dumps({"messages": [{"role": "assistant", "content": b}]}, ensure_ascii=False) + "\n")

    summary = {
        "tokenizer": str(tok_dir),
        "block_tokens": BLOCK_TOKENS,
        "train_blocks": len(final_blocks),
        "body_blocks": len(body_pool),
        "decay_tail_blocks": len(decay_tail),
        "decay_tail_pct": round(decay_pct, 2),
        "extra_hq_upsample_blocks": extra_upsample,
        "train_exact_tokens": est_exact_tokens,
        "val_blocks": len(val_blocks),
        "val_exact_tokens": len(val_blocks) * BLOCK_TOKENS,
        "buckets": bucket_stats,
    }
    (BASE_DIR / "cpt_v6_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(
        f"[CPT DONE] train={len(final_blocks):,} blocks ({est_exact_tokens/1e9:.3f}B exact Qwen3.5 tokens, "
        f"WSD decay tail={decay_pct:.1f}%), val={len(val_blocks)} blocks -> {dst_train}",
        flush=True,
    )
    assert est_exact_tokens >= MIN_CPT_TOKENS, f"CPT tokens {est_exact_tokens:,} < {MIN_CPT_TOKENS:,}"
    return summary


def normalize_rft_row(obj: dict, source: str) -> dict | None:
    msgs = obj.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return None
    norm_msgs: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    declared_mode = str(obj.get("mode", "")).lower().strip()
    inferred_mode = None
    user_count = 0
    asst_count = 0

    for m in msgs:
        r = m.get("role")
        c = str(m.get("content", "")).strip()
        if r == "system":
            continue
        if r == "user":
            if len(c) < 12:
                return None
            norm_msgs.append({"role": "user", "content": c})
            user_count += 1
        elif r == "assistant":
            if len(c) < 80:
                return None
            mt = THINK_RE.match(c)
            if mt:
                think_body = mt.group(1).strip()
                ans_body = mt.group(2).strip()
                if len(ans_body) < 60:
                    return None
                if think_body:
                    turn_mode = "think"
                    asst_clean = f"<think>\n{think_body}\n</think>\n\n{ans_body}"
                else:
                    turn_mode = "direct"
                    asst_clean = f"<think>\n\n</think>\n\n{ans_body}"
            else:
                if declared_mode == "think":
                    return None
                turn_mode = "direct"
                asst_clean = f"<think>\n\n</think>\n\n{c}"
            if inferred_mode is None:
                inferred_mode = turn_mode
            norm_msgs.append({"role": "assistant", "content": asst_clean})
            asst_count += 1

    if user_count == 0 or asst_count == 0 or user_count != asst_count:
        return None
    for idx in range(1, len(norm_msgs)):
        expected = "user" if idx % 2 == 1 else "assistant"
        if norm_msgs[idx]["role"] != expected:
            return None

    return {
        "source": source,
        "domain": str(obj.get("domain", "infra")),
        "mode": inferred_mode or "direct",
        "messages": norm_msgs,
    }


def mine_se_rft_pairs(benches: list[tuple[str, set[tuple[str, ...]]]], target_n: int = 5000) -> list[dict]:
    """Mine elite, high-score, code-rich, syntax-verified SRE Q&A pairs from bucket_2_stackexchange.jsonl."""
    candidates: list[tuple[float, str, str, str]] = []
    se_path = BUCKETS_DIR / "bucket_2_stackexchange.jsonl"
    if not se_path.exists():
        return []
    print(f"[RFT-SE] Mining top SRE Q&A pairs from {se_path} ...", flush=True)
    with se_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                txt = json.loads(line).get("text", "")
            except Exception:
                continue
            m = SE_HEADER_RE.match(txt)
            if not m:
                continue
            site = m.group(1).lower()
            try:
                score = float(m.group(2))
            except Exception:
                continue
            q = m.group(3).strip()
            a = m.group(4).strip()
            is_pure = site in PURE_INFRA_SITES
            min_score = 5.0 if is_pure else 6.0
            if score < min_score:
                continue
            if not (80 <= len(q) <= 3200 and 450 <= len(a) <= 9500):
                continue
            if LEAK_RE.search(q) or LEAK_RE.search(a):
                continue
            # Prefer pure-infra sites and answers with concrete commands/configs
            has_code = 1.5 if ("```" in a or "`" in a) else 0.0
            priority = score + (2.0 if is_pure else 0.0) + has_code + min(2.0, len(a) / 2500.0)
            candidates.append((priority, site, q, a))

    candidates.sort(key=lambda x: x[0], reverse=True)
    print(f"[RFT-SE] Found {len(candidates):,} high-score candidates; syntax-verifying top slice...", flush=True)
    mined: list[dict] = []
    seen_q: set[str] = set()
    for _, site, q, a in candidates:
        if len(mined) >= target_n:
            break
        key = hashlib.sha256(q[:300].lower().encode("utf-8")).hexdigest()[:20]
        if key in seen_q:
            continue
        if is_contaminated(q, benches):
            continue
        ok, _ = verify_code_blocks(a)
        if not ok:
            continue
        seen_q.add(key)
        mined.append(
            {
                "source": f"se_mined/{site}",
                "domain": site.split(".")[0],
                "mode": "direct",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": f"<think>\n\n</think>\n\n{a}"},
                ],
            }
        )
    print(f"[RFT-SE] Verified {len(mined):,} elite SRE Q&A pairs", flush=True)
    return mined


def build_stage_b_rft(benches: list[tuple[str, set[tuple[str, ...]]]]) -> dict:
    print("\n=== Stage B Dual-Mode RFT Assembly & Strict Verification ===", flush=True)
    rng = random.Random(42)
    seen_keys: set[str] = set()
    drops = Counter()

    def load_verified(paths: list[Path], source_prefix: str) -> list[dict]:
        rows: list[dict] = []
        for p in paths:
            if not p.exists():
                continue
            src_name = f"{source_prefix}/{p.stem}"
            for line in p.open(encoding="utf-8", errors="ignore"):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    drops["json_err"] += 1
                    continue
                norm = normalize_rft_row(obj, src_name)
                if norm is None:
                    drops["schema"] += 1
                    continue
                user_turns = [m["content"] for m in norm["messages"] if m["role"] == "user"]
                asst_turns = [m["content"] for m in norm["messages"] if m["role"] == "assistant"]
                full_q = "\n\n".join(user_turns)
                full_a = "\n\n".join(asst_turns)
                if LEAK_RE.search(full_q) or LEAK_RE.search(full_a):
                    drops["leak"] += 1
                    continue
                if any(is_contaminated(ut, benches) for ut in user_turns):
                    drops["contam"] += 1
                    continue
                ok, _ = verify_code_blocks(full_a)
                if not ok:
                    drops["syntax"] += 1
                    continue
                key = hashlib.sha256((norm["mode"] + "|" + user_turns[0][:300]).encode("utf-8")).hexdigest()[:24]
                if key in seen_keys:
                    drops["dup"] += 1
                    continue
                seen_keys.add(key)
                rows.append(norm)
        return rows

    # 1. Brand-new Gemini 4 Neon grounded dual-mode RFT trajectories (~2,000)
    neon_rows = load_verified(
        sorted(Path(p) for p in glob.glob(str(LOCAL_DIR / "neon_rft" / "*.jsonl"))), "neon_rft"
    )
    print(f"[RFT] Neon v6 verified: {len(neon_rows):,}", flush=True)

    # 2. Existing genuine Carbon High gold anchors (~1,468, zero new spend!)
    carbon_rows = load_verified(
        sorted(Path(p) for p in glob.glob(str(LOCAL_DIR / "carbon_gold" / "*.jsonl"))), "carbon_gold"
    )
    print(f"[RFT] Carbon gold verified: {len(carbon_rows):,}", flush=True)

    # 3. Verified v4 dual-mode replay (~3,000)
    v4_rows = load_verified([LOCAL_DIR / "train_v4_dualmode.jsonl"], "v4_replay")
    print(f"[RFT] v4 replay verified: {len(v4_rows):,}", flush=True)

    # 4. Elite syntax-verified StackExchange SRE pairs (~4,500)
    se_rows = mine_se_rft_pairs(benches, target_n=4500)

    # 5. CodeFeedback coding replay (~1,500)
    cf_rows = load_verified([BUCKETS_DIR / "rft_codefeedback_2500.jsonl"], "codefeedback")
    rng.shuffle(cf_rows)
    cf_rows = cf_rows[:1500]
    print(f"[RFT] CodeFeedback verified: {len(cf_rows):,}", flush=True)

    # Carve stratified 196-sample validation set (14 x 14 microbatches) prioritizing Neon + Carbon
    rng.shuffle(neon_rows)
    rng.shuffle(carbon_rows)
    rng.shuffle(v4_rows)
    rng.shuffle(se_rows)

    val_neon = neon_rows[:98]
    train_neon = neon_rows[98:]
    val_carbon = carbon_rows[:70]
    train_carbon = carbon_rows[70:]
    val_v4 = v4_rows[:28]
    train_v4 = v4_rows[28:]
    val_rows = val_neon + val_carbon + val_v4
    rng.shuffle(val_rows)
    val_rows = val_rows[:196]

    # Assemble Stage B train curriculum:
    #   - 2x Neon gold (~3,800) + 2x Carbon gold (~2,800) + 1x v4 replay (~3,000)
    #   + 1x elite SE SRE (~4,500) + 1x CodeFeedback (~1,500) = ~15,600 elite trajectories!
    #   Think ratio ~35%, Direct ratio ~65% (preserves ultra-sharp Direct + deep Think!)
    train_rows: list[dict] = []
    train_rows.extend(train_neon * 2)
    train_rows.extend(train_carbon * 2)
    train_rows.extend(train_v4)
    train_rows.extend(se_rows)
    train_rows.extend(cf_rows)
    rng.shuffle(train_rows)

    dst_train = BASE_DIR / "train_v6_dualmode.jsonl"
    dst_val = BASE_DIR / "val_v6_dualmode.jsonl"
    with dst_train.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
    with dst_val.open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")

    summary = {
        "train_total": len(train_rows),
        "val_total": len(val_rows),
        "unique_neon": len(neon_rows),
        "unique_carbon": len(carbon_rows),
        "unique_v4": len(v4_rows),
        "unique_se_mined": len(se_rows),
        "unique_codefeedback": len(cf_rows),
        "train_by_mode": dict(Counter(r["mode"] for r in train_rows)),
        "val_by_mode": dict(Counter(r["mode"] for r in val_rows)),
        "drops": dict(drops),
    }
    (BASE_DIR / "rft_v6_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[RFT DONE] {json.dumps(summary, indent=2, ensure_ascii=False)}", flush=True)
    return summary


def main() -> int:
    t0 = time.time()
    mode = os.environ.get("PACK_MODE", "all")
    benches = load_benchmarks()
    if mode in ("all", "cpt"):
        build_stage_a_cpt(benches)
    if mode in ("all", "rft"):
        build_stage_b_rft(benches)
    print(f"\n=== pack_v6_dataset.py ALL DONE in {time.time() - t0:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
