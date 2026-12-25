#!/usr/bin/env python3
"""Anti-Loop + Depth-Unlocking High-Margin On-Policy RLVR-DPO Builder for Infra-LLM v5 (Qwen3.5-122B-A10B).

Targeted surgical RLVR-DPO based on full 120-task Zero-RAG diagnosis of v5 Stage B:
  - Stage B already achieved 95.60% on unseen Stress-20 (+5.45 pp over Base 122B, +3.20 pp over v4 35B),
    100.0% on v1 Go/IaC, 97.6% on v1 K8s, and 100.0% on HPC-20 Storage.
  - However, 6/120 tasks entered greedy GatedDeltaNet recurrent-state repetition loops at T=0.0
    (passing 4/5 or 5/5 technical criteria before hitting max_tokens=4096 and failing exec_ok),
    and several v2 multi-step arithmetic/anti-hallucination tasks stopped early under STANDARD_SYSTEM.

This script runs on-policy rollouts over all 200 strictly disjoint verifiable RLVR prompts
(`data/v4/rlvr_v4_prompts.jsonl`, max 6-gram Jaccard <= 0.0572 vs all 120 held-out benchmarks):
  1. `greedy_t0`       (STANDARD_SYSTEM, T=0.0,  presence_penalty=0.0): exact greedy behavior; exposes
     any GatedDeltaNet repetition loops, truncation, exec failures, or early stopping as `rejected`.
  2. `thorough_clean_a` (THOROUGH_SYSTEM, T=0.35, presence_penalty=1.15): suppresses GatedDeltaNet loops
     and unlocks full internalized Carbon + 16.04M-token CPT depth as clean `chosen`.
  3. `thorough_clean_b` (THOROUGH_SYSTEM, T=0.65, presence_penalty=1.30): selective retry when best < 0.88.
  4. `standard_alt`     (STANDARD_SYSTEM, T=0.80, presence_penalty=0.0): selective contrast when best >= 0.85
     but greedy_t0 already scored within margin < 0.12 (increases high-margin pair yield).

Deterministic scoring (`infra_reward.compute_score` + truncation penalty + explicit repetition-loop detector):
  - Strictly guarantees `chosen` has reward >= 0.85, finish_reason == "stop", exec_passed != False,
    and ZERO repetition loops, with ZERO length-compression bias.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import ssl
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infra_reward import _check_exec, compute_score  # noqa: E402

STANDARD_SYSTEM = (
    "You are a Principal Infrastructure & AI Infrastructure Engineer specializing in "
    "Linux kernel, storage, networking/eBPF/RoCEv2, Kubernetes, GPU clusters, and Go operators. "
    "Provide rigorous, concrete, production-ready diagnosis and code."
)

THOROUGH_SYSTEM = (
    "You are a Principal Infrastructure, HPC & AI Infrastructure Engineer specializing in "
    "Linux kernel, storage (Lustre/GPFS/Ceph/3FS/CSI), networking (eBPF/Cilium/RoCEv2/InfiniBand/UCX), "
    "Kubernetes/Go Operators/NRI, Slurm/MPI/Spack/Pyxis, GPU SRE, distributed training, LLM serving, "
    "and Agent Sandbox infrastructure. "
    "Deliver a thorough, authoritative, concise, and complete production-grade answer covering ALL of the following "
    "without any repetitive listing or filler:\n"
    "1. Exact root-cause mechanism and step-by-step numeric/capacity calculations where applicable;\n"
    "2. Explicit refutation of any fabricated, deprecated, or unsafe flags/commands/configs with their real replacements;\n"
    "3. Complete set of exact kernel sysctls, K8s/CRD fields, Slurm/Lustre/GPFS/UCX/NCCL parameters, and verification commands;\n"
    "4. Safety invariants, drain/cordon/rollback procedures, and edge-case failure modes;\n"
    "5. Complete, self-contained, properly fenced and closed code/YAML/bash/Go blocks that compile/validate cleanly "
    "(gofmt -e, yaml.safe_load_all, bash -n) with zero placeholders, zero repetition loops, and clean termination."
)


def has_repetition_loop(text: str, finish_reason: str = "stop") -> bool:
    """Detect true consecutive GatedDeltaNet / autoregressive repetition loops (zero YAML false positives)."""
    if not text or len(text) < 500:
        return False
    tail = text[-2000:]
    # 1. Exact consecutive substring repeat at the tail (e.g., `_EP_PER_QP...` x4 or flag list x3)
    for period in range(16, 220):
        if len(tail) < period * 3:
            continue
        seg = tail[-period:]
        if len(seg.strip()) < 14 or len(set(seg.strip())) < 5:
            continue
        if tail.endswith(seg * 3) or (seg * 3) in tail:
            return True
    # 2. 4+ consecutive identical non-trivial lines anywhere in tail
    lines = [ln.strip() for ln in tail.splitlines() if len(ln.strip()) >= 16]
    run = 1
    for i in range(1, len(lines)):
        if lines[i] == lines[i - 1]:
            run += 1
            if run >= 4:
                return True
        else:
            run = 1
    # 3. Truncated (finish_reason != stop) with severe 6-gram explosion in tail
    if finish_reason != "stop":
        toks = re.findall(r"[a-zA-Z0-9_./:-]+|[\u4e00-\u9fff]", tail.lower())
        if len(toks) >= 100:
            ng = [tuple(toks[i : i + 6]) for i in range(len(toks) - 5)]
            if Counter(ng).most_common(1)[0][1] >= 8:
                return True
    return False


def sample_one(
    base_url: str,
    api_key: str,
    model: str,
    user_prompt: str,
    system_prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    presence_penalty: float,
    timeout: int,
    extra_headers: dict[str, str],
    insecure: bool,
    disable_thinking: bool,
    seed: int,
) -> tuple[str, str, int, float]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
    }
    if presence_penalty > 0.0:
        payload["presence_penalty"] = presence_penalty
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        **extra_headers,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    ctx = ssl._create_unverified_context() if (insecure and url.startswith("https://")) else None
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    choice = body["choices"][0]
    msg = choice["message"]
    finish_reason = choice.get("finish_reason") or "stop"
    comp_tokens = int((body.get("usage") or {}).get("completion_tokens") or 0)
    content = (msg.get("content") or "").strip()
    if content.startswith("<think></think>"):
        content = content[len("<think></think>") :].lstrip()
    return content, finish_reason, comp_tokens, dt


def score_rollout(comp: str, gt: dict, finish_reason: str) -> tuple[float, bool | None, bool]:
    base_r = compute_score("infra_rlvr", comp, gt)
    exec_check = gt.get("exec_check")
    exec_ok = _check_exec(exec_check, comp) if exec_check else None
    loop_flag = has_repetition_loop(comp, finish_reason)
    trunc_penalty = -0.15 if finish_reason != "stop" else 0.0
    loop_penalty = -0.35 if loop_flag else 0.0
    total = round(max(0.0, min(1.0, base_r + trunc_penalty + loop_penalty)), 4)
    return total, exec_ok, loop_flag


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="data/v4/rlvr_v4_prompts.jsonl")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="local-eval")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dpo", required=True)
    ap.add_argument("--out-rollouts", required=True)
    ap.add_argument("--out-summary", required=True)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--min-chosen", type=float, default=0.85)
    ap.add_argument("--min-margin", type=float, default=0.12)
    ap.add_argument("--max-chosen-chars", type=int, default=11500)
    ap.add_argument("--timeout", type=int, default=360)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--header", action="append", default=[])
    ap.add_argument("--insecure", action="store_true")
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-phase4", action="store_true")
    args = ap.parse_args()

    extra_headers: dict[str, str] = {}
    for h in args.header:
        if ":" in h:
            k, v = h.split(":", 1)
            extra_headers[k.strip()] = v.strip()

    tasks = [json.loads(line) for line in open(args.prompts, encoding="utf-8") if line.strip()]
    out_rollouts = Path(args.out_rollouts)
    out_rollouts.parent.mkdir(parents=True, exist_ok=True)

    done_keys: set[tuple[str, str]] = set()
    rollouts_by_id: dict[str, list[dict]] = defaultdict(list)
    gt_by_id = {t["id"]: (json.loads(t["solution"]) if isinstance(t["solution"], str) else t["solution"]) for t in tasks}
    if args.resume and out_rollouts.exists():
        for line in out_rollouts.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("error") and r.get("completion") and r["id"] in gt_by_id:
                key = (r["id"], r["mode"])
                if key in done_keys:
                    continue
                rew, ex, lp = score_rollout(r["completion"], gt_by_id[r["id"]], r.get("finish_reason", "stop"))
                r["reward"] = rew
                r["exec_passed"] = ex
                r["has_loop"] = lp
                done_keys.add(key)
                rollouts_by_id[r["id"]].append(r)
        print(f"Resumed & rescored {len(done_keys)} cached rollouts from {out_rollouts}", flush=True)

    write_lock = threading.Lock()

    def run_phase(phase_name: str, jobs: list[tuple]) -> None:
        if not jobs:
            print(f"=== Phase {phase_name}: 0 remaining jobs ===", flush=True)
            return
        print(f"=== Phase {phase_name}: running {len(jobs)} rollouts (concurrency={args.concurrency}) ===", flush=True)
        done_n = 0

        def worker(job: tuple) -> dict:
            t, gt, mode, sys_prompt, max_tok, temp, pres_pen, seed = job
            user_prompt = next(m["content"] for m in t["messages"] if m["role"] == "user")
            last_err = ""
            for attempt in range(args.retries + 1):
                try:
                    comp, fin, ctok, dt = sample_one(
                        args.base_url,
                        args.api_key,
                        args.model,
                        user_prompt,
                        sys_prompt,
                        max_tok,
                        temp,
                        0.95 if temp > 0 else 1.0,
                        pres_pen,
                        args.timeout,
                        extra_headers,
                        args.insecure,
                        args.disable_thinking,
                        seed,
                    )
                    rew, ex, lp = score_rollout(comp, gt, fin)
                    return {
                        "id": t["id"],
                        "domain": t["domain"],
                        "mode": mode,
                        "reward": rew,
                        "exec_passed": ex,
                        "has_loop": lp,
                        "finish_reason": fin,
                        "completion_tokens": ctok,
                        "chars": len(comp),
                        "latency_s": round(dt, 2),
                        "completion": comp,
                        "error": "",
                    }
                except Exception as exc:
                    last_err = str(exc)
                    time.sleep(min(2 * (attempt + 1), 8))
            return {
                "id": t["id"],
                "domain": t["domain"],
                "mode": mode,
                "reward": 0.0,
                "exec_passed": None,
                "has_loop": False,
                "finish_reason": "error",
                "completion_tokens": 0,
                "chars": 0,
                "latency_s": 0.0,
                "completion": "",
                "error": last_err,
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [pool.submit(worker, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                done_n += 1
                with write_lock:
                    with out_rollouts.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if not rec.get("error"):
                        rollouts_by_id[rec["id"]].append(rec)
                if done_n % 20 == 0 or done_n == len(jobs) or rec.get("has_loop") or rec.get("exec_passed") is False:
                    print(
                        f"  [{phase_name} {done_n:3d}/{len(jobs)}] {rec['id']:14s} rew={rec['reward']:.3f} "
                        f"exec={rec['exec_passed']} loop={rec['has_loop']} fin={rec['finish_reason']} "
                        f"ch={rec['chars']} lat={rec['latency_s']}s err={rec['error'][:40]}",
                        flush=True,
                    )

    # Phase 1: Exact greedy T=0.0 rollout (catches every GatedDeltaNet repetition loop, truncation, & exec failure)
    p1_jobs = []
    for idx, t in enumerate(tasks):
        if (t["id"], "greedy_t0") not in done_keys:
            gt = json.loads(t["solution"]) if isinstance(t["solution"], str) else t["solution"]
            p1_jobs.append((t, gt, "greedy_t0", STANDARD_SYSTEM, args.max_tokens, 0.0, 0.0, 1000 + idx))
    run_phase("greedy_t0", p1_jobs)

    # Phase 2: Loop-free thorough rollout A (presence_penalty=1.15 unlocks clean Carbon/CPT depth)
    p2_jobs = []
    for idx, t in enumerate(tasks):
        if (t["id"], "thorough_clean_a") not in done_keys:
            gt = json.loads(t["solution"]) if isinstance(t["solution"], str) else t["solution"]
            p2_jobs.append((t, gt, "thorough_clean_a", THOROUGH_SYSTEM, args.max_tokens, 0.35, 1.15, 2000 + idx))
    run_phase("thorough_clean_a", p2_jobs)

    # Phase 3: Selective retry B when no clean >= 0.88 chosen exists yet
    p3_jobs = []
    for idx, t in enumerate(tasks):
        if (t["id"], "thorough_clean_b") not in done_keys:
            rs = [r for r in rollouts_by_id.get(t["id"], []) if not r.get("error")]
            clean_best = max(
                (r["reward"] for r in rs if not r.get("has_loop") and r.get("finish_reason") == "stop" and r.get("exec_passed") is not False),
                default=0.0,
            )
            if clean_best < 0.88:
                gt = json.loads(t["solution"]) if isinstance(t["solution"], str) else t["solution"]
                p3_jobs.append((t, gt, "thorough_clean_b", THOROUGH_SYSTEM, args.max_tokens, 0.65, 1.30, 3000 + idx))
    run_phase("thorough_clean_b", p3_jobs)

    # Phase 4: Optional standard noisy contrast for prompts that already have a great chosen but small margin
    if not args.skip_phase4:
        p4_jobs = []
        for idx, t in enumerate(tasks):
            if (t["id"], "standard_alt") not in done_keys:
                rs = [r for r in rollouts_by_id.get(t["id"], []) if not r.get("error")]
                rewards = [r["reward"] for r in rs]
                has_bad = any(r.get("has_loop") or r.get("exec_passed") is False or r.get("finish_reason") != "stop" for r in rs)
                if rewards and max(rewards) >= args.min_chosen and not has_bad and (max(rewards) - min(rewards)) < args.min_margin:
                    gt = json.loads(t["solution"]) if isinstance(t["solution"], str) else t["solution"]
                    p4_jobs.append((t, gt, "standard_alt", STANDARD_SYSTEM, args.max_tokens, 0.85, 0.0, 4000 + idx))
        run_phase("standard_alt", p4_jobs)

    # Build STRICT high-margin, anti-loop, zero-brevity-bias DPO pairs
    dpo_rows = []
    prompt_stats = []
    loop_fix_n = exec_fix_n = trunc_fix_n = 0
    for t in tasks:
        rs = [r for r in rollouts_by_id.get(t["id"], []) if not r.get("error") and r.get("completion")]
        if len(rs) < 2:
            continue
        rs.sort(
            key=lambda x: (
                0 if x.get("has_loop") else 1,
                1 if x.get("exec_passed") is not False else 0,
                1 if x.get("finish_reason") == "stop" else 0,
                x["reward"],
                1 if x.get("chars", 0) <= args.max_chosen_chars else 0,
            ),
            reverse=True,
        )
        best = rs[0]
        losers = [r for r in rs if r["completion"] != best["completion"]]
        losers.sort(
            key=lambda x: (
                0 if x.get("has_loop") else 1,
                0 if x.get("exec_passed") is False else 1,
                0 if x.get("finish_reason") != "stop" else 1,
                x["reward"],
                0 if x.get("mode", "") == "greedy_t0" else 1,
            )
        )
        worst = losers[0]
        margin = round(best["reward"] - worst["reward"], 4)
        user_prompt = next(m["content"] for m in t["messages"] if m["role"] == "user")
        is_loop_fix = bool(worst.get("has_loop")) and not bool(best.get("has_loop"))
        is_exec_fix = (worst.get("exec_passed") is False) and (best.get("exec_passed") is True)
        is_trunc_fix = (worst.get("finish_reason") != "stop") and (best.get("finish_reason") == "stop")
        prompt_stats.append(
            {
                "id": t["id"],
                "domain": t["domain"],
                "best_reward": best["reward"],
                "best_exec": best.get("exec_passed"),
                "best_loop": best.get("has_loop"),
                "best_mode": best.get("mode"),
                "worst_reward": worst["reward"],
                "worst_exec": worst.get("exec_passed"),
                "worst_loop": worst.get("has_loop"),
                "worst_mode": worst.get("mode"),
                "margin": margin,
            }
        )
        if (
            best["reward"] >= args.min_chosen
            and not best.get("has_loop")
            and best.get("exec_passed") is not False
            and best.get("finish_reason") == "stop"
            and best["chars"] <= args.max_chosen_chars
            and (margin >= args.min_margin or is_loop_fix or is_exec_fix or is_trunc_fix)
        ):
            if is_loop_fix:
                loop_fix_n += 1
            if is_exec_fix:
                exec_fix_n += 1
            if is_trunc_fix:
                trunc_fix_n += 1
            dpo_rows.append(
                {
                    "id": f"{t['id']}-v5dpo",
                    "domain": t["domain"],
                    "chosen_reward": best["reward"],
                    "rejected_reward": worst["reward"],
                    "margin": margin,
                    "is_loop_fix": is_loop_fix,
                    "is_exec_fix": is_exec_fix,
                    "is_trunc_fix": is_trunc_fix,
                    "chosen_mode": best.get("mode"),
                    "rejected_mode": worst.get("mode"),
                    "chosen_chars": best["chars"],
                    "rejected_chars": worst["chars"],
                    "messages": [
                        {"role": "system", "content": STANDARD_SYSTEM},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": best["completion"]},
                    ],
                    "rejected_response": worst["completion"],
                }
            )

    out_dpo = Path(args.out_dpo)
    out_dpo.parent.mkdir(parents=True, exist_ok=True)
    with out_dpo.open("w", encoding="utf-8") as f:
        for row in dpo_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    g_rs = [r for rs in rollouts_by_id.values() for r in rs if r.get("mode") == "greedy_t0"]
    t_rs = [r for rs in rollouts_by_id.values() for r in rs if r.get("mode") == "thorough_clean_a"]
    by_dom = defaultdict(int)
    for r in dpo_rows:
        by_dom[r["domain"]] += 1

    summary = {
        "model": args.model,
        "num_prompts": len(tasks),
        "greedy_t0_mean_reward": round(sum(r["reward"] for r in g_rs) / max(len(g_rs), 1), 4),
        "greedy_t0_loops": sum(1 for r in g_rs if r.get("has_loop")),
        "greedy_t0_exec_pass": f"{sum(1 for r in g_rs if r.get('exec_passed') is True)}/{sum(1 for r in g_rs if r.get('exec_passed') is not None)}",
        "thorough_clean_a_mean_reward": round(sum(r["reward"] for r in t_rs) / max(len(t_rs), 1), 4),
        "thorough_clean_a_loops": sum(1 for r in t_rs if r.get("has_loop")),
        "thorough_clean_a_exec_pass": f"{sum(1 for r in t_rs if r.get('exec_passed') is True)}/{sum(1 for r in t_rs if r.get('exec_passed') is not None)}",
        "best_of_k_mean_reward": round(sum(p["best_reward"] for p in prompt_stats) / max(len(prompt_stats), 1), 4),
        "num_dpo_pairs": len(dpo_rows),
        "loop_fix_pairs": loop_fix_n,
        "exec_fix_pairs": exec_fix_n,
        "trunc_fix_pairs": trunc_fix_n,
        "pairs_by_domain": dict(sorted(by_dom.items())),
        "mean_chosen_reward": round(sum(r["chosen_reward"] for r in dpo_rows) / max(len(dpo_rows), 1), 4),
        "mean_rejected_reward": round(sum(r["rejected_reward"] for r in dpo_rows) / max(len(dpo_rows), 1), 4),
        "mean_margin": round(sum(r["margin"] for r in dpo_rows) / max(len(dpo_rows), 1), 4),
        "mean_chosen_chars": round(sum(r["chosen_chars"] for r in dpo_rows) / max(len(dpo_rows), 1), 1),
        "mean_rejected_chars": round(sum(r["rejected_chars"] for r in dpo_rows) / max(len(dpo_rows), 1), 1),
        "prompt_stats": prompt_stats,
    }
    Path(args.out_summary).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== v5 ANTI-LOOP + DEPTH-UNLOCKING RLVR ROLLOUT SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "prompt_stats"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
