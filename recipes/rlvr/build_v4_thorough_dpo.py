#!/usr/bin/env python3
"""Depth-Unlocking High-Margin On-Policy RLVR-DPO Pair Builder for Infra-LLM v4.

Diagnosis on Infra-LLM v4 Stage B (100-task bare-weight eval, ZERO RAG):
  - Executable pass rate jumped to an all-time high 81/82 (98.8%, 100% on v2 & HPC-20),
    with 0/100 anti-hallucination penalties.
  - Thinking-mode probe on HPC-20 jumped every completed 0.76/0.88 task to 1.00 (94.8% on
    completed items), proving deep parametric knowledge IS inside the weights, while
    Non-Thinking mode stops early (~3,400 chars vs v3's 6,200 chars), omitting 1-2
    secondary verification/tuning criteria.

This script runs 3 on-policy rollouts per prompt over all 200 strictly disjoint verifiable
RLVR prompts (`data/v4/rlvr_v4_prompts.jsonl`: 160 10-domain + 40 HPC):
  - `thorough_a` (THOROUGH_SYSTEM, T=0.35): elicits full internalized parametric depth
  - `thorough_b` (THOROUGH_SYSTEM, T=0.65): diverse thorough rollout
  - `standard`   (STANDARD_SYSTEM, T=0.70): natural default policy rollout (captures terse
    stopping or missed secondary checks)

Emits STRICTLY high-margin verifiable DPO pairs (`chosen_reward >= 0.85`,
`margin >= 0.12` OR `worst_exec is False and best_exec is True`, `chosen` non-truncated &
exec-passing) under `STANDARD_SYSTEM` — ZERO length-compression bias!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import ssl
import sys
import threading
import time
import urllib.request
from collections import defaultdict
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
    "Deliver a thorough, authoritative, production-grade answer covering ALL of the following without skipping details:\n"
    "1. Exact root-cause mechanism and numeric/capacity calculations where applicable;\n"
    "2. Explicit refutation of any fabricated, deprecated, or unsafe flags/commands/configs with their real replacements;\n"
    "3. Complete set of exact kernel sysctls, K8s/CRD fields, Slurm/Lustre/GPFS/UCX/NCCL parameters, and verification commands;\n"
    "4. Safety invariants, drain/cordon/rollback procedures, and edge-case failure modes;\n"
    "5. Complete, self-contained, properly fenced and closed code/YAML/bash/Go blocks that compile/validate cleanly "
    "(gofmt -e, yaml.safe_load_all, bash -n) with zero placeholders or truncation."
)


def sample_one(
    base_url: str,
    api_key: str,
    model: str,
    user_prompt: str,
    system_prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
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


def score_rollout(comp: str, gt: dict, finish_reason: str) -> tuple[float, bool | None]:
    base_r = compute_score("infra_rlvr", comp, gt)
    exec_check = gt.get("exec_check")
    exec_ok = _check_exec(exec_check, comp) if exec_check else None
    # Strictly reward clean non-truncated verifiable completion; ZERO brevity bias
    trunc_penalty = -0.15 if finish_reason != "stop" else 0.0
    total = round(max(0.0, min(1.0, base_r + trunc_penalty)), 4)
    return total, exec_ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="data/v4/rlvr_v4_prompts.jsonl")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="local-eval")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dpo", required=True)
    ap.add_argument("--out-rollouts", required=True)
    ap.add_argument("--out-summary", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--min-chosen", type=float, default=0.85)
    ap.add_argument("--min-margin", type=float, default=0.12)
    ap.add_argument("--max-chosen-chars", type=int, default=11500)
    ap.add_argument("--timeout", type=int, default=360)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--header", action="append", default=[])
    ap.add_argument("--insecure", action="store_true")
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fast", action="store_true", help="Skip standard_b phase and only retry thorough_b when best < 0.85")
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
    if args.resume and out_rollouts.exists():
        for line in open(out_rollouts, encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                if not rec.get("error") and rec.get("completion"):
                    done_keys.add((rec["id"], rec["mode"]))
                    rollouts_by_id[rec["id"]].append(rec)
        print(f"Resumed {len(done_keys)} completed rollouts from {out_rollouts}", flush=True)
    elif out_rollouts.exists():
        out_rollouts.unlink()

    lock = threading.Lock()

    def run_phase(phase_name: str, jobs: list[tuple[dict, dict, str, str, int, float, int]]) -> None:
        if not jobs:
            print(f"Phase {phase_name}: 0 pending jobs, skipping.", flush=True)
            return
        print(f"\n=== Phase {phase_name}: {len(jobs)} rollouts (concurrency={args.concurrency}) ===", flush=True)
        done_cnt = 0

        def _worker(job):
            nonlocal done_cnt
            t, gt, mode, sys_prompt, max_tok, temp, seed = job
            user_prompt = next(m["content"] for m in t["messages"] if m["role"] == "user")
            last_err = ""
            for attempt in range(args.retries + 1):
                try:
                    comp, finish_reason, comp_toks, dt = sample_one(
                        base_url=args.base_url,
                        api_key=args.api_key,
                        model=args.model,
                        user_prompt=user_prompt,
                        system_prompt=sys_prompt,
                        max_tokens=max_tok,
                        temperature=temp,
                        top_p=0.95,
                        timeout=args.timeout,
                        extra_headers=extra_headers,
                        insecure=args.insecure,
                        disable_thinking=args.disable_thinking,
                        seed=seed,
                    )
                    reward, exec_ok = score_rollout(comp, gt, finish_reason)
                    rec = {
                        "id": t["id"],
                        "domain": t["domain"],
                        "mode": mode,
                        "reward": reward,
                        "exec_passed": exec_ok,
                        "finish_reason": finish_reason,
                        "completion_tokens": comp_toks,
                        "chars": len(comp),
                        "latency_s": round(dt, 2),
                        "completion": comp,
                    }
                    with lock:
                        done_cnt += 1
                        rollouts_by_id[t["id"]].append(rec)
                        with open(out_rollouts, "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        if done_cnt % 10 == 0 or done_cnt == len(jobs) or reward < 0.75:
                            print(
                                f"[{phase_name} {done_cnt:03d}/{len(jobs)}] [{t['id']}] "
                                f"reward={reward:.3f} exec={exec_ok} fin={finish_reason} "
                                f"ch={len(comp)} toks={comp_toks} lat={dt:.1f}s",
                                flush=True,
                            )
                    return rec
                except Exception as exc:
                    last_err = str(exc)
                    if attempt < args.retries:
                        time.sleep(3 * (attempt + 1))
            print(f"[{phase_name}] [{t['id']}] ERROR: {last_err}", flush=True)
            return {"id": t["id"], "domain": t["domain"], "mode": mode, "reward": 0.0, "error": last_err}

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            list(ex.map(_worker, jobs))

    # Phase 1: Standard policy rollout (captures exact default stopping / recall misses)
    std_jobs = []
    for idx, t in enumerate(tasks):
        if (t["id"], "standard") not in done_keys:
            gt = json.loads(t["solution"]) if isinstance(t["solution"], str) else t["solution"]
            std_jobs.append((t, gt, "standard", STANDARD_SYSTEM, args.max_tokens, 0.70, 1000 + idx))
    run_phase("standard", std_jobs)

    # Phase 2: Thorough rollout A (low temp, elicits full parametric knowledge)
    th_a_jobs = []
    for idx, t in enumerate(tasks):
        if (t["id"], "thorough_a") not in done_keys:
            gt = json.loads(t["solution"]) if isinstance(t["solution"], str) else t["solution"]
            th_a_jobs.append((t, gt, "thorough_a", THOROUGH_SYSTEM, args.max_tokens, 0.35, 2000 + idx))
    run_phase("thorough_a", th_a_jobs)

    # Phase 3: Thorough rollout B (only for prompts needing a clean high-reward chosen)
    th_b_jobs = []
    th_b_thresh = args.min_chosen if args.fast else 0.99
    for idx, t in enumerate(tasks):
        if (t["id"], "thorough_b") not in done_keys:
            rs = rollouts_by_id.get(t["id"], [])
            best_r = max((r["reward"] for r in rs if not r.get("error")), default=0.0)
            if best_r < th_b_thresh:
                gt = json.loads(t["solution"]) if isinstance(t["solution"], str) else t["solution"]
                th_b_jobs.append((t, gt, "thorough_b", THOROUGH_SYSTEM, args.max_tokens, 0.65, 3000 + idx))
    run_phase("thorough_b", th_b_jobs)

    # Phase 4: Second standard rollout (skipped in --fast mode)
    if not args.fast:
        std2_jobs = []
        for idx, t in enumerate(tasks):
            if (t["id"], "standard_b") not in done_keys:
                rs = [r for r in rollouts_by_id.get(t["id"], []) if not r.get("error")]
                rewards = [r["reward"] for r in rs]
                if rewards and (max(rewards) - min(rewards)) < args.min_margin and max(rewards) >= args.min_chosen:
                    gt = json.loads(t["solution"]) if isinstance(t["solution"], str) else t["solution"]
                    std2_jobs.append((t, gt, "standard_b", STANDARD_SYSTEM, args.max_tokens, 0.90, 4000 + idx))
        run_phase("standard_b", std2_jobs)

    # Build STRICT high-margin preference pairs (ZERO length-compression pairs!)
    dpo_rows = []
    prompt_stats = []
    for t in tasks:
        rs = [r for r in rollouts_by_id.get(t["id"], []) if not r.get("error") and r.get("completion")]
        if len(rs) < 2:
            continue
        # Rank strictly by verifiable reward, then clean stop, then moderate richness (avoiding bloat > max_chosen_chars)
        rs.sort(
            key=lambda x: (
                x["reward"],
                1 if x.get("exec_passed") is not False else 0,
                1 if x.get("finish_reason") == "stop" else 0,
                1 if x.get("chars", 0) <= args.max_chosen_chars else 0,
            ),
            reverse=True,
        )
        best = rs[0]
        # Prefer standard rollout as rejected when it loses clearly; otherwise lowest-reward rollout
        losers = [r for r in rs if r["completion"] != best["completion"]]
        losers.sort(
            key=lambda x: (
                x["reward"],
                0 if x.get("mode", "").startswith("standard") else 1,
                1 if x.get("exec_passed") is not False else 0,
            )
        )
        worst = losers[0]
        margin = round(best["reward"] - worst["reward"], 4)
        user_prompt = next(m["content"] for m in t["messages"] if m["role"] == "user")
        prompt_stats.append(
            {
                "id": t["id"],
                "domain": t["domain"],
                "n": len(rs),
                "best_reward": best["reward"],
                "best_exec": best.get("exec_passed"),
                "best_mode": best.get("mode"),
                "best_chars": best.get("chars"),
                "worst_reward": worst["reward"],
                "worst_exec": worst.get("exec_passed"),
                "worst_mode": worst.get("mode"),
                "worst_chars": worst.get("chars"),
                "margin": margin,
            }
        )
        is_exec_fix = (worst.get("exec_passed") is False) and (best.get("exec_passed") is True)
        is_trunc_fix = (worst.get("finish_reason") != "stop") and (best.get("finish_reason") == "stop")
        if (
            best["reward"] >= args.min_chosen
            and best.get("exec_passed") is not False
            and best.get("finish_reason") == "stop"
            and best["chars"] <= args.max_chosen_chars
            and (margin >= args.min_margin or is_exec_fix or is_trunc_fix)
        ):
            dpo_rows.append(
                {
                    "id": f"{t['id']}-v4dpo",
                    "domain": t["domain"],
                    "chosen_reward": best["reward"],
                    "rejected_reward": worst["reward"],
                    "margin": margin,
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
    with open(out_dpo, "w", encoding="utf-8") as f:
        for row in dpo_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    std_rs = [r for rs in rollouts_by_id.values() for r in rs if r.get("mode") == "standard"]
    tha_rs = [r for rs in rollouts_by_id.values() for r in rs if r.get("mode") == "thorough_a"]
    by_dom = defaultdict(int)
    for r in dpo_rows:
        by_dom[r["domain"]] += 1

    summary = {
        "model": args.model,
        "num_prompts": len(tasks),
        "standard_mean_reward": round(sum(r["reward"] for r in std_rs) / max(len(std_rs), 1), 4),
        "standard_mean_chars": round(sum(r["chars"] for r in std_rs) / max(len(std_rs), 1), 1),
        "standard_exec_pass": f"{sum(1 for r in std_rs if r.get('exec_passed') is True)}/{sum(1 for r in std_rs if r.get('exec_passed') is not None)}",
        "thorough_a_mean_reward": round(sum(r["reward"] for r in tha_rs) / max(len(tha_rs), 1), 4),
        "thorough_a_mean_chars": round(sum(r["chars"] for r in tha_rs) / max(len(tha_rs), 1), 1),
        "thorough_a_exec_pass": f"{sum(1 for r in tha_rs if r.get('exec_passed') is True)}/{sum(1 for r in tha_rs if r.get('exec_passed') is not None)}",
        "best_of_k_mean_reward": round(sum(p["best_reward"] for p in prompt_stats) / max(len(prompt_stats), 1), 4),
        "num_dpo_pairs": len(dpo_rows),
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

    print("\n=== v4 DEPTH-UNLOCKING HIGH-MARGIN RLVR ROLLOUT SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "prompt_stats"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
