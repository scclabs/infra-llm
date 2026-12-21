#!/usr/bin/env python3
"""On-Policy Verifiable RLVR Rollout & Preference Pair Builder for ms-swift DPO/RPO.

Samples on-policy completions from a live `scclabs/infersvc` OpenAI-compatible
endpoint (M3 SFT v1) across two grouped rollout modes:
  - `concise` (self-play conciseness + syntax-completeness guidance, fast batches)
  - `standard` (exact default system prompt capturing natural SFT v1 failure modes)
  - optional adaptive `concise_retry` only for prompts whose best reward < 0.75

Scores every rollout deterministically via `recipes/rlvr/infra_reward.py`
(`gofmt -e`, `yaml.safe_load_all`, `bash -n`, technical checklist assertions,
forbidden anti-pattern penalties) plus a non-truncation check (`finish_reason == "stop"`),
and exports verified `(chosen, rejected)` preference pairs under the STANDARD system
prompt in `ms-swift` native DPO JSONL format (`messages` + `rejected_response`).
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

CONCISE_SYSTEM = (
    "You are a Principal Infrastructure & AI Infrastructure Engineer specializing in "
    "Linux kernel, storage, networking/eBPF/RoCEv2, Kubernetes, GPU clusters, and Go operators. "
    "Be concise and information-dense (no ASCII art diagrams, no filler, stay well under 1500 tokens). "
    "Provide exact root-cause diagnosis with all key kernel/K8s/RDMA parameters, followed by ONE complete, "
    "self-contained, properly fenced and closed code block (```bash, ```yaml, or ```go with valid package/func) "
    "that passes bash -n, yaml.safe_load_all, or gofmt -e with zero placeholders."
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
    # Non-truncation verifiable bonus (+0.05) when output finishes cleanly and passes exec_check
    clean_bonus = 0.05 if (finish_reason == "stop" and exec_ok is not False) else 0.0
    total = round(min(1.0, base_r + clean_bonus), 4)
    return total, exec_ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="data/processed/rlvr_grpo_swift.jsonl")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="local-eval")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dpo", required=True)
    ap.add_argument("--out-rollouts", required=True)
    ap.add_argument("--out-summary", required=True)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--concise-max-tokens", type=int, default=2048)
    ap.add_argument("--standard-max-tokens", type=int, default=2304)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--header", action="append", default=[])
    ap.add_argument("--insecure", action="store_true")
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--adaptive-retry", action="store_true", help="Retry concise mode once on prompts with best < 0.75")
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
                        print(
                            f"[{phase_name} {done_cnt:02d}/{len(jobs)}] [{t['id']}] "
                            f"reward={reward:.3f} exec={exec_ok} fin={finish_reason} "
                            f"toks={comp_toks} lat={dt:.1f}s",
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

    # Phase 1: Concise self-play rollouts grouped together (fast batches!)
    concise_jobs = []
    for idx, t in enumerate(tasks):
        if (t["id"], "concise") not in done_keys:
            gt = json.loads(t["solution"]) if isinstance(t["solution"], str) else t["solution"]
            concise_jobs.append((t, gt, "concise", CONCISE_SYSTEM, args.concise_max_tokens, 0.55, 1000 + idx))
    run_phase("concise", concise_jobs)

    # Phase 2: Standard-prompt on-policy rollouts grouped together
    standard_jobs = []
    for idx, t in enumerate(tasks):
        if (t["id"], "standard") not in done_keys:
            gt = json.loads(t["solution"]) if isinstance(t["solution"], str) else t["solution"]
            standard_jobs.append((t, gt, "standard", STANDARD_SYSTEM, args.standard_max_tokens, 0.80, 2000 + idx))
    run_phase("standard", standard_jobs)

    # Optional Phase 3: Adaptive concise retry ONLY for prompts without a clean high-reward chosen yet
    if args.adaptive_retry:
        retry_jobs = []
        for idx, t in enumerate(tasks):
            if (t["id"], "concise_retry") in done_keys:
                continue
            rs = rollouts_by_id.get(t["id"], [])
            best_r = max((r["reward"] for r in rs), default=0.0)
            best_exec = any(r.get("exec_passed") is True and r.get("finish_reason") == "stop" for r in rs)
            if best_r < 0.75 or not best_exec:
                gt = json.loads(t["solution"]) if isinstance(t["solution"], str) else t["solution"]
                retry_jobs.append((t, gt, "concise_retry", CONCISE_SYSTEM, args.concise_max_tokens, 0.75, 3000 + idx))
        run_phase("concise_retry", retry_jobs)

    # Construct verified on-policy DPO preference pairs under STANDARD_SYSTEM
    dpo_rows = []
    prompt_stats = []
    for t in tasks:
        rs = [r for r in rollouts_by_id.get(t["id"], []) if not r.get("error") and r.get("completion")]
        if len(rs) < 2:
            continue
        # Rank primarily by verifiable reward, secondarily by non-truncation and conciseness
        rs.sort(
            key=lambda x: (
                x["reward"],
                1 if x.get("finish_reason") == "stop" else 0,
                -x.get("chars", 0),
            ),
            reverse=True,
        )
        best = rs[0]
        worst = rs[-1]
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
                "worst_reward": worst["reward"],
                "worst_exec": worst.get("exec_passed"),
                "worst_mode": worst.get("mode"),
                "margin": margin,
            }
        )
        # Emit pair when chosen is cleanly verified AND beats rejected by reward margin OR conciseness/non-truncation
        is_concise_win = (
            best["reward"] >= worst["reward"]
            and best.get("finish_reason") == "stop"
            and best.get("exec_passed") is not False
            and (worst.get("finish_reason") == "length" or best["chars"] <= worst["chars"] * 0.72)
        )
        if (
            best["reward"] >= 0.65
            and best.get("exec_passed") is not False
            and best["completion"] != worst["completion"]
            and (margin >= 0.05 or is_concise_win)
        ):
            dpo_rows.append(
                {
                    "id": f"{t['id']}-dpo",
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
    con_rs = [r for rs in rollouts_by_id.values() for r in rs if r.get("mode") == "concise"]
    summary = {
        "model": args.model,
        "num_prompts": len(tasks),
        "standard_mean_reward": round(sum(r["reward"] for r in std_rs) / max(len(std_rs), 1), 4),
        "standard_exec_pass": f"{sum(1 for r in std_rs if r.get('exec_passed') is True)}/{sum(1 for r in std_rs if r.get('exec_passed') is not None)}",
        "concise_mean_reward": round(sum(r["reward"] for r in con_rs) / max(len(con_rs), 1), 4),
        "concise_exec_pass": f"{sum(1 for r in con_rs if r.get('exec_passed') is True)}/{sum(1 for r in con_rs if r.get('exec_passed') is not None)}",
        "best_of_k_mean_reward": round(sum(p["best_reward"] for p in prompt_stats) / max(len(prompt_stats), 1), 4),
        "num_dpo_pairs": len(dpo_rows),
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

    print("\n=== ON-POLICY RLVR ROLLOUT SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "prompt_stats"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
