#!/usr/bin/env python3
"""InfraBench v1 Evaluation Harness.

Evaluates any OpenAI-compatible model endpoint (e.g. infersvc vLLM serving
Qwen4-35B-A3B base / SFT / RLVR checkpoints) against `eval/benchmarks/infrabench_v1.jsonl`.

Scoring combines:
  1. Executable deterministic checks (`go_syntax`, `yaml_valid`, `bash_syntax`, `json_valid`)
  2. Fine-grained technical checklist assertions (must-include diagnostic commands, kernel/NCCL
     parameters, root causes, and safety/rollback invariants; must-not-hallucinate anti-patterns)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import ssl
import subprocess
import tempfile
import threading
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import yaml

FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)


def call_openai_chat(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int = 3072,
    temperature: float = 0.2,
    timeout: int = 360,
    extra_headers: dict[str, str] | None = None,
    insecure: bool = False,
    disable_thinking: bool = False,
    rag_context: str = "",
) -> tuple[str, str, float]:
    url = base_url.rstrip("/") + "/chat/completions"
    sys_prompt = (
        "You are a Principal Infrastructure & AI Infrastructure Engineer specializing in "
        "Linux kernel, storage, networking/eBPF/RoCEv2, Kubernetes, GPU clusters, and Go operators. "
        "Provide rigorous, concrete, production-ready diagnosis and code."
    )
    if rag_context:
        sys_prompt = sys_prompt + "\n\n" + rag_context
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    if extra_headers:
        headers.update(extra_headers)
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
    msg = body["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if not reasoning and "<think>" in content and "</think>" in content:
        m = re.search(r"<think>(.*?)</think>(.*)", content, re.DOTALL)
        if m:
            reasoning = m.group(1).strip()
            content = m.group(2).strip()
    return reasoning, content, dt


def run_exec_check(kind: str, text: str) -> bool:
    blocks = FENCE_RE.findall(text)
    if kind == "yaml_valid":
        yml_blocks = [c.strip() for l, c in blocks if l.lower() in ("yaml", "yml")]
        if not yml_blocks:
            return False
        try:
            for b in yml_blocks:
                docs = list(yaml.safe_load_all(b))
                if not docs:
                    return False
            return True
        except Exception:
            return False
    if kind == "go_syntax":
        go_blocks = [c.strip() for l, c in blocks if l.lower() in ("go", "golang")]
        if not go_blocks:
            return False
        gofmt = shutil.which("gofmt")
        if not gofmt:
            return "func " in go_blocks[0]
        for b in go_blocks:
            wrapped = b if re.search(r"^\s*package\s+\w+", b, re.MULTILINE) else "package snippet\n" + b
            res = subprocess.run([gofmt, "-e"], input=wrapped, capture_output=True, text=True, timeout=5)
            if res.returncode != 0:
                return False
        return True
    if kind == "bash_syntax":
        sh_blocks = [c.strip() for l, c in blocks if l.lower() in ("bash", "sh")]
        if not sh_blocks:
            return False
        for b in sh_blocks:
            with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as f:
                f.write(b)
                p = f.name
            try:
                res = subprocess.run(["bash", "-n", p], capture_output=True, text=True, timeout=5)
                if res.returncode != 0:
                    return False
            finally:
                os.unlink(p)
        return True
    return True


def score_response(task: dict, reasoning: str, content: str) -> dict:
    full_lower = (reasoning + "\n" + content).lower()
    content_lower = content.lower()

    checklist = task.get("checklist", [])
    hits = 0
    details = []
    for item in checklist:
        # Each checklist item is a list of alternative regex/substrings (any match passes)
        patterns = item["any_of"]
        scope = full_lower if item.get("allow_in_reasoning", False) else content_lower
        matched = any(re.search(pat, scope, re.IGNORECASE) for pat in patterns)
        if matched:
            hits += 1
        details.append({"criterion": item["name"], "passed": matched})

    checklist_score = hits / len(checklist) if checklist else 1.0

    # Penalty for forbidden anti-patterns / hallucinations
    penalties = 0
    for anti in task.get("forbidden", []):
        if re.search(anti, content_lower, re.IGNORECASE):
            penalties += 1
    penalty_factor = max(0.0, 1.0 - 0.25 * penalties)

    exec_check = task.get("exec_check")
    if exec_check:
        exec_ok = run_exec_check(exec_check, content)
        total = (0.4 * (1.0 if exec_ok else 0.0) + 0.6 * checklist_score) * penalty_factor
    else:
        exec_ok = None
        total = checklist_score * penalty_factor

    return {
        "id": task["id"],
        "domain": task["domain"],
        "score": round(total, 4),
        "checklist_score": round(checklist_score, 4),
        "exec_check": exec_check,
        "exec_passed": exec_ok,
        "penalties": penalties,
        "details": details,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="eval/benchmarks/infrabench_v1.jsonl")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--timeout", type=int, default=360)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--header", action="append", default=[], help="Extra HTTP header 'Key: Value'")
    ap.add_argument("--insecure", action="store_true", help="Skip TLS verification for self-signed dev gateways")
    ap.add_argument("--disable-thinking", action="store_true", help="Send chat_template_kwargs.enable_thinking=False")
    ap.add_argument("--rag-chunks", default="", help="Optional path to rag_chunks.jsonl for Hybrid BM25 RAG evaluation")
    ap.add_argument("--resume", action="store_true", help="Resume from <out>.progress.jsonl if present")
    args = ap.parse_args()

    rag_index = None
    if args.rag_chunks:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "web"))
        from rag import InfraBM25Index
        rag_index = InfraBM25Index(args.rag_chunks)
        print(f"Loaded Hybrid BM25 RAG index: {len(rag_index.docs)} chunks", flush=True)

    extra_headers: dict[str, str] = {}
    for h in args.header:
        if ":" in h:
            k, v = h.split(":", 1)
            extra_headers[k.strip()] = v.strip()

    tasks = [json.loads(line) for line in open(args.bench, encoding="utf-8") if line.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = out_path.with_suffix(out_path.suffix + ".progress.jsonl")

    done_by_id: dict[str, dict] = {}
    if args.resume and progress_path.exists():
        for line in open(progress_path, encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                if not rec.get("error"):
                    done_by_id[rec["id"]] = rec
        print(f"Resumed {len(done_by_id)}/{len(tasks)} completed tasks from {progress_path}", flush=True)
    elif progress_path.exists():
        progress_path.unlink()

    lock = threading.Lock()

    def _run_one(task: dict) -> dict:
        if task["id"] in done_by_id:
            return done_by_id[task["id"]]
        last_err = ""
        for attempt in range(args.retries + 1):
            try:
                rag_ctx = ""
                if rag_index is not None:
                    hits = rag_index.search(task["prompt"], top_k=4, max_chars_total=5200)
                    rag_ctx = rag_index.format_context(hits)
                reasoning, content, dt = call_openai_chat(
                    args.base_url,
                    args.api_key,
                    args.model,
                    task["prompt"],
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    extra_headers=extra_headers,
                    insecure=args.insecure,
                    disable_thinking=args.disable_thinking,
                    rag_context=rag_ctx,
                )
                sc = score_response(task, reasoning, content)
                sc["latency_s"] = round(dt, 2)
                sc["reasoning_chars"] = len(reasoning)
                sc["content_chars"] = len(content)
                sc["response"] = content
                with lock:
                    with open(progress_path, "a", encoding="utf-8") as pf:
                        pf.write(json.dumps(sc, ensure_ascii=False) + "\n")
                return sc
            except Exception as exc:
                last_err = str(exc)
                if attempt < args.retries:
                    time.sleep(3 * (attempt + 1))
        return {
            "id": task["id"],
            "domain": task["domain"],
            "score": 0.0,
            "error": last_err,
        }

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for res in ex.map(_run_one, tasks):
            results.append(res)
            print(
                f"[{len(results):02d}/{len(tasks)}] [{res['id']}] domain={res['domain']} "
                f"score={res['score']:.3f} exec={res.get('exec_passed')} lat={res.get('latency_s', 0)}s err={res.get('error','')}",
                flush=True,
            )

    by_domain = defaultdict(list)
    for r in results:
        by_domain[r["domain"]].append(r["score"])

    summary = {
        "model": args.model,
        "benchmark": args.bench,
        "num_tasks": len(results),
        "overall_score": round(sum(r["score"] for r in results) / max(len(results), 1) * 100, 2),
        "domain_scores": {
            k: round(sum(v) / len(v) * 100, 2) for k, v in sorted(by_domain.items())
        },
        "avg_latency_s": round(
            sum(r.get("latency_s", 0.0) for r in results) / max(len(results), 1), 2
        ),
        "results": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
