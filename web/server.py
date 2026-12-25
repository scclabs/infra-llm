#!/usr/bin/env python3
"""Infra-LLM Side-by-Side Comparison Arena Server.

Pure Python 3.12 standard-library server featuring:
- Decoupled server-side Resumable Job Store (generation survives mobile screen
  locks, tab switches, Wi-Fi/5G handoffs, and browser refreshes).
- Strictly idempotent `from_seq` / `seq` chunk delivery (impossible to duplicate
  or restart streamed text on reconnect).
- RFC 9112 `Transfer-Encoding: chunked` SSE streaming with 10s keep-alive pings
  and incremental JSON polling fallback (`GET /api/jobs/<id>?after=<seq>`).
- Compatible with both `vLLM` (including `reasoning_content` + `stream_options`)
  and `ms-swift` OpenAI-compatible backends.
- Deterministic post-generation code verification (fence closure, bash -n,
  YAML, Go, Python AST, JSON).
"""

from __future__ import annotations

import ast
import concurrent.futures
import http.client
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None

try:
    from rag import InfraBM25Index  # type: ignore
except Exception:  # pragma: no cover
    InfraBM25Index = None

try:
    from web_search import InfraWebSearcher  # type: ignore
except Exception:  # pragma: no cover
    InfraWebSearcher = None

PORT = int(os.environ.get("PORT", "8080"))
STATIC_DIR = Path(os.environ.get("STATIC_DIR", str(Path(__file__).resolve().parent / "static")))
RAG_CHUNKS_PATH = os.environ.get("RAG_CHUNKS_PATH", "/app/rag/rag_chunks.jsonl")
UPSTREAM_TIMEOUT = int(os.environ.get("UPSTREAM_TIMEOUT", "600"))
MODEL_MAX_LEN = int(os.environ.get("MODEL_MAX_LEN", "32768"))
DEFAULT_MAX_TOKENS = int(os.environ.get("DEFAULT_MAX_TOKENS", "16384"))
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "24576"))
DEFAULT_THINKING_BUDGET = int(os.environ.get("DEFAULT_THINKING_BUDGET", "4096"))
MAX_JOBS = 200
JOB_TTL_SECONDS = 7200

FAVICON_SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    b'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    b'<stop offset="0%" stop-color="#0ea5e9"/><stop offset="100%" stop-color="#10b981"/>'
    b"</linearGradient></defs>"
    b'<rect width="32" height="32" rx="8" fill="url(#g)"/>'
    b'<text x="16" y="21.5" text-anchor="middle" fill="#fff" '
    b'font-family="system-ui,sans-serif" font-size="14" font-weight="800">IL</text>'
    b"</svg>"
)

TARGETS: dict[str, dict[str, Any]] = {
    "base": {
        "id": "base",
        "name": "Base Qwen/Qwen3.5-122B-A10B",
        "short_name": "Base 122B",
        "badge": "Zero-shot · ModelDock v1 · FP8",
        "api_url": os.environ.get(
            "BASE_API_URL", "http://qwen35-122b-base.infra-llm.svc.cluster.local:8000"
        ).rstrip("/"),
        "model": os.environ.get("BASE_MODEL_ID", "qwen35-122b-base"),
        "api_key": os.environ.get("BASE_API_KEY", "local-arena"),
        "extra_header": os.environ.get("BASE_EXTRA_HEADER", ""),
        "engine": os.environ.get("BASE_ENGINE", "auto"),
        "metrics": {
            "overall": 89.7,
            "v2_extra40": 72.25,
            "hpc_20": 92.0,
            "stress_20": 90.15,
            "combined_120": 84.34,
            "exec_pass": "88/98 (89.8%)",
            "domains": {
                "ai_infra": 83.6,
                "linux_ebpf": 96.8,
                "k8s_ops": 82.4,
                "infra_dev": 96.0,
            },
        },
    },
    "final": {
        "id": "final",
        "name": "Infra-LLM v5 (122B-A10B Zero-RAG)",
        "short_name": "Infra-LLM v5",
        "badge": "256-Expert CPT + Carbon RFT + RLVR-DPO · Zero-RAG",
        "api_url": os.environ.get(
            "FINAL_API_URL", "http://infra-llm-v5-122b.infra-llm.svc.cluster.local:8000"
        ).rstrip("/"),
        "model": os.environ.get("FINAL_MODEL_ID", "infra-llm-v5-qwen35-122b-a10b"),
        "api_key": os.environ.get("FINAL_API_KEY", "local-arena"),
        "extra_header": os.environ.get("FINAL_EXTRA_HEADER", ""),
        "engine": os.environ.get("FINAL_ENGINE", "auto"),
        "metrics": {
            "overall": 90.8,
            "v2_extra40": 80.8,
            "hpc_20": 93.0,
            "stress_20": 97.0,
            "combined_120": 88.87,
            "exec_pass": "96/98 (98.0%)",
            "domains": {
                "ai_infra": 89.0,
                "linux_ebpf": 100.0,
                "k8s_ops": 96.0,
                "infra_dev": 98.0,
                "hpc_supercomputing": 97.0,
                "stress_20": 97.0,
            },
        },
    },
}

DEFAULT_SYSTEM_PROMPT = (
    "You are a Principal Infrastructure & AI Infrastructure Engineer specializing in "
    "Linux kernel, storage, networking/eBPF/RoCEv2, Kubernetes, GPU clusters, and Go operators. "
    "Provide rigorous, concrete, production-ready diagnosis and code."
)

PRESETS: list[dict[str, str]] = [
    {
        "id": "roce-pfc",
        "domain": "AI Infra",
        "tag": "ai",
        "title": "RoCEv2 DCQCN 失效与 PFC 死锁排查脚本",
        "prompt": (
            "64 节点 8×H800 RoCEv2 训练集群中，AllReduce 带宽骤降且交换机频繁触发 PFC Deadlock Watchdog。"
            "宿主机监控显示 `np_cnp_sent = 0`、`rp_cnp_handled = 0`，而训练容器配置了 `NCCL_IB_TC=104`、`NCCL_IB_SL=3`。"
            "请分析完整故障链路根因，并编写一个可通过 `bash -n` 语法校验的 ` ```bash ` 宿主机巡检与修复脚本，检查并配置 `mlx5` 网卡的 `trust dscp`、ECN 与 PFC 队列映射。"
        ),
    },
    {
        "id": "gpu-xid",
        "domain": "AI Infra",
        "tag": "ai",
        "title": "GPU Xid 63/64/79 掉卡分析与 K8s 自动隔离",
        "prompt": (
            "某 GPU 计算节点 `gpu-node-017` 在训练时异常退出，`dmesg -T` 出现：\n"
            "`NVRM: Xid (PCI:0000:c1:00): 63, Row Remapper: New row remapping pending (DBE)`\n"
            "`NVRM: Xid (PCI:0000:c1:00): 64, Row Remapper: Failure to remap row`\n"
            "`NVRM: Xid (PCI:0000:c1:00): 79, GPU has fallen off the bus.`\n"
            "`pcieport 0000:c0:01.0: AER: Uncorrected (Fatal) error received: 0000:c1:00.0`\n\n"
            "请解释 Xid 63/64/79 的硬件含义与不可通过重启恢复的原因，并编写一个可通过 `bash -n` 校验的 ` ```bash ` 巡检与 K8s 隔离脚本（使用 `$NODE_NAME`、`$BDF` 变量），检查 PCIe 在线状态、采集 Row Remapper/ECC 与 AER 日志并执行 `cordon` + `taint`。"
        ),
    },
    {
        "id": "thp-softlockup",
        "domain": "Linux/eBPF",
        "tag": "linux",
        "title": "THP Order-9 内存碎片与 Soft Lockup 调优",
        "prompt": (
            "一台 512 GiB 内存的数据库宿主机仍有 95 GiB 可用内存，但高峰期频繁触发 `watchdog: BUG: soft lockup` 且 `compact_stall` 飙升，`/sys/kernel/mm/transparent_hugepage/defrag` 当前为 `always`。"
            "请解释外部内存碎片导致 Order-9 (2MiB) 分配阻塞的内核机制，并给出一个可通过 `bash -n` 校验的 ` ```bash ` 诊断与在线安全调优脚本（采集 `/proc/buddyinfo`、`/proc/vmstat`，调整 THP defrag 与 `vm.min_free_kbytes`/`vm.compaction_proactiveness`）。"
        ),
    },
    {
        "id": "k8s-multiattach",
        "domain": "K8s Ops",
        "tag": "k8s",
        "title": "Pod Terminating 卡死 + PVC Multi-Attach 恢复",
        "prompt": (
            "Kubernetes 集群中某有状态应用因节点失联发生重建，旧 Pod 一直卡在 `Terminating` 状态，新 Pod 调度到健康节点后持续报错 `Multi-Attach error for volume \"pvc-xxx\" Volume is already exclusively attached to one node and can't be attached to another`。"
            "请给出根因链路、3 条关键排查命令，以及避免脑裂数据损坏的安全恢复步骤（明确说明为何不能盲目 `--force --grace-period=0`）。"
        ),
    },
    {
        "id": "k8s-webhook",
        "domain": "K8s Ops",
        "tag": "k8s",
        "title": "Admission Webhook failurePolicy 死锁修复",
        "prompt": (
            "安全团队上线了一个 `ValidatingWebhookConfiguration`，设置 `failurePolicy: Fail` 且 `timeoutSeconds: 30`，未排除系统命名空间。当 webhook Pod 全部重启后，整个集群无法新建任何 Pod（包括 webhook 自身），且 kube-apiserver APF 队列被打满。"
            "请解释循环死锁与 APF 耗尽根因，并给出可直接通过 YAML 校验的修复版 ` ```yaml `（包含 `ValidatingWebhookConfiguration` 排除 `kube-system`/`security-system`、合理 `timeoutSeconds`、以及 `policy/v1` `PodDisruptionBudget`）。"
        ),
    },
    {
        "id": "go-concurrency",
        "domain": "Infra Dev",
        "tag": "dev",
        "title": "Go 并发 HTTP 探测器竞态与泄漏重构",
        "prompt": (
            "以下 Go 健康检查函数在生产环境出现 goroutine 泄漏、slice data race 以及大量 TIME_WAIT 连接耗尽：\n"
            "```go\n"
            "func ProbeAll(urls []string) []error {\n"
            "    var errs []error\n"
            "    ch := make(chan error)\n"
            "    for _, u := range urls {\n"
            "        go func() {\n"
            "            resp, err := http.Get(u)\n"
            "            if err != nil { ch <- err; return }\n"
            "            errs = append(errs, nil)\n"
            "            ch <- nil\n"
            "            _ = resp\n"
            "        }()\n"
            "    }\n"
            "    return errs\n"
            "}\n"
            "```\n"
            "请逐项指出所有并发与连接管理缺陷，并给出一个完整可编译的 ` ```go ` 重构实现（带 `context.Context` 传播、有界并发、无竞态结果收集、以及完整的 `resp.Body` drain + close 以复用 TCP keep-alive）。"
        ),
    },
]


def _make_connection(base_url: str, timeout: float) -> tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    scheme = parsed.scheme or "http"
    port = parsed.port or (443 if scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    if scheme == "https":
        ctx = ssl._create_unverified_context()
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, port, timeout=timeout, context=ctx
        )
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    return conn, prefix


def _probe_target(target_key: str) -> dict[str, Any]:
    cfg = TARGETS[target_key]
    t0 = time.monotonic()
    status: dict[str, Any] = {
        "id": cfg["id"],
        "name": cfg["name"],
        "short_name": cfg["short_name"],
        "badge": cfg["badge"],
        "model": cfg["model"],
        "metrics": cfg["metrics"],
        "ready": False,
        "latency_ms": None,
        "served_models": [],
        "owned_by": None,
        "error": None,
    }
    conn = None
    try:
        conn, prefix = _make_connection(cfg["api_url"], timeout=3.0)
        headers = {"Accept": "application/json"}
        if cfg.get("api_key"):
            headers["Authorization"] = f"Bearer {cfg['api_key']}"
        if cfg.get("extra_header") and ":" in cfg["extra_header"]:
            k, v = cfg["extra_header"].split(":", 1)
            headers[k.strip()] = v.strip()
        conn.request("GET", f"{prefix}/v1/models", headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        elapsed_ms = round((time.monotonic() - t0) * 1000, 1)
        status["latency_ms"] = elapsed_ms
        if resp.status == 200:
            data = json.loads(body)
            items = data.get("data", [])
            status["ready"] = True
            status["served_models"] = [m.get("id", "") for m in items]
            if items:
                status["owned_by"] = items[0].get("owned_by")
        else:
            status["error"] = f"HTTP {resp.status}"
    except Exception as exc:
        status["error"] = str(exc)[:120]
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return status


def _check_yaml_fallback(code: str) -> tuple[bool, str]:
    lines = code.splitlines()
    non_empty = [ln for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    if not non_empty:
        return False, "empty YAML"
    for i, ln in enumerate(lines, 1):
        if "\t" in ln.split("#", 1)[0]:
            return False, f"tab indent on line {i}"
    has_mapping = any(
        ":" in ln.split("#", 1)[0] or ln.lstrip().startswith("- ") for ln in non_empty
    )
    if not has_mapping:
        return False, "no YAML mappings"
    in_block = False
    block_indent = 0
    for i, ln in enumerate(lines, 1):
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(ln) - len(ln.lstrip(" "))
        if in_block:
            if indent > block_indent:
                continue
            in_block = False
        if re.search(r":\s*[|>][+-]?\d*\s*$", stripped):
            in_block = True
            block_indent = indent
            continue
        in_sq = False
        in_dq = False
        esc = False
        for ch in ln:
            if esc:
                esc = False
                continue
            if ch == "\\" and in_dq:
                esc = True
                continue
            if ch == "'" and not in_dq:
                in_sq = not in_sq
            elif ch == '"' and not in_sq:
                in_dq = not in_dq
            elif ch == "#" and not in_sq and not in_dq:
                break
        if in_sq or in_dq:
            return False, f"unclosed quote on line {i}"
    return True, "ok"


def _strip_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].lstrip()
    if text.startswith("<think>"):
        return ""
    return text


def verify_response(raw_text: str) -> dict[str, Any]:
    content = _strip_think(raw_text)
    fence_matches = list(re.finditer(r"(?m)^[ \t]*```([a-zA-Z0-9_+-]*)[ \t]*$", content))
    fence_count = len(fence_matches)
    fences_closed = (fence_count % 2 == 0)
    unclosed_lang = fence_matches[-1].group(1).strip().lower() if not fences_closed else ""

    checks: list[dict[str, Any]] = []
    if fence_count > 0:
        unclosed_desc = f"未闭合 {unclosed_lang} 代码块" if unclosed_lang else f"未闭合 ({fence_count} 个围栏)"
        checks.append(
            {
                "kind": "fences",
                "label": "代码块完整" if fences_closed else "代码块截断",
                "passed": fences_closed,
                "detail": f"{fence_count // 2} 个代码块" if fences_closed else unclosed_desc,
            }
        )

    blocks = re.findall(r"```([a-zA-Z0-9_+-]*)[ \t]*\n(.*?)```", content, flags=re.DOTALL)
    bash_blocks: list[str] = []
    yaml_blocks: list[str] = []
    go_blocks: list[str] = []
    py_blocks: list[str] = []
    json_blocks: list[str] = []

    for lang_raw, body in blocks:
        lang = lang_raw.strip().lower()
        body_s = body.strip()
        if not body_s:
            continue
        if lang in ("bash", "sh", "shell"):
            bash_blocks.append(body_s)
        elif lang in ("yaml", "yml"):
            yaml_blocks.append(body_s)
        elif lang in ("go", "golang"):
            go_blocks.append(body_s)
        elif lang in ("python", "py"):
            py_blocks.append(body_s)
        elif lang == "json":
            json_blocks.append(body_s)

    if bash_blocks and shutil.which("bash"):
        ok_count = 0
        err_msg = ""
        for code in bash_blocks:
            with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as tf:
                tf.write(code + "\n")
                path = tf.name
            try:
                proc = subprocess.run(
                    ["bash", "-n", path], capture_output=True, text=True, timeout=5
                )
                if proc.returncode == 0:
                    ok_count += 1
                elif not err_msg:
                    err_msg = (proc.stderr or "syntax error").strip().splitlines()[0][:100]
            finally:
                try:
                    os.unlink(path)
                except OSError:
                    pass
        bash_truncated = (not fences_closed) and (unclosed_lang in ("bash", "sh", "shell"))
        passed = ok_count == len(bash_blocks) and not bash_truncated
        checks.append(
            {
                "kind": "bash",
                "label": f"bash -n ({ok_count}/{len(bash_blocks)})",
                "passed": passed,
                "detail": "语法校验通过" if passed else (err_msg or "末尾 bash 代码块截断"),
            }
        )

    if yaml_blocks:
        ok_count = 0
        err_msg = ""
        for code in yaml_blocks:
            if yaml is not None:
                try:
                    docs = [d for d in yaml.safe_load_all(code) if d is not None]
                    if docs:
                        ok_count += 1
                    else:
                        err_msg = err_msg or "empty YAML document"
                except Exception as exc:
                    err_msg = err_msg or str(exc).splitlines()[0][:100]
            else:
                ok, reason = _check_yaml_fallback(code)
                if ok:
                    ok_count += 1
                elif not err_msg:
                    err_msg = reason
        yaml_truncated = (not fences_closed) and (unclosed_lang in ("yaml", "yml"))
        passed = ok_count == len(yaml_blocks) and not yaml_truncated
        checks.append(
            {
                "kind": "yaml",
                "label": f"YAML ({ok_count}/{len(yaml_blocks)})",
                "passed": passed,
                "detail": "解析校验通过" if passed else (err_msg or "末尾 YAML 代码块截断"),
            }
        )

    if go_blocks:
        gofmt_bin = shutil.which("gofmt")
        ok_count = 0
        err_msg = ""
        for code in go_blocks:
            src = code if re.search(r"(?m)^\s*package\s+\w+", code) else f"package main\n\n{code}\n"
            if gofmt_bin:
                with tempfile.NamedTemporaryFile("w", suffix=".go", delete=False) as tf:
                    tf.write(src)
                    path = tf.name
                try:
                    proc = subprocess.run(
                        [gofmt_bin, "-e", path], capture_output=True, text=True, timeout=5
                    )
                    if proc.returncode == 0:
                        ok_count += 1
                    elif not err_msg:
                        err_msg = (proc.stderr or "gofmt error").strip().splitlines()[0][:100]
                finally:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
            else:
                if code.count("{") == code.count("}") and code.count("(") == code.count(")") and "func " in code:
                    ok_count += 1
                else:
                    err_msg = err_msg or "unbalanced braces or missing func"
        go_truncated = (not fences_closed) and (unclosed_lang in ("go", "golang"))
        passed = ok_count == len(go_blocks) and not go_truncated
        checks.append(
            {
                "kind": "go",
                "label": f"{'gofmt' if gofmt_bin else 'Go'} ({ok_count}/{len(go_blocks)})",
                "passed": passed,
                "detail": "语法校验通过" if passed else (err_msg or "末尾 Go 代码块截断"),
            }
        )

    if py_blocks:
        ok_count = 0
        err_msg = ""
        for code in py_blocks:
            try:
                ast.parse(code)
                ok_count += 1
            except SyntaxError as exc:
                err_msg = err_msg or f"line {exc.lineno}: {exc.msg}"
        py_truncated = (not fences_closed) and (unclosed_lang in ("python", "py"))
        passed = ok_count == len(py_blocks) and not py_truncated
        checks.append(
            {
                "kind": "python",
                "label": f"Python AST ({ok_count}/{len(py_blocks)})",
                "passed": passed,
                "detail": "AST 校验通过" if passed else (err_msg or "末尾 Python 代码块截断"),
            }
        )

    if json_blocks:
        ok_count = 0
        err_msg = ""
        for code in json_blocks:
            try:
                json.loads(code)
                ok_count += 1
            except Exception as exc:
                err_msg = err_msg or str(exc)[:100]
        json_truncated = (not fences_closed) and (unclosed_lang == "json")
        passed = ok_count == len(json_blocks) and not json_truncated
        checks.append(
            {
                "kind": "json",
                "label": f"JSON ({ok_count}/{len(json_blocks)})",
                "passed": passed,
                "detail": "JSON 校验通过" if passed else (err_msg or "末尾 JSON 代码块截断"),
            }
        )

    all_passed = all(c["passed"] for c in checks) if checks else True
    return {
        "fences_closed": fences_closed,
        "code_blocks": len(blocks),
        "all_passed": all_passed,
        "checks": checks,
    }


def _estimate_prompt_tokens(messages: list[dict[str, Any]]) -> int:
    total = 128
    for msg in messages:
        content = str(msg.get("content") or "")
        non_ascii = sum(1 for ch in content if ord(ch) > 127)
        ascii_cnt = len(content) - non_ascii
        total += int(non_ascii * 1.1 + ascii_cnt * 0.38) + 16
    return total


def _clamp_max_tokens(messages: list[dict[str, Any]], requested: int) -> int:
    est_prompt = _estimate_prompt_tokens(messages)
    headroom = max(256, MODEL_MAX_LEN - est_prompt - 128)
    return max(64, min(requested, MAX_OUTPUT_TOKENS, headroom))


@dataclass
class StreamJob:
    job_id: str
    target: str
    effective_max_tokens: int = DEFAULT_MAX_TOKENS
    effective_thinking_budget: int | None = None
    created_at: float = field(default_factory=time.time)
    started_mono: float = field(default_factory=time.monotonic)
    finished_mono: float | None = None
    ttft_ms: float | None = None
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    finish_reason: str | None = None
    rag_sources: list[dict[str, Any]] = field(default_factory=list)
    web_sources: list[dict[str, Any]] = field(default_factory=list)
    web_query: str = ""
    chunks: list[str] = field(default_factory=list)
    verify: dict[str, Any] | None = None
    error: str | None = None
    done: bool = False
    cancelled: bool = False
    cond: threading.Condition = field(default_factory=threading.Condition)
    _conn: http.client.HTTPConnection | None = None

    def elapsed_s(self) -> float:
        end = self.finished_mono if self.finished_mono is not None else time.monotonic()
        return round(max(0.0, end - self.started_mono), 2)

    def cancel(self) -> None:
        with self.cond:
            if self.done:
                return
            self.cancelled = True
            self.done = True
            self.finished_mono = time.monotonic()
            conn = self._conn
            self.cond.notify_all()
        if conn is not None:
            try:
                if getattr(conn, "sock", None) is not None:
                    try:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                conn.close()
            except Exception:
                pass


class JobStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, StreamJob] = {}

    def _prune_locked(self) -> None:
        now = time.time()
        expired = [
            jid for jid, j in self._jobs.items() if j.done and (now - j.created_at) > JOB_TTL_SECONDS
        ]
        for jid in expired:
            self._jobs.pop(jid, None)
        while len(self._jobs) >= MAX_JOBS:
            oldest = min(self._jobs.values(), key=lambda j: j.created_at)
            self._jobs.pop(oldest.job_id, None)

    def create(
        self,
        target: str,
        messages: list[dict[str, Any]],
        enable_thinking: bool,
        max_tokens: int,
        temperature: float,
        thinking_budget: int | None = None,
        use_rag: bool = False,
        use_web: bool = False,
    ) -> StreamJob:
        job_id = uuid.uuid4().hex[:16]
        rag_sources: list[dict[str, Any]] = []
        web_sources: list[dict[str, Any]] = []
        web_query = ""
        aug_messages = [dict(m) for m in messages]
        last_user = ""
        for m in reversed(aug_messages):
            if m.get("role") == "user":
                last_user = str(m.get("content") or "")
                break

        context_blocks: list[str] = []
        if use_rag and RAG_INDEX is not None and RAG_INDEX.loaded and last_user:
            hits = RAG_INDEX.search(last_user, top_k=4, max_chars_total=4800)
            if hits:
                rag_sources = [
                    {
                        "source": h["source"],
                        "path": h["path"],
                        "domain": h["domain"],
                        "title": h["title"],
                        "score": h["score"],
                    }
                    for h in hits
                ]
                context_blocks.append(RAG_INDEX.format_context(hits))

        if use_web and WEB_SEARCHER is not None and WEB_SEARCHER.enabled and last_user:
            sres = WEB_SEARCHER.search(last_user, max_results=6)
            web_query = str(sres.get("query") or "")
            whits = sres.get("results") or []
            if whits:
                web_sources = [
                    {
                        "provider": h.get("provider", "web"),
                        "host": h.get("host", ""),
                        "title": h.get("title", ""),
                        "url": h.get("url", ""),
                        "published": h.get("published", ""),
                    }
                    for h in whits
                ]
                wctx = WEB_SEARCHER.format_context(sres, max_chars_total=4200)
                if wctx:
                    context_blocks.append(wctx)

        if context_blocks:
            joined_ctx = "\n\n".join(context_blocks)
            if aug_messages and aug_messages[0].get("role") == "system":
                aug_messages[0] = {
                    "role": "system",
                    "content": str(aug_messages[0].get("content", "")) + "\n\n" + joined_ctx,
                }
            else:
                aug_messages.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT + "\n\n" + joined_ctx})

        eff_max = _clamp_max_tokens(aug_messages, max_tokens)
        eff_budget: int | None = None
        if enable_thinking and thinking_budget and thinking_budget > 0:
            # Strictly reserve at least 50% of effective_max_tokens for the final answer
            eff_budget = min(thinking_budget, max(512, int(eff_max * 0.5)))
        job = StreamJob(
            job_id=job_id,
            target=target,
            effective_max_tokens=eff_max,
            effective_thinking_budget=eff_budget,
            rag_sources=rag_sources,
            web_sources=web_sources,
            web_query=web_query,
        )
        with self._lock:
            self._prune_locked()
            self._jobs[job_id] = job
        thread = threading.Thread(
            target=self._run_job,
            args=(job, aug_messages, enable_thinking, eff_max, temperature, eff_budget),
            daemon=True,
        )
        thread.start()
        return job

    def get(self, job_id: str) -> StreamJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def _run_job(
        self,
        job: StreamJob,
        messages: list[dict[str, Any]],
        enable_thinking: bool,
        max_tokens: int,
        temperature: float,
        thinking_budget: int | None = None,
    ) -> None:
        cfg = TARGETS[job.target]
        upstream_payload: dict[str, Any] = {
            "model": cfg["model"],
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if cfg.get("engine") == "vllm":
            upstream_payload["stream_options"] = {"include_usage": True}
            if enable_thinking:
                # Reasoning sampling parameters prevent circular self-doubt loops
                upstream_payload["top_p"] = 0.95
                upstream_payload["top_k"] = 20
                upstream_payload["presence_penalty"] = 0.6
                if thinking_budget and thinking_budget > 0:
                    upstream_payload["thinking_token_budget"] = thinking_budget
            else:
                # Official Qwen3.5 GatedDeltaNet non-thinking loop guard
                upstream_payload["presence_penalty"] = 0.8

        conn = None
        in_reasoning_field = False
        try:
            conn, prefix = _make_connection(cfg["api_url"], timeout=UPSTREAM_TIMEOUT)
            with job.cond:
                if job.cancelled:
                    return
                job._conn = conn

            headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            }
            if cfg.get("api_key"):
                headers["Authorization"] = f"Bearer {cfg['api_key']}"
            if cfg.get("extra_header") and ":" in cfg["extra_header"]:
                k, v = cfg["extra_header"].split(":", 1)
                headers[k.strip()] = v.strip()

            resp = None
            for attempt in range(2):
                conn.request(
                    "POST",
                    f"{prefix}/v1/chat/completions",
                    body=json.dumps(upstream_payload, ensure_ascii=False).encode("utf-8"),
                    headers=headers,
                )
                resp = conn.getresponse()
                if resp.status == 200:
                    break
                err_body = resp.read().decode("utf-8", errors="replace")[:500]
                # Auto-fit max_tokens if prompt was longer than estimated
                m_ctx = re.search(
                    r"maximum context length is (\d+).*?(?:requested|have) (\d+) input tokens",
                    err_body,
                    flags=re.IGNORECASE | re.DOTALL,
                )
                if attempt == 0 and resp.status == 400 and m_ctx:
                    ctx_max = int(m_ctx.group(1))
                    in_toks = int(m_ctx.group(2))
                    safe_max = max(256, ctx_max - in_toks - 32)
                    if safe_max < int(upstream_payload["max_tokens"]):
                        upstream_payload["max_tokens"] = safe_max
                        job.effective_max_tokens = safe_max
                        if "thinking_token_budget" in upstream_payload:
                            clamped_tb = min(
                                int(upstream_payload["thinking_token_budget"]),
                                max(512, int(safe_max * 0.5)),
                            )
                            upstream_payload["thinking_token_budget"] = clamped_tb
                            job.effective_thinking_budget = clamped_tb
                        conn.close()
                        conn, prefix = _make_connection(cfg["api_url"], timeout=UPSTREAM_TIMEOUT)
                        with job.cond:
                            if job.cancelled:
                                return
                            job._conn = conn
                        continue
                with job.cond:
                    job.error = f"Upstream HTTP {resp.status}: {err_body[:400]}"
                    job.done = True
                    job.finished_mono = time.monotonic()
                    job.cond.notify_all()
                return
            assert resp is not None

            while True:
                if job.cancelled:
                    break
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    break
                try:
                    evt = json.loads(payload_str)
                except Exception:
                    continue

                choices = evt.get("choices") or []
                delta = (choices[0].get("delta") or {}) if choices else {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                content = delta.get("content")
                finish_reason = choices[0].get("finish_reason") if choices else None
                usage = evt.get("usage") or {}
                comp_tok = usage.get("completion_tokens")
                comp_details = usage.get("completion_tokens_details") or {}
                reas_tok = comp_details.get("reasoning_tokens")

                emit_text = ""
                if isinstance(reasoning, str) and reasoning:
                    if not in_reasoning_field:
                        emit_text += "<think>"
                        in_reasoning_field = True
                    emit_text += reasoning
                if isinstance(content, str) and content:
                    if in_reasoning_field:
                        emit_text += "</think>\n"
                        in_reasoning_field = False
                    emit_text += content

                with job.cond:
                    if isinstance(comp_tok, int):
                        job.completion_tokens = comp_tok
                    if isinstance(reas_tok, int):
                        job.reasoning_tokens = reas_tok
                    if finish_reason:
                        job.finish_reason = str(finish_reason)
                    if emit_text:
                        if job.ttft_ms is None:
                            job.ttft_ms = round((time.monotonic() - job.started_mono) * 1000, 1)
                        job.chunks.append(emit_text)
                        job.cond.notify_all()

            if in_reasoning_field and job.finish_reason != "length":
                with job.cond:
                    job.chunks.append("</think>\n")
                    job.cond.notify_all()

            with job.cond:
                full_text = "".join(job.chunks)
            verify = verify_response(full_text) if full_text else None
            with job.cond:
                job.verify = verify
                job.done = True
                job.finished_mono = time.monotonic()
                job.cond.notify_all()
        except Exception as exc:
            with job.cond:
                if not job.cancelled:
                    job.error = str(exc)
                job.done = True
                job.finished_mono = time.monotonic()
                job.cond.notify_all()
        finally:
            with job.cond:
                job._conn = None
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass


JOBS = JobStore()
RAG_INDEX = InfraBM25Index(RAG_CHUNKS_PATH) if (InfraBM25Index is not None and Path(RAG_CHUNKS_PATH).is_file()) else None
WEB_SEARCHER = InfraWebSearcher() if InfraWebSearcher is not None else None


class ArenaHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        if args and isinstance(args[0], str) and ("/healthz" in args[0] or "/favicon.ico" in args[0]):
            return
        super().log_message(fmt, *args)

    def _safe_write(self, data: bytes) -> bool:
        try:
            self.wfile.write(data)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True
            return False

    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 4 * 1024 * 1024:
            return {}
        data = self.rfile.read(length)
        return json.loads(data.decode("utf-8"))

    def _start_chunked_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store, no-cache, no-transform")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

    def _write_chunk(self, payload: bytes) -> bool:
        if not payload:
            return True
        header = f"{len(payload):x}\r\n".encode("ascii")
        return self._safe_write(header + payload + b"\r\n")

    def _end_chunked(self) -> None:
        self._safe_write(b"0\r\n\r\n")

    def _write_sse_data(self, obj_or_str: Any) -> bool:
        data_str = obj_or_str if isinstance(obj_or_str, str) else json.dumps(obj_or_str, ensure_ascii=False)
        return self._write_chunk(f"data: {data_str}\n\n".encode("utf-8"))

    def _write_sse_ping(self) -> bool:
        return self._write_chunk(b": ping\n\n")

    def do_HEAD(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            index_file = STATIC_DIR / "index.html"
            if not index_file.is_file():
                self.send_error(404, "index.html not found")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(index_file.stat().st_size))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()
            return
        if parsed.path == "/healthz":
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            return
        if parsed.path == "/favicon.ico":
            self.send_response(200)
            self.send_header("Content-Type", "image/svg+xml")
            self.send_header("Content-Length", str(len(FAVICON_SVG)))
            self.end_headers()
            return
        self.send_error(404, "Not Found")

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/healthz":
            self._send_json({"status": "ok", "ts": int(time.time())})
            return

        if path.startswith("/apple-touch-icon"):
            try:
                self.send_response(204)
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.close_connection = True
            return

        if path == "/favicon.ico":
            try:
                self.send_response(200)
                self.send_header("Content-Type", "image/svg+xml")
                self.send_header("Content-Length", str(len(FAVICON_SVG)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(FAVICON_SVG)
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.close_connection = True
            return

        if path == "/api/status":
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fut_base = pool.submit(_probe_target, "base")
                fut_final = pool.submit(_probe_target, "final")
                models = {"base": fut_base.result(), "final": fut_final.result()}
            self._send_json(
                {
                    "models": models,
                    "presets": PRESETS,
                    "default_system_prompt": DEFAULT_SYSTEM_PROMPT,
                    "rag": {
                        "enabled": bool(RAG_INDEX is not None and RAG_INDEX.loaded),
                        "chunks": len(RAG_INDEX.docs) if (RAG_INDEX is not None and RAG_INDEX.loaded) else 0,
                    },
                    "web_search": {
                        "enabled": bool(WEB_SEARCHER is not None and WEB_SEARCHER.enabled),
                        "providers": WEB_SEARCHER.active_providers() if WEB_SEARCHER is not None else [],
                    },
                    "benchmark": {
                        "name": "InfraBench v1",
                        "tasks": 40,
                        "executable_tasks": 32,
                        "carbon_ceiling": {
                            "overall": 97.2,
                            "checklist": 96.0,
                            "exec_pass": "32/32 (100.0%)",
                        },
                    },
                }
            )
            return

        # GET /api/jobs/<id>/stream?after=<seq>
        m_stream = re.fullmatch(r"/api/jobs/([a-f0-9]+)/stream", path)
        if m_stream:
            job_id = m_stream.group(1)
            after = max(0, int((qs.get("after") or ["0"])[0]))
            self._handle_job_stream(job_id, after)
            return

        # GET /api/jobs/<id>?after=<seq> (incremental JSON poll fallback)
        m_poll = re.fullmatch(r"/api/jobs/([a-f0-9]+)", path)
        if m_poll:
            job_id = m_poll.group(1)
            after = max(0, int((qs.get("after") or ["0"])[0]))
            job = JOBS.get(job_id)
            if job is None:
                self._send_json({"error": "Job not found"}, status=404)
                return
            with job.cond:
                from_seq = min(after, len(job.chunks))
                delta_chunks = job.chunks[from_seq:]
                next_seq = len(job.chunks)
                payload = {
                    "job_id": job.job_id,
                    "target": job.target,
                    "from_seq": from_seq,
                    "delta": "".join(delta_chunks),
                    "next_seq": next_seq,
                    "ttft_ms": job.ttft_ms,
                    "elapsed_s": job.elapsed_s(),
                    "completion_tokens": job.completion_tokens,
                    "reasoning_tokens": job.reasoning_tokens,
                    "effective_max_tokens": job.effective_max_tokens,
                    "effective_thinking_budget": job.effective_thinking_budget,
                    "rag_sources": job.rag_sources,
                    "web_sources": job.web_sources,
                    "web_query": job.web_query,
                    "finish_reason": job.finish_reason,
                    "verify": job.verify,
                    "error": job.error,
                    "done": job.done,
                    "cancelled": job.cancelled,
                }
            self._send_json(payload)
            return

        if path in ("/", "/index.html"):
            index_file = STATIC_DIR / "index.html"
            if not index_file.is_file():
                self.send_error(404, "index.html not found")
                return
            content = index_file.read_bytes()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.end_headers()
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.close_connection = True
            return

        self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/verify":
            try:
                body = self._read_json_body()
                result = verify_response(str(body.get("text", "")))
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if path == "/api/search":
            try:
                body = self._read_json_body()
                q = str(body.get("query", "")).strip()
                max_results = max(1, min(int(body.get("max_results", 6)), 10))
                if WEB_SEARCHER is None or not WEB_SEARCHER.enabled:
                    self._send_json({"error": "Web search disabled"}, status=503)
                    return
                self._send_json(WEB_SEARCHER.search(q, max_results=max_results))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if path == "/api/jobs":
            self._handle_create_job()
            return

        m_cancel = re.fullmatch(r"/api/jobs/([a-f0-9]+)/cancel", path)
        if m_cancel:
            # Drain any small request body cleanly for HTTP/1.1 keep-alive safety
            _ = self._read_json_body()
            job = JOBS.get(m_cancel.group(1))
            if job is None:
                self._send_json({"error": "Job not found"}, status=404)
                return
            job.cancel()
            self._send_json({"status": "cancelled", "job_id": job.job_id})
            return

        if path == "/api/chat/stream":
            self._handle_direct_chat_stream()
            return

        self.send_error(404, "Not Found")

    def _parse_chat_request(
        self,
    ) -> tuple[str, list[dict[str, Any]], bool, int, float, int | None, bool, bool] | None:
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON: {exc}"}, status=400)
            return None
        target = str(body.get("target", ""))
        if target not in TARGETS:
            self._send_json({"error": f"Unknown target: {target}"}, status=400)
            return None
        messages = body.get("messages") or []
        if not isinstance(messages, list) or not messages:
            self._send_json({"error": "messages must be a non-empty list"}, status=400)
            return None
        enable_thinking = bool(body.get("enable_thinking", False))
        max_tokens = max(64, min(int(body.get("max_tokens", DEFAULT_MAX_TOKENS)), MAX_OUTPUT_TOKENS))
        temperature = max(0.0, min(float(body.get("temperature", 0.2)), 1.5))
        thinking_budget: int | None = None
        if enable_thinking:
            raw_tb = body.get("thinking_budget", DEFAULT_THINKING_BUDGET)
            if raw_tb is not None:
                tb_val = int(raw_tb)
                if tb_val > 0:
                    thinking_budget = max(512, min(tb_val, 16384))
        use_rag = bool(body.get("use_rag", False))
        use_web = bool(body.get("use_web", False))
        return target, messages, enable_thinking, max_tokens, temperature, thinking_budget, use_rag, use_web

    def _handle_create_job(self) -> None:
        parsed = self._parse_chat_request()
        if parsed is None:
            return
        job = JOBS.create(*parsed)
        self._send_json(
            {
                "job_id": job.job_id,
                "target": job.target,
                "effective_max_tokens": job.effective_max_tokens,
                "effective_thinking_budget": job.effective_thinking_budget,
                "rag_sources": job.rag_sources,
                "web_sources": job.web_sources,
                "web_query": job.web_query,
            },
            status=201,
        )

    def _stream_job_over_sse(self, job: StreamJob, start_seq: int) -> None:
        self._start_chunked_sse()
        seq = start_seq
        # Flush an initial ping immediately so proxies/browsers commit headers right away
        if not self._write_sse_ping():
            return
        while True:
            with job.cond:
                if seq >= len(job.chunks) and not job.done:
                    job.cond.wait(timeout=10.0)
                from_seq = min(seq, len(job.chunks))
                new_chunks = job.chunks[from_seq:]
                seq = len(job.chunks)
                done = job.done
                ttft_ms = job.ttft_ms
                elapsed_s = job.elapsed_s()
                comp_tok = job.completion_tokens
                reas_tok = job.reasoning_tokens
                verify = job.verify
                err = job.error
                cancelled = job.cancelled
                finish_reason = job.finish_reason

            if new_chunks:
                ok = self._write_sse_data(
                    {
                        "from_seq": from_seq,
                        "seq": seq,
                        "delta": "".join(new_chunks),
                        "ttft_ms": ttft_ms,
                        "elapsed_s": elapsed_s,
                        "completion_tokens": comp_tok,
                        "reasoning_tokens": reas_tok,
                    }
                )
                if not ok:
                    return
            elif not done:
                if not self._write_sse_ping():
                    return

            if done:
                if self._write_sse_data(
                    {
                        "done": True,
                        "from_seq": seq,
                        "seq": seq,
                        "ttft_ms": ttft_ms,
                        "elapsed_s": elapsed_s,
                        "completion_tokens": comp_tok,
                        "reasoning_tokens": reas_tok,
                        "effective_max_tokens": job.effective_max_tokens,
                        "effective_thinking_budget": job.effective_thinking_budget,
                        "finish_reason": finish_reason,
                        "cancelled": cancelled,
                        "verify": verify,
                        "error": err,
                    }
                ):
                    self._write_sse_data("[DONE]")
                    self._end_chunked()
                return

    def _handle_job_stream(self, job_id: str, after: int) -> None:
        job = JOBS.get(job_id)
        if job is None:
            self._send_json({"error": "Job not found"}, status=404)
            return
        self._stream_job_over_sse(job, after)

    def _handle_direct_chat_stream(self) -> None:
        parsed = self._parse_chat_request()
        if parsed is None:
            return
        job = JOBS.create(*parsed)
        self._start_chunked_sse()
        seq = 0
        while True:
            with job.cond:
                if seq >= len(job.chunks) and not job.done:
                    job.cond.wait(timeout=10.0)
                new_chunks = job.chunks[seq:]
                seq = len(job.chunks)
                done = job.done
                comp_tok = job.completion_tokens
                verify = job.verify
                err = job.error

            if new_chunks:
                if not self._write_sse_data(
                    {
                        "choices": [{"index": 0, "delta": {"content": "".join(new_chunks)}}],
                        "usage": {"completion_tokens": comp_tok},
                    }
                ):
                    job.cancel()
                    return
            elif not done:
                if not self._write_sse_ping():
                    job.cancel()
                    return

            if done:
                if err:
                    self._write_sse_data({"error": err})
                if verify:
                    self._write_sse_data({"arena_verify": verify})
                self._write_sse_data("[DONE]")
                self._end_chunked()
                return


def main() -> None:
    server = ThreadingHTTPServer(("0.0.0.0", PORT), ArenaHandler)
    print(
        f"[infra-llm-arena] listening on 0.0.0.0:{PORT} "
        f"(base={TARGETS['base']['api_url']}, final={TARGETS['final']['api_url']})",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
