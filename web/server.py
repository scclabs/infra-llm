#!/usr/bin/env python3
"""Infra-LLM Side-by-Side Comparison Arena Server.

Pure Python 3.12 standard-library server that proxies real-time SSE streaming
chat completions to both the Base Qwen/Qwen4-35B-A3B InferenceService and the
Final Infra-LLM v2 InferenceService, plus deterministic code verification
(code-fence integrity, bash -n, YAML, JSON, Python AST, Go structural checks).
"""

from __future__ import annotations

import ast
import concurrent.futures
import http.client
import json
import os
import re
import shutil
import ssl
import subprocess
import tempfile
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None

PORT = int(os.environ.get("PORT", "8080"))
STATIC_DIR = Path(os.environ.get("STATIC_DIR", str(Path(__file__).resolve().parent / "static")))
UPSTREAM_TIMEOUT = int(os.environ.get("UPSTREAM_TIMEOUT", "600"))

TARGETS: dict[str, dict[str, Any]] = {
    "base": {
        "id": "base",
        "name": "Base Qwen/Qwen4-35B-A3B",
        "short_name": "Base Qwen4-35B-A3B",
        "badge": "Zero-shot · ModelHub v1",
        "api_url": os.environ.get(
            "BASE_API_URL", "http://qwen4-35b-a3b-base.infra-llm.svc.cluster.local:8000"
        ).rstrip("/"),
        "model": os.environ.get("BASE_MODEL_ID", "qwen4-35b-a3b-base"),
        "api_key": os.environ.get("BASE_API_KEY", "local-arena"),
        "extra_header": os.environ.get("BASE_EXTRA_HEADER", ""),
        "metrics": {
            "overall": 67.3,
            "checklist": 82.5,
            "exec_pass": "12/32 (37.5%)",
            "avg_chars": 9803,
            "domains": {
                "ai_infra": 58.0,
                "linux_ebpf": 63.6,
                "k8s_ops": 74.8,
                "infra_dev": 72.8,
            },
        },
    },
    "final": {
        "id": "final",
        "name": "Infra-LLM v2 (Final)",
        "short_name": "Infra-LLM v2",
        "badge": "Dual-Mode RFT + RLVR-DPO",
        "api_url": os.environ.get(
            "FINAL_API_URL", "http://qwen4-35b-a3b-eval.infra-llm.svc.cluster.local:8000"
        ).rstrip("/"),
        "model": os.environ.get("FINAL_MODEL_ID", "infra-llm-qwen4-35b-a3b"),
        "api_key": os.environ.get("FINAL_API_KEY", "local-arena"),
        "extra_header": os.environ.get("FINAL_EXTRA_HEADER", ""),
        "metrics": {
            "overall": 88.6,
            "checklist": 91.0,
            "exec_pass": "27/32 (84.4%)",
            "avg_chars": 6016,
            "domains": {
                "ai_infra": 82.0,
                "linux_ebpf": 88.4,
                "k8s_ops": 91.2,
                "infra_dev": 92.8,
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
        "title": "RoCEv2 DCQCN 失效与 PFC 死锁",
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
        "title": "GPU Xid 63/64/79 掉卡自动隔离",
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
        "title": "THP Order-9 内存碎片与 Soft Lockup",
        "prompt": (
            "一台 512 GiB 内存的数据库宿主机仍有 95 GiB 可用内存，但高峰期频繁触发 `watchdog: BUG: soft lockup` 且 `compact_stall` 飙升，`/sys/kernel/mm/transparent_hugepage/defrag` 当前为 `always`。"
            "请解释外部内存碎片导致 Order-9 (2MiB) 分配阻塞的内核机制，并给出一个可通过 `bash -n` 校验的 ` ```bash ` 诊断与在线安全调优脚本（采集 `/proc/buddyinfo`、`/proc/vmstat`，调整 THP defrag 与 `vm.min_free_kbytes`/`vm.compaction_proactiveness`）。"
        ),
    },
    {
        "id": "k8s-multiattach",
        "domain": "K8s Ops",
        "tag": "k8s",
        "title": "Pod Terminating 卡死 + PVC Multi-Attach",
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
        "title": "Go 高并发 HTTP 探测器竞态与泄漏重构",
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
            status["ready"] = True
            status["served_models"] = [m.get("id", "") for m in data.get("data", [])]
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
    """Lightweight structural YAML validator when PyYAML is unavailable."""
    lines = code.splitlines()
    non_empty = [ln for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    if not non_empty:
        return False, "empty YAML"
    for i, ln in enumerate(lines, 1):
        if "\t" in ln.split("#", 1)[0]:
            return False, f"tab indent on line {i}"
    # Verify basic key: value or list structure exists
    has_mapping = any(
        ":" in ln.split("#", 1)[0] or ln.lstrip().startswith("- ") for ln in non_empty
    )
    if not has_mapping:
        return False, "no YAML mappings"
    # Check quote balance per non-comment line (excluding block scalars)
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
        # Strip inline comment outside quotes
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
    """Run deterministic checks on code blocks in the assistant response."""
    content = _strip_think(raw_text)
    fence_lines = re.findall(r"(?m)^[ \t]*```", content)
    fence_count = len(fence_lines)
    fences_closed = (fence_count % 2 == 0)

    checks: list[dict[str, Any]] = []
    if fence_count > 0:
        checks.append(
            {
                "kind": "fences",
                "label": "代码块完整" if fences_closed else "代码块截断",
                "passed": fences_closed,
                "detail": f"{fence_count // 2} 个代码块" if fences_closed else f"未闭合 ({fence_count} 个围栏)",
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
        passed = ok_count == len(bash_blocks) and fences_closed
        checks.append(
            {
                "kind": "bash",
                "label": f"bash -n ({ok_count}/{len(bash_blocks)})",
                "passed": passed,
                "detail": "语法校验通过" if passed else (err_msg or "存在截断或语法错误"),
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
        passed = ok_count == len(yaml_blocks) and fences_closed
        checks.append(
            {
                "kind": "yaml",
                "label": f"YAML ({ok_count}/{len(yaml_blocks)})",
                "passed": passed,
                "detail": "解析校验通过" if passed else (err_msg or "YAML 语法异常"),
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
                # Structural brace & func sanity check when gofmt is absent
                if code.count("{") == code.count("}") and code.count("(") == code.count(")") and "func " in code:
                    ok_count += 1
                else:
                    err_msg = err_msg or "unbalanced braces or missing func"
        passed = ok_count == len(go_blocks) and fences_closed
        checks.append(
            {
                "kind": "go",
                "label": f"{'gofmt' if gofmt_bin else 'Go'} ({ok_count}/{len(go_blocks)})",
                "passed": passed,
                "detail": "语法校验通过" if passed else (err_msg or "Go 语法异常"),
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
        passed = ok_count == len(py_blocks) and fences_closed
        checks.append(
            {
                "kind": "python",
                "label": f"Python AST ({ok_count}/{len(py_blocks)})",
                "passed": passed,
                "detail": "AST 校验通过" if passed else (err_msg or "语法异常"),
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
        passed = ok_count == len(json_blocks) and fences_closed
        checks.append(
            {
                "kind": "json",
                "label": f"JSON ({ok_count}/{len(json_blocks)})",
                "passed": passed,
                "detail": "JSON 校验通过" if passed else (err_msg or "JSON 语法异常"),
            }
        )

    all_passed = all(c["passed"] for c in checks) if checks else True
    return {
        "fences_closed": fences_closed,
        "code_blocks": len(blocks),
        "all_passed": all_passed,
        "checks": checks,
    }


class ArenaHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        # Suppress noisy /healthz access logs
        if args and isinstance(args[0], str) and "/healthz" in args[0]:
            return
        super().log_message(fmt, *args)

    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 4 * 1024 * 1024:
            return {}
        data = self.rfile.read(length)
        return json.loads(data.decode("utf-8"))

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
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            return
        if parsed.path == "/healthz":
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            return
        self.send_error(404, "Not Found")

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/healthz":
            self._send_json({"status": "ok", "ts": int(time.time())})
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

        if path in ("/", "/index.html"):
            index_file = STATIC_DIR / "index.html"
            if not index_file.is_file():
                self.send_error(404, "index.html not found")
                return
            content = index_file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(content)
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

        if path == "/api/chat/stream":
            self._handle_chat_stream()
            return

        self.send_error(404, "Not Found")

    def _write_sse(self, data_str: str) -> None:
        chunk = f"data: {data_str}\n\n".encode("utf-8")
        self.wfile.write(chunk)
        self.wfile.flush()

    def _handle_chat_stream(self) -> None:
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON: {exc}"}, status=400)
            return

        target = str(body.get("target", ""))
        if target not in TARGETS:
            self._send_json({"error": f"Unknown target: {target}"}, status=400)
            return

        cfg = TARGETS[target]
        messages = body.get("messages") or []
        if not isinstance(messages, list) or not messages:
            self._send_json({"error": "messages must be a non-empty list"}, status=400)
            return

        enable_thinking = bool(body.get("enable_thinking", False))
        max_tokens = max(64, min(int(body.get("max_tokens", 2048)), 4096))
        temperature = max(0.0, min(float(body.get("temperature", 0.2)), 1.5))

        upstream_payload = {
            "model": cfg["model"],
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        conn = None
        collected_parts: list[str] = []
        try:
            conn, prefix = _make_connection(cfg["api_url"], timeout=UPSTREAM_TIMEOUT)
            headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            }
            if cfg.get("api_key"):
                headers["Authorization"] = f"Bearer {cfg['api_key']}"
            if cfg.get("extra_header") and ":" in cfg["extra_header"]:
                k, v = cfg["extra_header"].split(":", 1)
                headers[k.strip()] = v.strip()

            conn.request(
                "POST",
                f"{prefix}/v1/chat/completions",
                body=json.dumps(upstream_payload, ensure_ascii=False).encode("utf-8"),
                headers=headers,
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")[:500]
                self._write_sse(
                    json.dumps(
                        {"error": f"Upstream HTTP {resp.status}: {err_body}"},
                        ensure_ascii=False,
                    )
                )
                self._write_sse("[DONE]")
                return

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    break
                # Accumulate streamed content for automated post-stream verification
                try:
                    evt = json.loads(payload_str)
                    choices = evt.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        if delta.get("content"):
                            collected_parts.append(delta["content"])
                except Exception:
                    pass
                self._write_sse(payload_str)

            # Emit automated deterministic verification right before [DONE]
            full_text = "".join(collected_parts)
            verify = verify_response(full_text)
            self._write_sse(json.dumps({"arena_verify": verify}, ensure_ascii=False))
            self._write_sse("[DONE]")

        except (BrokenPipeError, ConnectionResetError):
            # Browser cancelled the stream via AbortController
            return
        except Exception as exc:
            try:
                self._write_sse(json.dumps({"error": str(exc)}, ensure_ascii=False))
                self._write_sse("[DONE]")
            except Exception:
                pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass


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
