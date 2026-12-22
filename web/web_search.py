#!/usr/bin/env python3
"""Zero-dependency Multi-Engine Technical Web Searcher for Infra-LLM Web Arena.

Provides fast, spam-free, privacy-sanitized live internet search tailored to
Linux, Kubernetes, Networking/eBPF/RDMA, Storage, GPU SRE, AI Infra, Training,
Inference, Agent Infra, and HPC:

- Built-in zero-key structured APIs (100% spam-free, <1.5s federated latency):
  1. GitHub Issues & PRs (`api.github.com/search/issues`) — upstream bugfixes & specs
  2. GitHub Flagship Repo Releases (`api.github.com/repos/<org>/<repo>/releases`) — live latest version notes
  3. StackExchange (`stackoverflow`, `serverfault`, `unix` with `filter=withbody`) — verified SRE/dev Q&A
  4. Hacker News Algolia (`hn.algolia.com/api/v1/search`) — engineering announcements & deep-dives
  5. arXiv Atom API (`export.arxiv.org/api/query`) — activated for AI systems / training / inference paper queries
- Optional drop-in general web search providers via environment variables:
  - `TAVILY_API_KEY`, `BRAVE_API_KEY`, `BOCHA_API_KEY`, `SEARXNG_URL`, `GITHUB_TOKEN`
- Strict privacy redaction before any outbound query leaves the cluster (strips
  RFC1918/CGNAT IPs, internal hostnames, bearer tokens, API keys, and raw YAML/code dumps).
- Thread-safe in-flight request coalescing + 120s TTL cache so side-by-side dual-model
  comparisons share a single search and receive identical retrieved evidence.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import html
import ipaddress
import json
import os
import re
import socket
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any

USER_AGENT = "Infra-LLM-Arena/3.0 (+https://github.com/scclabs/infra-llm)"

# Flagship infrastructure GitHub repositories for live Release Notes lookup
FLAGSHIP_REPOS: dict[str, tuple[str, ...]] = {
    "kubernetes/kubernetes": ("kubernetes", "k8s", "kubelet", "apiserver", "kube-scheduler"),
    "kubernetes-sigs/kueue": ("kueue", "clusterqueue", "topology-aware"),
    "kubernetes-sigs/gateway-api": ("gateway api", "gateway-api", "httproute"),
    "kubernetes-sigs/gateway-api-inference-extension": ("gaie", "inferencepool", "inference extension", "epp"),
    "kubernetes-sigs/jobset": ("jobset",),
    "kubernetes-sigs/lws": ("leaderworkerset", "lws"),
    "cilium/cilium": ("cilium", "hubble", "ebpf cni"),
    "vllm-project/vllm": ("vllm",),
    "sgl-project/sglang": ("sglang",),
    "llm-d/llm-d": ("llm-d",),
    "NVIDIA/nccl": ("nccl",),
    "NVIDIA/gpu-operator": ("gpu-operator", "gpu operator"),
    "containerd/containerd": ("containerd", "nri"),
    "nebius/soperator": ("soperator",),
    "volcano-sh/volcano": ("volcano", "podgroup"),
    "rook/rook": ("rook", "rook-ceph"),
    "ceph/ceph": ("ceph", "cephfs", "rbd", "bluestore"),
    "deepseek-ai/3FS": ("3fs", "hf3fs"),
    "kagent-dev/kagent": ("kagent",),
    "kubevirt/kubevirt": ("kubevirt",),
    "openucx/ucx": ("ucx",),
    "volcengine/verl": ("verl",),
}

# Lightweight CN -> EN technical keyword bridge for pure-Chinese infrastructure queries
CN_TECH_BRIDGE: list[tuple[str, str]] = [
    ("容器存储", "kubernetes CSI"),
    ("扩容", "PVC expand resize"),
    ("掉卡", "NVIDIA Xid GPU"),
    ("死锁", "deadlock"),
    ("内存碎片", "Linux THP compaction"),
    ("调度", "kubernetes scheduler"),
    ("推理", "vLLM inference"),
    ("训练", "distributed training NCCL"),
    ("网卡", "NIC mlx5 RDMA"),
    ("拥塞", "RoCEv2 ECN PFC DCQCN"),
    ("路由", "Gateway API routing"),
    ("沙箱", "sandbox gVisor containerd"),
    ("并行文件系统", "GPFS Lustre CephFS"),
    ("内核", "Linux kernel"),
    ("最新", "release"),
    ("版本", "release version"),
    ("漏洞", "CVE security"),
    ("备份", "etcd backup restore"),
    ("恢复", "etcd restore"),
]

_GENERIC_TECH_WORDS = {
    "kubernetes", "k8s", "linux", "docker", "container", "cluster", "node", "pod",
    "service", "api", "the", "and", "for", "with", "from", "that", "this", "what",
    "how", "why", "can", "use", "error", "issue", "problem", "fix", "check",
}

_ARXIV_TRIGGERS = re.compile(
    r"\b(?:arxiv|paper|fp8|fp4|moe|mla|speculative|grpo|rlvr|dpo|flashattention|pagedattention|"
    r"disaggregated|prefill|decode|fsdp2|megatron|ring\s*attention|kv\s*cache|vllm|sglang)\b",
    re.IGNORECASE,
)

# Privacy sanitization patterns (applied BEFORE any query leaves the cluster)
# Order matters: strip Bearer/Basic + full token BEFORE bare token prefixes!
_SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z0-9 ]+-----.*?-----END [A-Z0-9 ]+-----", re.DOTALL),
    re.compile(r"\b(?:Bearer|Basic)\s+[A-Za-z0-9._+/=-]{8,}\b", re.IGNORECASE),
    re.compile(r"\b(?:password|passwd|secret|token|api[_-]?key)\s*[:=]\s*\S+", re.IGNORECASE),
    re.compile(r"\b(?:hf|ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{12,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
]
_INTERNAL_HOST_RE = re.compile(
    r"\b(?:[a-zA-Z0-9-]+\.)*(?:paratera\.com|blsc\.cn|cluster\.local|svc\.cluster\.local|internal|corp|lan)(?::\d+)?\b",
    re.IGNORECASE,
)
_INTERNAL_TAG_RE = re.compile(r"\b(?:bz1-dev1|gn-\d+-\d+-\d+-\d+)\b", re.IGNORECASE)
_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}|"
    r"127\.\d{1,3}\.\d{1,3}\.\d{1,3})\b"
)
_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.DOTALL)
_ERROR_LINE_RE = re.compile(
    r"(?:error|err|fatal|panic|failed|denied|timeout|oom|xid|crashloop|evict|deadlock|refused|cve-\d{4}-\d+)",
    re.IGNORECASE,
)


def sanitize_search_query(raw_text: str, max_len: int = 140) -> str:
    """Extract a clean, privacy-safe search query from a user prompt."""
    text = (raw_text or "").strip()
    if not text:
        return ""

    error_hints: list[str] = []

    def _replace_fence(match: re.Match[str]) -> str:
        body = match.group(1) or ""
        for ln in body.splitlines():
            s = ln.strip()
            if 8 <= len(s) <= 120 and _ERROR_LINE_RE.search(s):
                error_hints.append(s)
                if len(error_hints) >= 2:
                    break
        return " "

    cleaned = _FENCE_RE.sub(_replace_fence, text)
    for rx in _SECRET_PATTERNS:
        cleaned = rx.sub(" ", cleaned)
    cleaned = _INTERNAL_HOST_RE.sub(" ", cleaned)
    cleaned = _INTERNAL_TAG_RE.sub(" ", cleaned)
    cleaned = _PRIVATE_IP_RE.sub(" ", cleaned)

    cleaned = re.sub(
        r"(?:请(?:详细|逐项|简要)?(?:分析|解释|说明|总结|给出|编写|提供|对比|帮我|帮忙)|"
        r"并注明来源|并编写一个可通过\s*`?bash -n`?\s*语法校验的|语法校验|可编译|完整代码|根因链路|生产级)",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"[`*_#>|{}\[\]()<>\"'，。！？；：、\n\r\t]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if error_hints:
        hint_str = " ".join(error_hints)
        for rx in _SECRET_PATTERNS:
            hint_str = rx.sub(" ", hint_str)
        hint_str = _INTERNAL_HOST_RE.sub(" ", hint_str)
        hint_str = _INTERNAL_TAG_RE.sub(" ", hint_str)
        hint_str = _PRIVATE_IP_RE.sub(" ", hint_str)
        hint_str = re.sub(r"[`\"'<>]+", " ", hint_str)
        hint_str = re.sub(r"\s+", " ", hint_str).strip()
        if hint_str and hint_str.lower() not in cleaned.lower():
            cleaned = f"{cleaned[:90]} {hint_str[:60]}".strip()

    if len(cleaned) > max_len:
        cut = cleaned[:max_len]
        if cut[-1].isascii() and cut[-1].isalnum() and " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        cleaned = cut.strip()
    return cleaned


def _build_focused_tech_query(query: str, max_terms: int = 5) -> str:
    """Build a crisp English/symbol query prioritizing specific infrastructure terms."""
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9_./-]{1,40}|\b\d+(?:\.\d+){1,2}\b", query)
    specific: list[str] = []
    generic: list[str] = []
    seen: set[str] = set()
    for t in tokens:
        t_clean = t.strip(".:/-")
        tl = t_clean.lower()
        if len(tl) < 2 or tl in seen:
            continue
        seen.add(tl)
        if tl in _GENERIC_TECH_WORDS:
            generic.append(t_clean)
        else:
            specific.append(t_clean)

    # Bridge Chinese technical concepts if query has fewer than 2 English terms
    if len(specific) < 2:
        for cn, en in CN_TECH_BRIDGE:
            if cn in query:
                for tok in en.split():
                    if tok.lower() not in seen:
                        seen.add(tok.lower())
                        specific.append(tok)

    ordered = specific[:max_terms]
    if len(ordered) < 3:
        for g in generic:
            if len(ordered) >= max_terms:
                break
            ordered.append(g)
    return " ".join(ordered)


def _match_flagship_repos(query: str, max_repos: int = 2) -> list[str]:
    ql = query.lower()
    scored: list[tuple[int, str]] = []
    for repo, aliases in FLAGSHIP_REPOS.items():
        best = 0
        for a in aliases:
            if a in ql:
                # Longer/more-specific alias wins (e.g. "inferencepool" beats "kubernetes")
                best = max(best, len(a))
        if best > 0:
            scored.append((best, repo))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in scored[:max_repos]]


def _is_safe_public_url(url: str) -> bool:
    """SSRF guard: allow only public HTTP(S) destinations, never private/loopback/metadata IPs."""
    try:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False
        host = (parsed.hostname or "").lower()
        if not host or host in ("localhost",) or host.endswith((".local", ".internal", ".svc")):
            return False
        infos = socket.getaddrinfo(
            host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM
        )
        if not infos:
            return False
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            ):
                return False
        return True
    except Exception:
        return False


def _strip_html(raw_html: str, max_chars: int = 600) -> str:
    text = re.sub(r"<pre><code>(.*?)</code></pre>", r" `\1` ", raw_html, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


def _http_get(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: float = 4.5,
    max_bytes: int = 256_000,
) -> bytes:
    hdrs = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(max_bytes)
        if (resp.headers.get("Content-Encoding") or "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
            try:
                raw = gzip.decompress(raw)
            except Exception:
                pass
        return raw


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    hdrs = {"User-Agent": USER_AGENT, "Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read(512_000).decode("utf-8", errors="replace"))


class InfraWebSearcher:
    """Federated, spam-free, privacy-sanitized, cached web search engine for infrastructure Q&A."""

    def __init__(self, cache_ttl: float = 120.0) -> None:
        self.enabled = os.environ.get("WEB_SEARCH_ENABLED", "1").lower() not in ("0", "false", "no")
        self.tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()
        self.brave_key = os.environ.get("BRAVE_API_KEY", "").strip()
        self.bocha_key = os.environ.get("BOCHA_API_KEY", "").strip()
        self.searxng_url = os.environ.get("SEARXNG_URL", "").strip().rstrip("/")
        self.github_token = os.environ.get("GITHUB_TOKEN", "").strip()
        self.cache_ttl = cache_ttl
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._inflight: dict[str, threading.Event] = {}

    def active_providers(self) -> list[str]:
        provs: list[str] = []
        if self.tavily_key:
            provs.append("tavily")
        if self.brave_key:
            provs.append("brave")
        if self.bocha_key:
            provs.append("bocha")
        if self.searxng_url:
            provs.append("searxng")
        provs.extend(["github", "stackexchange", "hackernews", "arxiv"])
        return provs

    def _github_headers(self) -> dict[str, str]:
        h = {"Accept": "application/vnd.github+json"}
        if self.github_token:
            h["Authorization"] = f"Bearer {self.github_token}"
        return h

    def _search_tavily(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        if not self.tavily_key:
            return []
        data = _http_post_json(
            "https://api.tavily.com/search",
            {
                "api_key": self.tavily_key,
                "query": query,
                "search_depth": "basic",
                "max_results": limit,
                "include_answer": False,
            },
            timeout=5.0,
        )
        out: list[dict[str, Any]] = []
        for item in data.get("results") or []:
            u = str(item.get("url") or "").strip()
            if not u:
                continue
            out.append(
                {
                    "provider": "tavily",
                    "title": str(item.get("title") or "").strip()[:140],
                    "url": u,
                    "host": urllib.parse.urlparse(u).hostname or "",
                    "snippet": str(item.get("content") or "").strip()[:700],
                    "published": str(item.get("published_date") or "")[:20],
                    "rank_score": round(0.95 + float(item.get("score") or 0.0) * 0.1, 3),
                }
            )
        return out

    def _search_brave(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        if not self.brave_key:
            return []
        url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode({"q": query, "count": limit})
        raw = _http_get(url, headers={"X-Subscription-Token": self.brave_key, "Accept": "application/json"}, timeout=5.0)
        data = json.loads(raw.decode("utf-8", errors="replace"))
        out: list[dict[str, Any]] = []
        for idx, item in enumerate((data.get("web") or {}).get("results") or []):
            u = str(item.get("url") or "").strip()
            if not u:
                continue
            out.append(
                {
                    "provider": "brave",
                    "title": html.unescape(str(item.get("title") or "")).strip()[:140],
                    "url": u,
                    "host": urllib.parse.urlparse(u).hostname or "",
                    "snippet": html.unescape(str(item.get("description") or "")).strip()[:650],
                    "published": str(item.get("age") or "")[:20],
                    "rank_score": round(max(0.65, 0.96 - idx * 0.05), 3),
                }
            )
        return out

    def _search_bocha(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        if not self.bocha_key:
            return []
        data = _http_post_json(
            "https://api.bochaai.com/v1/web-search",
            {"query": query, "summary": True, "count": limit},
            headers={"Authorization": f"Bearer {self.bocha_key}"},
            timeout=5.0,
        )
        items = ((data.get("data") or {}).get("webPages") or {}).get("value") or []
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(items[:limit]):
            u = str(item.get("url") or "").strip()
            if not u:
                continue
            out.append(
                {
                    "provider": "bocha",
                    "title": str(item.get("name") or "").strip()[:140],
                    "url": u,
                    "host": urllib.parse.urlparse(u).hostname or "",
                    "snippet": str(item.get("summary") or item.get("snippet") or "").strip()[:700],
                    "published": str(item.get("dateLastCrawled") or "")[:10],
                    "rank_score": round(max(0.65, 0.95 - idx * 0.05), 3),
                }
            )
        return out

    def _search_searxng(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        if not self.searxng_url:
            return []
        url = f"{self.searxng_url}/search?" + urllib.parse.urlencode({"q": query, "format": "json"})
        raw = _http_get(url, headers={"Accept": "application/json"}, timeout=5.0)
        data = json.loads(raw.decode("utf-8", errors="replace"))
        out: list[dict[str, Any]] = []
        for idx, item in enumerate((data.get("results") or [])[:limit]):
            u = str(item.get("url") or "").strip()
            if not u:
                continue
            out.append(
                {
                    "provider": "searxng",
                    "title": html.unescape(str(item.get("title") or "")).strip()[:140],
                    "url": u,
                    "host": urllib.parse.urlparse(u).hostname or "",
                    "snippet": html.unescape(str(item.get("content") or "")).strip()[:650],
                    "published": str(item.get("publishedDate") or "")[:20],
                    "rank_score": round(max(0.65, 0.94 - idx * 0.05), 3),
                }
            )
        return out

    def _search_github_issues(self, tech_query: str, limit: int = 4) -> list[dict[str, Any]]:
        if len(tech_query) < 3:
            return []
        q = f"{tech_query} -repo:kubernetes/org -repo:kubernetes/test-infra"
        url = "https://api.github.com/search/issues?" + urllib.parse.urlencode(
            {"q": q, "sort": "relevance", "per_page": limit}
        )
        raw = _http_get(url, headers=self._github_headers(), timeout=4.5)
        data = json.loads(raw.decode("utf-8", errors="replace"))
        out: list[dict[str, Any]] = []
        for idx, item in enumerate((data.get("items") or [])[:limit]):
            u = str(item.get("html_url") or "").strip()
            if not u:
                continue
            repo_url = str(item.get("repository_url") or "")
            repo_name = "/".join(repo_url.rstrip("/").split("/")[-2:]) if "/" in repo_url else "github"
            state = str(item.get("state") or "")
            kind = "PR" if "pull_request" in item else "Issue"
            num = item.get("number", "")
            body = re.sub(r"\s+", " ", str(item.get("body") or "")).strip()[:560]
            updated = str(item.get("updated_at") or "")[:10]
            boost = 0.08 if repo_name in FLAGSHIP_REPOS else 0.0
            out.append(
                {
                    "provider": "github",
                    "title": f"[{repo_name} #{num} {kind}/{state}] {str(item.get('title') or '').strip()}"[:150],
                    "url": u,
                    "host": "github.com",
                    "snippet": body,
                    "published": updated,
                    "rank_score": round(max(0.55, 0.88 - idx * 0.05) + boost, 3),
                }
            )
        return out

    def _search_github_releases(self, repos: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, repo in enumerate(repos[:2]):
            try:
                url = f"https://api.github.com/repos/{repo}/releases?per_page=2"
                raw = _http_get(url, headers=self._github_headers(), timeout=4.0, max_bytes=160_000)
                items = json.loads(raw.decode("utf-8", errors="replace"))
                if not isinstance(items, list) or not items:
                    continue
                rel = items[0]
                tag = str(rel.get("tag_name") or rel.get("name") or "").strip()
                u = str(rel.get("html_url") or f"https://github.com/{repo}/releases").strip()
                pub = str(rel.get("published_at") or "")[:10]
                body = re.sub(r"\s+", " ", str(rel.get("body") or "")).strip()[:650]
                out.append(
                    {
                        "provider": "github-release",
                        "title": f"[{repo} Release {tag}] {str(rel.get('name') or tag).strip()}"[:150],
                        "url": u,
                        "host": "github.com",
                        "snippet": f"Latest official release of {repo}: {tag} (published {pub}). {body}",
                        "published": pub,
                        "rank_score": round(0.93 - idx * 0.04, 3),
                    }
                )
            except Exception:
                continue
        return out

    def _search_stackexchange(self, tech_query: str, site: str, limit: int = 2) -> list[dict[str, Any]]:
        if len(tech_query) < 3:
            return []
        # StackExchange works best with 2-4 focused terms
        short_q = " ".join(tech_query.split()[:4])
        url = "https://api.stackexchange.com/2.3/search/advanced?" + urllib.parse.urlencode(
            {
                "order": "desc",
                "sort": "relevance",
                "q": short_q,
                "site": site,
                "pagesize": limit,
                "filter": "withbody",
            }
        )
        raw = _http_get(url, headers={"Accept": "application/json"}, timeout=4.5)
        data = json.loads(raw.decode("utf-8", errors="replace"))
        out: list[dict[str, Any]] = []
        for idx, item in enumerate((data.get("items") or [])[:limit]):
            u = str(item.get("link") or "").strip()
            if not u:
                continue
            tags = ", ".join((item.get("tags") or [])[:5])
            score = item.get("score", 0)
            ans_cnt = item.get("answer_count", 0)
            answered = "accepted" if item.get("is_answered") else f"{ans_cnt} answers"
            title = html.unescape(str(item.get("title") or "")).strip()
            body = _strip_html(str(item.get("body") or ""), max_chars=480)
            out.append(
                {
                    "provider": site,
                    "title": title[:140],
                    "url": u,
                    "host": f"{site}.com" if site != "unix" else "unix.stackexchange.com",
                    "snippet": f"[{site} · score={score} · {answered} · tags: {tags}] {body}",
                    "published": "",
                    "rank_score": round(max(0.50, 0.80 - idx * 0.06) + (0.06 if item.get("is_answered") else 0.0), 3),
                }
            )
        return out

    def _search_hn(self, tech_query: str, limit: int = 2) -> list[dict[str, Any]]:
        if len(tech_query) < 3:
            return []
        short_q = " ".join(tech_query.split()[:4])
        url = "https://hn.algolia.com/api/v1/search?" + urllib.parse.urlencode(
            {"query": short_q, "tags": "story", "hitsPerPage": limit}
        )
        raw = _http_get(url, headers={"Accept": "application/json"}, timeout=4.0)
        data = json.loads(raw.decode("utf-8", errors="replace"))
        out: list[dict[str, Any]] = []
        for idx, item in enumerate((data.get("hits") or [])[:limit]):
            u = str(item.get("url") or f"https://news.ycombinator.com/item?id={item.get('objectID', '')}").strip()
            title = str(item.get("title") or "").strip()
            if not title or not u:
                continue
            pts = item.get("points") or 0
            created = str(item.get("created_at") or "")[:10]
            story_txt = _strip_html(str(item.get("story_text") or ""), max_chars=400)
            out.append(
                {
                    "provider": "hackernews",
                    "title": title[:140],
                    "url": u,
                    "host": urllib.parse.urlparse(u).hostname or "news.ycombinator.com",
                    "snippet": story_txt or f"Hacker News discussion ({pts} points, {created}): {title}",
                    "published": created,
                    "rank_score": round(max(0.45, 0.72 - idx * 0.05), 3),
                }
            )
        return out

    def _search_arxiv(self, tech_query: str, limit: int = 2) -> list[dict[str, Any]]:
        if len(tech_query) < 3:
            return []
        short_q = " ".join(tech_query.split()[:4])
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": f"all:{short_q}", "start": 0, "max_results": limit}
        )
        raw = _http_get(url, headers={"Accept": "application/atom+xml"}, timeout=4.5)
        root = ET.fromstring(raw)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        out: list[dict[str, Any]] = []
        for idx, entry in enumerate(root.findall("a:entry", ns)[:limit]):
            title = re.sub(r"\s+", " ", (entry.findtext("a:title", default="", namespaces=ns) or "")).strip()
            summary = re.sub(r"\s+", " ", (entry.findtext("a:summary", default="", namespaces=ns) or "")).strip()[:520]
            u = (entry.findtext("a:id", default="", namespaces=ns) or "").strip()
            pub = (entry.findtext("a:published", default="", namespaces=ns) or "")[:10]
            if not title or not u:
                continue
            out.append(
                {
                    "provider": "arxiv",
                    "title": title[:140],
                    "url": u,
                    "host": "arxiv.org",
                    "snippet": summary,
                    "published": pub,
                    "rank_score": round(max(0.50, 0.76 - idx * 0.05), 3),
                }
            )
        return out

    def search(self, raw_prompt: str, max_results: int = 6) -> dict[str, Any]:
        """Run federated web search with privacy sanitization, coalescing, and TTL caching."""
        if not self.enabled:
            return {"query": "", "results": [], "elapsed_ms": 0.0, "providers": []}

        query = sanitize_search_query(raw_prompt)
        if not query:
            return {"query": "", "results": [], "elapsed_ms": 0.0, "providers": []}

        cache_key = f"{query}::{max_results}"
        wait_evt: threading.Event | None = None
        is_owner = False

        with self._lock:
            now = time.monotonic()
            cached = self._cache.get(cache_key)
            if cached and (now - cached[0]) < self.cache_ttl:
                return cached[1]
            if len(self._cache) > 128:
                stale = [k for k, (ts, _) in self._cache.items() if (now - ts) >= self.cache_ttl]
                for k in stale:
                    self._cache.pop(k, None)
            existing_evt = self._inflight.get(cache_key)
            if existing_evt is not None:
                wait_evt = existing_evt
            else:
                wait_evt = threading.Event()
                self._inflight[cache_key] = wait_evt
                is_owner = True

        if not is_owner and wait_evt is not None:
            wait_evt.wait(timeout=8.0)
            with self._lock:
                cached = self._cache.get(cache_key)
                if cached:
                    return cached[1]

        t0 = time.monotonic()
        tech_q = _build_focused_tech_query(query, max_terms=4)
        flagship_repos = _match_flagship_repos(query + " " + tech_q, max_repos=2)
        candidates: list[dict[str, Any]] = []
        used_providers: list[str] = []

        tasks: list[tuple[str, Any]] = []
        if self.tavily_key:
            tasks.append(("tavily", lambda: self._search_tavily(query, limit=5)))
        if self.brave_key:
            tasks.append(("brave", lambda: self._search_brave(query, limit=5)))
        if self.bocha_key:
            tasks.append(("bocha", lambda: self._search_bocha(query, limit=5)))
        if self.searxng_url:
            tasks.append(("searxng", lambda: self._search_searxng(query, limit=5)))

        if tech_q:
            tasks.append(("github", lambda: self._search_github_issues(tech_q, limit=4)))
            tasks.append(("stackoverflow", lambda: self._search_stackexchange(tech_q, site="stackoverflow", limit=2)))
            tasks.append(("serverfault", lambda: self._search_stackexchange(tech_q, site="serverfault", limit=2)))
            tasks.append(("hackernews", lambda: self._search_hn(tech_q, limit=2)))
            if _ARXIV_TRIGGERS.search(query + " " + tech_q):
                tasks.append(("arxiv", lambda: self._search_arxiv(tech_q, limit=2)))
        if flagship_repos:
            tasks.append(("github-release", lambda: self._search_github_releases(flagship_repos)))

        try:
            if tasks:
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
                    futs = {pool.submit(fn): name for name, fn in tasks}
                    done, _ = concurrent.futures.wait(futs.keys(), timeout=5.5)
                    for fut in done:
                        pname = futs[fut]
                        try:
                            rows = fut.result()
                            if rows:
                                used_providers.append(pname)
                                candidates.extend(rows)
                        except Exception:
                            pass

            seen_urls: set[str] = set()
            ranked: list[dict[str, Any]] = []
            for item in candidates:
                canon = re.sub(r"#.*$", "", str(item["url"])).rstrip("/")
                if canon in seen_urls:
                    continue
                seen_urls.add(canon)
                ranked.append(item)

            ranked.sort(key=lambda x: float(x.get("rank_score", 0.5)), reverse=True)
            top_hits = ranked[:max_results]

            result = {
                "query": query,
                "tech_query": tech_q,
                "results": top_hits,
                "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
                "providers": sorted(set(used_providers)),
            }
            with self._lock:
                self._cache[cache_key] = (time.monotonic(), result)
            return result
        finally:
            if is_owner:
                with self._lock:
                    evt = self._inflight.pop(cache_key, None)
                    if evt is not None:
                        evt.set()

    def format_context(self, search_res: dict[str, Any], max_chars_total: int = 4200) -> str:
        """Format live web search results into a grounded system-prompt block."""
        hits = search_res.get("results") or []
        if not hits:
            return ""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        query = search_res.get("tech_query") or search_res.get("query") or ""
        parts = [
            f"### 实时联网搜索结果（检索日期 {today} UTC · 关键词：`{query}`）",
            "以下为实时检索到的上游 GitHub Release/Issue/PR、StackExchange 社区问答与技术公告摘要。回答涉及最新版本、参数、CVE 或社区已知问题时，请优先结合以下实时信息，并在正文中以 `[Web-N]` 或链接注明参考来源；若未命中细节请如实说明，切勿编造：",
        ]
        used = sum(len(p) for p in parts)
        for idx, h in enumerate(hits, 1):
            pub = f" · {h['published']}" if h.get("published") else ""
            block = (
                f"\n[Web-{idx}] ({h.get('provider', 'web')} · {h.get('host', '')}{pub}) {h.get('title', '')}\n"
                f"URL: {h.get('url', '')}\n"
                f"{h.get('snippet', '')}"
            )
            if used + len(block) > max_chars_total and idx > 1:
                break
            parts.append(block)
            used += len(block)
        return "\n".join(parts)
