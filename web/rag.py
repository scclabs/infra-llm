#!/usr/bin/env python3
"""Pure-Python Hybrid BM25 + Technical-Symbol Retriever for Infra-LLM Web Arena.

Designed specifically for Infrastructure / K8s / Linux / Networking / Storage / AI-Infra / HPC:
- Preserves exact technical identifiers (e.g. `NCCL_IB_TC`, `oom_score_adj`, `Xid`,
  `CiliumNetworkPolicy`, `soperator`, `3fs`, `mlnx_qos`, `--inoderatio`, `VAP`)
  alongside CJK bigrams and normalized English terms.
- Zero third-party dependencies (runs in <5ms per query on ~3,400 chunks inside
  the Python 3.12-slim Arena container).
"""

from __future__ import annotations

import json
import math
import pathlib
import re
from collections import Counter, defaultdict
from typing import Any

# Match technical identifiers (with underscores/hyphens/dots/slashes), words, or CJK runs
_TECH_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_./:-]{1,48}|[\u4e00-\u9fff]+")
_SPLIT_SUB_RE = re.compile(r"[_./:-]+")

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "not", "but", "can", "will", "your", "you", "use", "using",
    "true", "false", "none", "null", "yaml", "bash", "json", "http", "https",
    "example", "com", "api", "v1", "default", "name", "spec", "metadata",
})


def tokenize_infra(text: str) -> list[str]:
    """Extract exact technical symbols, sub-tokens, and CJK bigrams."""
    tokens: list[str] = []
    for m in _TECH_TOKEN_RE.finditer(text):
        tok = m.group(0)
        if "\u4e00" <= tok[0] <= "\u9fff":
            # CJK unigrams (for short technical words) + bigrams (for phrases)
            n = len(tok)
            if n == 1:
                tokens.append(tok)
            else:
                for i in range(n - 1):
                    tokens.append(tok[i : i + 2])
                if n <= 4:
                    tokens.append(tok)
        else:
            low = tok.lower().strip(".:/-")
            if len(low) < 2 or low in _STOPWORDS:
                continue
            tokens.append(low)
            # Also index component sub-tokens for snake_case / kebab-case / flags
            parts = _SPLIT_SUB_RE.split(low)
            if len(parts) > 1:
                for p in parts:
                    if len(p) >= 2 and p not in _STOPWORDS:
                        tokens.append(p)
    return tokens


class InfraBM25Index:
    """In-memory BM25+ index over sanitized infrastructure knowledge chunks."""

    def __init__(self, chunks_path: str | pathlib.Path) -> None:
        self.chunks_path = pathlib.Path(chunks_path)
        self.docs: list[dict[str, Any]] = []
        self.doc_lens: list[int] = []
        self.avg_len: float = 1.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.idf: dict[str, float] = {}
        self.loaded = False
        if self.chunks_path.is_file():
            self._build()

    def _build(self) -> None:
        docs: list[dict[str, Any]] = []
        doc_lens: list[int] = []
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        with open(self.chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                doc_idx = len(docs)
                docs.append({
                    "id": row.get("id", f"doc-{doc_idx}"),
                    "domain": row.get("domain", ""),
                    "source": row.get("source", ""),
                    "path": row.get("path", ""),
                    "title": row.get("title", ""),
                    "text": row.get("text", ""),
                })
                # Boost title + path tokens by repeating once
                header = f"{row.get('title', '')} {row.get('path', '')} {row.get('domain', '')}"
                toks = tokenize_infra(header) * 2 + tokenize_infra(row.get("text", ""))
                tf = Counter(toks)
                doc_lens.append(len(toks))
                for term, freq in tf.items():
                    postings[term].append((doc_idx, freq))

        n_docs = len(docs)
        if n_docs == 0:
            return
        self.docs = docs
        self.doc_lens = doc_lens
        self.avg_len = max(1.0, sum(doc_lens) / n_docs)
        self.postings = postings
        self.idf = {
            term: math.log(1.0 + (n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in postings.items()
        }
        self.loaded = True

    def search(self, query: str, top_k: int = 4, max_chars_total: int = 5200) -> list[dict[str, Any]]:
        if not self.loaded or not query.strip():
            return []
        q_toks = tokenize_infra(query)
        if not q_toks:
            return []

        k1 = 1.5
        b = 0.75
        scores: dict[int, float] = defaultdict(float)
        q_tf = Counter(q_toks)
        for term, q_cnt in q_tf.items():
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            # Extra boost for rare technical identifiers (e.g. Xid, mlnx_qos, soperator, 3fs)
            q_weight = (1.0 + 0.3 * min(q_cnt - 1, 3)) * (1.25 if idf > 4.5 else 1.0)
            for doc_idx, tf in plist:
                dl = self.doc_lens[doc_idx]
                denom = tf + k1 * (1.0 - b + b * dl / self.avg_len)
                scores[doc_idx] += q_weight * idf * (tf * (k1 + 1.0)) / denom

        if not scores:
            return []

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        # Source-diversified top-k (at most 2 chunks from the exact same file path)
        results: list[dict[str, Any]] = []
        per_path: Counter[str] = Counter()
        used_chars = 0
        min_score = ranked[0][1] * 0.28

        for doc_idx, sc in ranked[: top_k * 6]:
            if len(results) >= top_k:
                break
            if sc < min_score and results:
                break
            doc = self.docs[doc_idx]
            path_key = f"{doc['source']}/{doc['path']}"
            if per_path[path_key] >= 2:
                continue
            snippet = doc["text"].strip()
            if used_chars + len(snippet) > max_chars_total:
                rem = max_chars_total - used_chars
                if rem < 350:
                    break
                snippet = snippet[:rem].rstrip() + "\n..."
            per_path[path_key] += 1
            used_chars += len(snippet)
            results.append({
                "id": doc["id"],
                "domain": doc["domain"],
                "source": doc["source"],
                "path": doc["path"],
                "title": doc["title"],
                "score": round(sc, 2),
                "text": snippet,
            })
        return results

    def format_context(self, hits: list[dict[str, Any]]) -> str:
        if not hits:
            return ""
        blocks = [
            "以下是从基础设施知识库（k8s-in-action / k8s-journey / storage-journey / 上游 Bugfix）检索到的高相关参考资料。"
            "请优先依据这些一手配置、参数与故障案例作答；如参考资料未覆盖具体版本细节，请明确指出前置条件并给出验证命令，严禁编造不存在的参数或字段：\n"
        ]
        for i, h in enumerate(hits, 1):
            blocks.append(f"### [参考 {i}] {h['source']}/{h['path']} ({h['domain']})\n{h['text']}\n")
        return "\n".join(blocks)
