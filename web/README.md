# Infra-LLM Side-by-Side Comparison Arena (`web/`)

Zero-dependency Python 3.12 + HTML/JS side-by-side web UI that streams responses simultaneously from **Base `Qwen/Qwen4-35B-A3B`** and **Final `Infra-LLM v3`** deployed on `bz1-dev1`, with:
- Real-time TTFT/throughput telemetry, collapsible `<think>` reasoning (`thinking_token_budget`), and one-tap continuation.
- **Local Hybrid BM25 RAG (`📚 知识库`, `web/rag.py`)**: 3,419 sanitized infrastructure chunks (`k8s-in-action`, `storage-journey`, `k8s-journey`, AI platform docs & upstream bugfixes, `~1 ms` latency).
- **Live Technical Web Search (`🌐 联网搜索`, `web/web_search.py`)**: privacy-sanitized federated search (GitHub Issues/PRs, official GitHub Releases, StackOverflow/ServerFault, Hacker News Algolia, arXiv; optionally extensible with `TAVILY_API_KEY`, `BRAVE_API_KEY`, `BOCHA_API_KEY`, `SEARXNG_URL`, `GITHUB_TOKEN`), coalesced & cached across dual-model comparisons.
- Automatic deterministic code verification (`fences`, `bash -n`, `YAML`, `Go`, `Python AST`, `JSON`).

## Live Cluster Deployment (`bz1-dev1`)

- **Web Arena URL**: `https://infra-llm-arena.dev1.bz1.paratera.com:2233`
- **Manifest**: [`platform/web/arena.yaml`](../platform/web/arena.yaml)
- **Deploy / Hot-Update**:

```bash
make deploy-arena
```

## Local Development

```bash
BASE_API_URL=https://infra-llm-base.dev1.bz1.paratera.com:2233 \
BASE_EXTRA_HEADER="x-infersvc-model: infra-llm/qwen4-35b-a3b-base" \
FINAL_API_URL=https://infra-llm.dev1.bz1.paratera.com:2233 \
FINAL_EXTRA_HEADER="x-infersvc-model: infra-llm/qwen4-35b-a3b" \
python3 web/server.py
```
