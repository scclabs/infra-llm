# Infra-LLM Side-by-Side Comparison Arena (`web/`)

Zero-dependency Python 3.12 + HTML/JS side-by-side web UI that streams responses simultaneously from **Base `Qwen/Qwen4-35B-A3B`** and **Final `Infra-LLM v2`** deployed on `bz1-dev1`, with real-time TTFT/throughput telemetry, collapsible `<think>` reasoning display, and automatic deterministic code verification (`fences`, `bash -n`, `YAML`, `Go`, `Python AST`, `JSON`).

## Live Cluster Deployment (`bz1-dev1`)

- **Web Arena URL**: `https://arena.infra-llm.dev1.bz1.paratera.com:2233`
- **Manifest**: [`platform/web/arena.yaml`](../platform/web/arena.yaml)
- **Deploy / Hot-Update**:

```bash
make deploy-arena
```

## Local Development

```bash
BASE_API_URL=https://qwen4-base.infra-llm.dev1.bz1.paratera.com:2233 \
BASE_EXTRA_HEADER="x-infersvc-model: infra-llm/qwen4-35b-a3b-base" \
FINAL_API_URL=https://qwen4.infra-llm.dev1.bz1.paratera.com:2233 \
FINAL_EXTRA_HEADER="x-infersvc-model: infra-llm/qwen4-35b-a3b" \
python3 web/server.py
```
