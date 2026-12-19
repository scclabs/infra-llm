# Deterministic Verifiers (Rejection Sampling & RLVR Rewards)

Every synthetic SFT sample and every RLVR/GRPO rollout is scored by deterministic, executable verifiers rather than vibes:

## Planned Verifier Modules

1. **`go_operator_verifier`**:
   - Extracts Go code / patch blocks into a pre-cached module workspace (`k8s.io/api`, `k8s.io/apimachinery`, `sigs.k8s.io/controller-runtime`).
   - Runs `go vet ./...`, `go build ./...`, and task-specific `go test -race ./...`.
   - Reward: `+0.3` compiles, `+0.2` passes `go vet`, `+0.5` passes unit/envtest assertions.
2. **`k8s_manifest_verifier`**:
   - Validates Kubernetes / `scclabs` / Kueue / Volcano / Cilium manifests via `kubeconform` + `kubectl apply --dry-run=server --validate=strict` against a sandbox API server.
   - Checks security & HA policies (non-root, PDB, anti-affinity, pinned tags).
3. **`shell_ebpf_verifier`**:
   - Runs `bash -n` and `shellcheck -S warning` on Bash diagnostic/remediation scripts.
   - Runs `clang -O2 -target bpf -c` or `bpftrace --dry-run` on eBPF snippets.
4. **`sre_rca_sandbox_verifier`**:
   - Executes multi-turn read-only diagnostic tasks against replayable incident snapshots (real `dmesg`, `NCCL_DEBUG`, `ethtool -S`, `ibstat`, `kubectl describe`, PromQL series) or Chaos-injected ephemeral namespaces on `bz1-dev1`.
   - Scores exact root-cause identification, minimal-command diagnostic efficiency, and safe rollback steps.
