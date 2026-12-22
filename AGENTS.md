# AGENTS.md — Operating Manual for `scclabs/infra-llm`

This file defines the mandatory engineering rules for AI Agents (and human contributors) working on `infra-llm`.

## 1. Core Mandate: End-to-End Platform Dogfooding

Every stage of the model lifecycle **MUST** run through the self-developed [`scclabs`](https://github.com/scclabs) AI platform components deployed on Kubernetes cluster `bz1-dev1`:

1. **Never bypass platform CRDs with ad-hoc raw Pods/Deployments** unless explicitly running a one-off diagnostic probe.
2. Always use the right component for the job:
   - Tenant isolation, quotas, Kueue queues, Harbor robot credentials $\rightarrow$ `Workspace` (`workspace.scclabs.dev`)
   - Model acquisition & zero-copy mount $\rightarrow$ `ModelSyncJob` / `ClusterModel` / `ClusterModelPool` (`modeldock.scclabs.dev`)
   - Versioned read-only datasets $\rightarrow$ `ClusterDatasetPool` / `ClusterDataset` / `Dataset` (`datadock.scclabs.dev`)
   - Custom container images $\rightarrow$ `ImageBuild` (`imgbuild.scclabs.dev`) pushing to `cr.dev1.bz1.paratera.com:7443`
   - Distributed preflight, SFT, and RL training $\rightarrow$ `TrainTask` (`training.scclabs.dev`)
   - Evaluation serving, internal beta, and online RL rollout $\rightarrow$ `InferenceService` / `RolloutChannel` / `ModelRoute` (`infer.scclabs.dev`)
   - Node anomaly tracking & remediation $\rightarrow$ `NodeReport` (`nodehealth.scclabs.dev`)
   - Metrics & dashboards $\rightarrow$ `observability.scclabs.dev`

## 2. Cross-Repository Bug-Fix & Cluster Upgrade Protocol

Whenever a training, data, build, or inference step uncovers a **bug, schema mismatch, missing feature, or operational papercut** in any `scclabs` component:

1. **Log it first**: Append an entry with status `Open` to [`docs/platform-issues.md`](docs/platform-issues.md) with reproduction YAML/error output and affected component.
2. **Spawn a dedicated Agent in the target component repository**:
   - Do **not** hack around a genuine platform bug inside `infra-llm` manifests or bash wrappers if the fix belongs in the operator/controller/chart.
   - Launch a subagent / `delegate_task` targeting the corresponding local repository (see the mapping table below), following its own `AGENTS.md`, git hygiene (pull latest `main`, clean merged branches, worktree from latest `main`), tests, and lint gates.
3. **Verify & roll out to `bz1-dev1`**:
   - Ensure unit/integration/helm tests pass in the component repo.
   - Build/push or release the updated component image/chart and upgrade the Helm release on `bz1-dev1`.
   - Re-run the blocked `infra-llm` workflow step against `bz1-dev1` to verify the fix end-to-end.
4. **Close the loop**: Update [`docs/platform-issues.md`](docs/platform-issues.md) with the PR/commit link, deployed Helm revision on `bz1-dev1`, and verification result, and record key findings in `experiments/log/`.

## 3. Component Repository Map (Local & GitHub)

| Component | Local Path | GitHub Repo | `bz1-dev1` Namespace | Helm Release |
| --- | --- | --- | --- | --- |
| `training` | `/Users/wutz/dev/training` | `scclabs/training` | `training-system` | `training` |
| `infersvc` | `/Users/wutz/dev/infersvc` | `scclabs/infersvc` | `infersvc-system` | `infersvc` |
| `modeldock` | `/Users/wutz/dev/modeldock` | `scclabs/modeldock` | `modeldock-system` | `modeldock` |
| `datadock` | `/Users/wutz/dev/datadock` | `scclabs/datadock` | `datadock-system` | `datadock` |
| `workspace` | `/Users/wutz/dev/workspace` | `scclabs/workspace` | `workspace-system` | `workspace` |
| `imgbuild` | `/Users/wutz/dev/imgbuild` | `scclabs/imgbuild` | `imgbuild-system` | `imgbuild` |
| `devbox` | `/Users/wutz/dev/devbox` | `scclabs/devbox` | `devbox-system` | `devbox` |
| `nodehealth` | `/Users/wutz/dev/nodehealth` | `scclabs/nodehealth` | `nodehealth-system` | `nodehealth` |
| `observability` | `/Users/wutz/dev/observability` | `scclabs/observability` | `observability-system` | `observability` |
| `fileserver` | `/Users/wutz/dev/fileserver` | `scclabs/fileserver` | `fileserver-system` | `fileserver` |
| `arcio` | `/Users/wutz/dev/arcio` | `scclabs/arcio` | `arcio-system` | `arcio` |
| `loop-csi` | `/Users/wutz/dev/loop-csi` | `scclabs/loop-csi` | `kube-system` / CSI | — |

## 4. Experiment & Git Hygiene Rules

- **Reproducibility first**: Every training run (`SFT`, `RLVR`, `Eval`) MUST have:
  1. A committed recipe YAML in `recipes/` and manifest in `platform/`.
  2. A dated log file in `experiments/log/YYYY-MM-DD-NNN-<slug>.md` capturing exact base checkpoint, dataset version, git SHA, hardware/RDMA metrics, loss/reward curves, and benchmark deltas.
  3. An updated row in `experiments/README.md`.
- **No weights, secrets, or raw datasets in Git**: Model checkpoints live in `modeldock` / shared storage (`shared-gpfs` / `shared-vast-cs`), datasets live in `datadock`, and credentials live only in Kubernetes Secrets or Harbor token-exchange.
- **No `:latest` image tags**: `bz1-dev1` (`workspace` admission policy) explicitly sets `forbidLatestTag: true` and restricts image prefixes to approved registries (`cr.dev1.bz1.paratera.com:7443/`, `nvcr.io/`, etc.). Always pin immutable tags or digests.
- **Target Cluster**: Always verify `kubectl config current-context` is `bz1-dev1` before applying or inspecting cluster resources.
