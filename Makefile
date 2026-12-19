SHELL := /bin/bash
KUBE_CONTEXT ?= bz1-dev1
NAMESPACE ?= infra-llm

.PHONY: help cluster-status check-nodes check-platform validate-manifests

help:
	@echo "scclabs/infra-llm targets:"
	@echo "  make cluster-status      - Show bz1-dev1 GPU nodes, ResourcePools, and platform releases"
	@echo "  make check-nodes         - Detailed GPU node taints, conditions, and capacity"
	@echo "  make check-platform      - List ModelHub, DataDock, TrainTask, InferenceService resources"
	@echo "  make validate-manifests  - Client/server schema dry-run of platform YAML manifests"

cluster-status: check-nodes check-platform

check-nodes:
	@echo "=== Context: $(KUBE_CONTEXT) ==="
	kubectl --context $(KUBE_CONTEXT) get nodes -l nvidia.com/gpu.present=true -o wide
	@echo "=== GPU Node Taints & Unhealthy Conditions ==="
	@for n in $$(kubectl --context $(KUBE_CONTEXT) get nodes -l nvidia.com/gpu.present=true -o jsonpath='{.items[*].metadata.name}'); do \
		echo "--- $$n ---"; \
		kubectl --context $(KUBE_CONTEXT) get node $$n -o jsonpath='Taints: {.spec.taints}{"\n"}'; \
		kubectl --context $(KUBE_CONTEXT) get node $$n -o jsonpath='{range .status.conditions[?(@.status=="True")]}  Condition: {.type} ({.reason}: {.message}){"\n"}{end}'; \
	done
	@echo "=== ResourcePools & InstanceTypes ==="
	kubectl --context $(KUBE_CONTEXT) get resourcepools,instancetypes

check-platform:
	@echo "=== Platform Helm Releases ==="
	helm --kube-context $(KUBE_CONTEXT) list -A | grep -E "NAME|training|modelhub|datadock|infersvc|imgbuild|workspace|nodehealth|observability|arcio"
	@echo "=== Active Resources ==="
	kubectl --context $(KUBE_CONTEXT) get workspaces.workspace.scclabs.dev,clustermodelpools,clustermodels,clusterdatasetpools,clusterdatasets 2>/dev/null || true
	kubectl --context $(KUBE_CONTEXT) get traintasks,inferenceservices,rolloutchannels,modelroutes -A 2>/dev/null || true

validate-manifests:
	@echo "Validating YAML/JSON syntax and CRD schemas against $(KUBE_CONTEXT)..."
	@python3 -c "import glob, json, yaml; json.load(open('data/schemas/sample.schema.json')); [list(yaml.safe_load_all(open(f))) for f in sorted(glob.glob('**/*.yaml', recursive=True))]; print('Syntax OK')"
	@if kubectl --context $(KUBE_CONTEXT) get ns $(NAMESPACE) >/dev/null 2>&1; then \
		for f in $$(find platform -name '*.yaml' | sort); do \
			echo "-> [server dry-run] $$f"; \
			kubectl --context $(KUBE_CONTEXT) apply --dry-run=server --validate=strict -f "$$f" >/dev/null || { echo "FAILED: $$f"; exit 1; }; \
		done; \
	else \
		echo "Note: namespace '$(NAMESPACE)' not provisioned yet; running client-side OpenAPI schema validation."; \
		for f in $$(find platform -name '*.yaml' | sort); do \
			echo "-> [client dry-run] $$f"; \
			kubectl --context $(KUBE_CONTEXT) apply --dry-run=client --validate=strict -f "$$f" >/dev/null || { echo "FAILED: $$f"; exit 1; }; \
		done; \
	fi
	@echo "All platform manifests validated cleanly."
