BASE_IMAGE       ?= biohub-base:latest
DET_IMAGE        ?= biohub-detection:latest
TRK_IMAGE        ?= biohub-tracking:latest
MINIO_DIR        ?= minio
MINIO_HEALTH_URL ?= http://172.17.0.1:9000/minio/health/live
K8S_PIPELINE     ?= k8s/pipeline.yaml
K8S_LOADGEN      ?= k8s/load-gen.yaml
OUTPUT_ROOT      ?= /mnt/data/pipeline_outputs

.PHONY: build import-k3s setup-fixes minio-up check-minio deploy monitor load-gen clean clean-all

build:
	docker build -t $(BASE_IMAGE) -f Dockerfile.base .
	docker build -t $(DET_IMAGE) -f Dockerfile.detection .
	docker build -t $(TRK_IMAGE) -f Dockerfile.tracking .
	$(MAKE) -C $(MINIO_DIR) build-minio
	# $(MAKE) import-k3s  # skipped: K3s uses docker: true

import-k3s:
	@echo "[k3s] Importing local Docker images into containerd..."
	docker save $(BASE_IMAGE) $(DET_IMAGE) $(TRK_IMAGE) | sudo k3s ctr images import -

setup-fixes:
	mkdir -p $(OUTPUT_ROOT)
	sudo iptables -C FORWARD -i cni0 -j ACCEPT >/dev/null 2>&1 || sudo iptables -I FORWARD 1 -i cni0 -j ACCEPT
	sudo iptables -C FORWARD -o cni0 -j ACCEPT >/dev/null 2>&1 || sudo iptables -I FORWARD 1 -o cni0 -j ACCEPT

minio-up:
	$(MAKE) -C $(MINIO_DIR) ensure-minio
	$(MAKE) -C $(MINIO_DIR) wait-minio

check-minio:
	@echo "[check-minio] Verifying K3s pod -> MinIO reachability at $(MINIO_HEALTH_URL)..."
	@kubectl delete pod minio-check --ignore-not-found >/dev/null 2>&1 || true
	@if ! kubectl run minio-check --rm -i --restart=Never \
		--image=$(BASE_IMAGE) --image-pull-policy=Never \
		-- curl -sfS --max-time 5 $(MINIO_HEALTH_URL); then \
		echo "[check-minio] ERROR: K3s pod cannot reach MinIO at $(MINIO_HEALTH_URL)." >&2; \
		echo "--- host docker0 address ---" >&2; \
		ip -4 addr show docker0 >&2 || true; \
		echo "--- host iptables INPUT chain ---" >&2; \
		sudo iptables -L INPUT -n -v >&2 || true; \
		exit 1; \
	fi
	@echo ""
	@echo "[check-minio] OK"

deploy: setup-fixes minio-up check-minio
	kubectl apply -f $(K8S_PIPELINE)
	kubectl rollout status deployment/cell-detection --timeout=180s
	kubectl rollout status deployment/cell-tracking --timeout=180s
	kubectl rollout status deployment/prometheus --timeout=120s
	kubectl rollout status deployment/grafana --timeout=120s

monitor:
	@echo "[monitor] Forwarding Prometheus -> localhost:9090 and Grafana -> localhost:3000 (Ctrl+C to stop)"
	@trap 'kill 0' INT TERM EXIT; \
		kubectl port-forward service/prometheus 9090:9090 & \
		kubectl port-forward service/grafana 3000:3000 & \
		wait

load-gen:
	kubectl delete job load-gen --ignore-not-found
	kubectl apply -f $(K8S_LOADGEN)
	@echo "[load-gen] Waiting for pod to start..."
	@for i in $$(seq 1 60); do \
		PHASE=$$(kubectl get pods -l job-name=load-gen -o jsonpath='{.items[0].status.phase}' 2>/dev/null || echo ''); \
		if [ "$$PHASE" = "Running" ] || [ "$$PHASE" = "Succeeded" ] || [ "$$PHASE" = "Failed" ]; then \
			break; \
		fi; \
		sleep 1; \
	done
	kubectl logs -f job/load-gen
	@echo "[load-gen] Waiting for Job status to settle..."
	@SUCCEEDED=0; FAILED=0; ACTIVE=0; \
	for i in $$(seq 1 60); do \
		SUCCEEDED=$$(kubectl get job load-gen -o jsonpath='{.status.succeeded}' 2>/dev/null || echo ''); \
		FAILED=$$(kubectl get job load-gen -o jsonpath='{.status.failed}' 2>/dev/null || echo ''); \
		ACTIVE=$$(kubectl get job load-gen -o jsonpath='{.status.active}' 2>/dev/null || echo ''); \
		if [ "$${SUCCEEDED:-0}" = "1" ] || [ "$${FAILED:-0}" -ge 1 ]; then \
			break; \
		fi; \
		sleep 1; \
	done; \
	if [ "$${SUCCEEDED:-0}" != "1" ]; then \
		echo "[load-gen] ERROR: Job did not succeed (succeeded=$${SUCCEEDED:-0}, failed=$${FAILED:-0}, active=$${ACTIVE:-0})." >&2; \
		kubectl describe job load-gen >&2 || true; \
		exit 1; \
	fi
	@echo "[load-gen] Job succeeded."

clean:
	kubectl delete -f $(K8S_LOADGEN) --ignore-not-found
	kubectl delete -f $(K8S_PIPELINE) --ignore-not-found

clean-all: clean
	$(MAKE) -C $(MINIO_DIR) clean-all
	@echo "[clean-all] Note: /mnt/data/minio_data was left intact."