SHELL := /bin/bash
export KUBECONFIG := /etc/rancher/k3s/k3s.yaml

BASE_IMAGE             ?= biohub-base:latest
DET_IMAGE              ?= biohub-detection:latest
TRK_IMAGE              ?= biohub-tracking:latest
MINIO_DIR              ?= minio
MINIO_HEALTH_URL       ?= http://172.17.0.1:9000/minio/health/live
K8S_PIPELINE           ?= k8s/pipeline.yaml
K8S_LOADGEN            ?= k8s/load-gen.yaml
K8S_HPA                ?= k8s/hpa.yaml
GRAFANA_DASHBOARD_JSON ?= grafana/biohub-grafana-dashboard.json
OUTPUT_ROOT            ?= /mnt/data/pipeline_outputs
TRACE_PATH             ?= $(OUTPUT_ROOT)/traces/ramp_trace.csv
HPA_CLUSTER_CSV        ?= $(OUTPUT_ROOT)/t4_hpa_cluster.csv
T0                     ?= 0.01535
TRACE_VIDEO_ID         ?=
COOLDOWN_S             ?= 180
SKIP_BUILD             ?= 0

.PHONY: build import-k3s setup-fixes minio-up check-minio grafana-dashboard deploy monitor monitor-bg monitor-stop load-gen ramp-trace m3-hpa m3 clean clean-all

build:
	docker build -t $(BASE_IMAGE) -f Dockerfile.base .
	docker build -t $(DET_IMAGE) -f Dockerfile.detection .
	docker build -t $(TRK_IMAGE) -f Dockerfile.tracking .
	$(MAKE) -C $(MINIO_DIR) build-minio
	$(MAKE) import-k3s

import-k3s:
	@if sudo k3s kubectl get nodes -o jsonpath='{.items[0].status.nodeInfo.containerRuntimeVersion}' 2>/dev/null | grep -q '^docker://'; then \
		echo "[k3s] Node uses Docker runtime; skipping containerd import."; \
	else \
		echo "[k3s] Importing local Docker images into containerd..."; \
		docker save $(BASE_IMAGE) $(DET_IMAGE) $(TRK_IMAGE) | sudo k3s ctr images import -; \
	fi

setup-fixes:
	mkdir -p $(OUTPUT_ROOT) $(OUTPUT_ROOT)/traces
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

grafana-dashboard:
	@test -f $(GRAFANA_DASHBOARD_JSON) || (echo "[grafana] ERROR: Missing $(GRAFANA_DASHBOARD_JSON)" >&2; exit 1)
	kubectl create configmap grafana-dashboards \
	    --from-file=biohub-grafana-dashboard.json=$(GRAFANA_DASHBOARD_JSON) \
	    --dry-run=client -o yaml | kubectl apply -f -

deploy: setup-fixes minio-up check-minio grafana-dashboard
	kubectl apply -f $(K8S_PIPELINE)
	kubectl rollout restart deployment/grafana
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

monitor-bg: monitor-stop
	@echo "[monitor-bg] Starting Prometheus (9090) & Grafana (3000) port-forwards..."
	@nohup kubectl port-forward service/prometheus 9090:9090 </dev/null >/tmp/pf-prometheus.log 2>&1 &
	@nohup kubectl port-forward service/grafana 3000:3000 </dev/null >/tmp/pf-grafana.log 2>&1 &
	@sleep 3
	@curl -sf http://127.0.0.1:3000/api/health >/dev/null && echo "[monitor-bg] Grafana ready at http://127.0.0.1:3000 (admin/admin)" || echo "[monitor-bg] WARN: check /tmp/pf-grafana.log"
	@curl -sf http://127.0.0.1:9090/api/v1/targets | grep -o '"health":"[^"]*"' || echo "[monitor-bg] Waiting for first Prometheus scrape..."

monitor-stop:
	@pkill -f "[k]ubectl port-forward" >/dev/null 2>&1 || true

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

ramp-trace:
	@mkdir -p $(OUTPUT_ROOT)/traces
	@if [ -f "$(TRACE_PATH)" ]; then \
	    echo "[ramp-trace] Reusing existing trace: $(TRACE_PATH)"; \
	elif [ -n "$(TRACE_VIDEO_ID)" ]; then \
	    python3 scripts/make_ramp_trace.py --t0 $(T0) --video-id "$(TRACE_VIDEO_ID)" --out "$(TRACE_PATH)"; \
	else \
	    python3 scripts/make_ramp_trace.py --t0 $(T0) --out "$(TRACE_PATH)"; \
	fi

m3-hpa: ramp-trace
	@chmod +x scale_stage.sh scripts/sample_cluster.sh scripts/make_ramp_trace.py
	@echo "[m3] Ensuring cell-detection starts at 1 replica..."
	kubectl delete -f $(K8S_HPA) --ignore-not-found
	./scale_stage.sh detection 1
	kubectl rollout status deployment/cell-detection --timeout=120s
	@echo "[m3] Waiting for metrics-server to report cell-detection CPU..."
	@for i in $$(seq 1 24); do \
	    if kubectl top pods -l app=cell-detection --no-headers 2>/dev/null | grep -q .; then \
	        echo "[m3] metrics-server OK"; \
	        break; \
	    fi; \
	    if [ "$$i" = "24" ]; then \
	        echo "[m3] ERROR: metrics-server did not return data for cell-detection after 120s." >&2; \
	        exit 1; \
	    fi; \
	    sleep 5; \
	done
	@echo "[m3] Waiting for Prometheus to scrape cell-detection (up == 1)..."
	@for i in $$(seq 1 18); do \
	    if curl -sfG http://127.0.0.1:9090/api/v1/query --data-urlencode 'query=count(up{job="cell-detection"} == 1)' | grep -q '"1"'; then \
	        echo "[m3] Prometheus scrape target OK"; \
	        break; \
	    fi; \
	    sleep 5; \
	done
	@echo "[m3] Applying HPA ($(K8S_HPA))..."
	kubectl apply -f $(K8S_HPA)
	@echo "[m3] Starting cluster sampler -> $(HPA_CLUSTER_CSV)"
	@pkill -f "[s]ample_cluster.sh" >/dev/null 2>&1 || true
	@rm -f "$(HPA_CLUSTER_CSV)"
	@set -e; \
	./scripts/sample_cluster.sh "$(HPA_CLUSTER_CSV)" 5 >/tmp/t4_hpa_sampler.log 2>&1 & \
	SAMPLER_PID=$$!; \
	cleanup() { \
	    kill "$$SAMPLER_PID" >/dev/null 2>&1 || true; \
	    wait "$$SAMPLER_PID" >/dev/null 2>&1 || true; \
	}; \
	trap cleanup EXIT INT TERM; \
	$(MAKE) load-gen; \
	if [ "$(COOLDOWN_S)" -gt 0 ]; then \
	    echo "[m3] Cooling down $(COOLDOWN_S)s to capture HPA scale-down (Ctrl+C to stop early)..."; \
	    sleep "$(COOLDOWN_S)"; \
	fi; \
	cleanup; \
	trap - EXIT INT TERM
	kubectl delete -f $(K8S_HPA) --ignore-not-found
	@LATEST=$$(ls -1dt $(OUTPUT_ROOT)/trace_* 2>/dev/null | head -n 1 || echo '<RUN_ID>'); \
	echo ""; \
	echo "================ M3 HPA TEST COMPLETE ================"; \
	echo "Latest run dir : $$LATEST"; \
	echo "Cluster CSV    : $(HPA_CLUSTER_CSV)"; \
	echo "Grafana UI     : http://127.0.0.1:3000 (admin/admin, preloaded)"; \
	echo "Prometheus UI  : http://127.0.0.1:9090"; \
	echo "Stop port-fwds : make monitor-stop"; \
	echo "======================================================"

m3: $(if $(filter 1,$(SKIP_BUILD)),,build) deploy monitor-bg m3-hpa

clean: monitor-stop
	@pkill -f "[s]ample_cluster.sh" >/dev/null 2>&1 || true
	kubectl delete -f $(K8S_HPA) --ignore-not-found
	kubectl delete -f $(K8S_LOADGEN) --ignore-not-found
	kubectl delete -f $(K8S_PIPELINE) --ignore-not-found
	kubectl delete cm grafana-dashboards grafana-dashboard-provider grafana-datasources --ignore-not-found
	kubectl delete pod minio-check dns-check net-test --ignore-not-found

clean-all: clean
	$(MAKE) -C $(MINIO_DIR) clean-all
	@echo "[clean-all] Note: /mnt/data/minio_data and /mnt/data/pipeline_outputs were left intact."
