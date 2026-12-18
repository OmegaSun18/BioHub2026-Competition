MINIO_IMAGE        ?= biohub-minio:latest
TEST_IMAGE         ?= biohub-minio-test:latest
MINIO_CONTAINER    ?= biohub-minio
MINIO_BUCKET       ?= model-registry
MINIO_ROOT_USER    ?= minioadmin
MINIO_ROOT_PASSWORD ?= minioadmin
MINIO_DATA_DIR     ?= /mnt/data/minio_data
HOST_DATA_DIR      ?= /mnt/data
MINIO_PORT         ?= 9000
MINIO_CONSOLE_PORT ?= 9001

MODEL_NAME         ?= temporal_diff+erode
MODEL_VERSION      ?= small
TRACKER_NAME       ?= tracker
TRACKER_VERSION    ?= v4

.PHONY: build-minio build-test ensure-minio wait-minio run-test update-model clean-minio clean-all

build-minio:
	docker build -t $(MINIO_IMAGE) -f Dockerfile .

build-test:
	docker build -t $(TEST_IMAGE) -f minio_test/Dockerfile minio_test

ensure-minio:
	@if docker inspect -f '{{.State.Running}}' $(MINIO_CONTAINER) 2>/dev/null | grep -qx 'true'; then \
		echo "[minio] Container $(MINIO_CONTAINER) is already running."; \
	else \
		docker rm -f $(MINIO_CONTAINER) >/dev/null 2>&1 || true; \
		mkdir -p $(MINIO_DATA_DIR); \
		docker run -d \
			--name $(MINIO_CONTAINER) \
			--restart unless-stopped \
			-p $(MINIO_PORT):9000 \
			-p $(MINIO_CONSOLE_PORT):9001 \
			-e MINIO_ROOT_USER=$(MINIO_ROOT_USER) \
			-e MINIO_ROOT_PASSWORD=$(MINIO_ROOT_PASSWORD) \
			-e MINIO_ACCESS_KEY=$(MINIO_ROOT_USER) \
			-e MINIO_SECRET_KEY=$(MINIO_ROOT_PASSWORD) \
			-e MINIO_BUCKET=$(MINIO_BUCKET) \
			-v $(MINIO_DATA_DIR):/data \
			-v $(HOST_DATA_DIR):/mnt/data:ro \
			$(MINIO_IMAGE); \
		echo "[minio] Started $(MINIO_CONTAINER)."; \
	fi

wait-minio:
	@echo "[minio] Waiting for ingestion completion in $(MINIO_CONTAINER)..."
	@for i in $$(seq 1 120); do \
		RUNNING=$$(docker inspect -f '{{.State.Running}}' $(MINIO_CONTAINER) 2>/dev/null || echo 'missing'); \
		if [ "$$RUNNING" != "true" ]; then \
			echo "[minio] ERROR: $(MINIO_CONTAINER) is not running (state=$$RUNNING)." >&2; \
			docker logs --tail 80 $(MINIO_CONTAINER) >&2 || true; \
			exit 1; \
		fi; \
		if docker logs $(MINIO_CONTAINER) 2>&1 | grep -q "Ingestion complete"; then \
			echo "[minio] Ingestion log detected; verifying required objects..."; \
			docker exec $(MINIO_CONTAINER) python3 -c "\
import os; \
from minio import Minio; \
c = Minio('127.0.0.1:9000', access_key=os.environ['MINIO_ROOT_USER'], secret_key=os.environ['MINIO_ROOT_PASSWORD'], secure=False); \
b = os.environ.get('MINIO_BUCKET', '$(MINIO_BUCKET)'); \
keys = [ \
  '$(MODEL_NAME)/$(MODEL_VERSION)/last.pt', \
  '$(MODEL_NAME)/$(MODEL_VERSION)/config.yaml', \
  '$(MODEL_NAME)/$(MODEL_VERSION)/metadata.json', \
  '$(TRACKER_NAME)/$(TRACKER_VERSION)/config.json', \
  '$(TRACKER_NAME)/$(TRACKER_VERSION)/metadata.json', \
]; \
[(_ := c.stat_object(b, k)) and (c.stat_object(b, k).size > 0 or (_ for _ in ()).throw(ValueError(f'Empty: {k}'))) for k in keys]; \
print('[minio] Verified all', len(keys), 'objects in bucket', b)" || exit 1; \
			exit 0; \
		fi; \
		sleep 1; \
	done; \
	echo "[minio] ERROR: Timed out waiting for ingestion in $(MINIO_CONTAINER)." >&2; \
	docker logs --tail 80 $(MINIO_CONTAINER) >&2 || true; \
	exit 1

run-test: build-test
	docker run --rm \
		--network host \
		-e MINIO_ENDPOINT=127.0.0.1:$(MINIO_PORT) \
		-e MINIO_ACCESS_KEY=$(MINIO_ROOT_USER) \
		-e MINIO_SECRET_KEY=$(MINIO_ROOT_PASSWORD) \
		-e MINIO_BUCKET=$(MINIO_BUCKET) \
		-e MODEL_NAME=$(MODEL_NAME) \
		-e MODEL_VERSION=$(MODEL_VERSION) \
		-e TRACKER_NAME=$(TRACKER_NAME) \
		-e TRACKER_VERSION=$(TRACKER_VERSION) \
		$(TEST_IMAGE)

update-model:
	@if [ -z "$$(docker images -q $(TEST_IMAGE))" ]; then \
		$(MAKE) build-test; \
	fi
	docker run --rm \
		--network host \
		-e MINIO_ENDPOINT=127.0.0.1:$(MINIO_PORT) \
		-e MINIO_ACCESS_KEY=$(MINIO_ROOT_USER) \
		-e MINIO_SECRET_KEY=$(MINIO_ROOT_PASSWORD) \
		-e MINIO_BUCKET=$(MINIO_BUCKET) \
		$(TEST_IMAGE) python /app/update_model.py

clean-minio:
	docker rm -f $(MINIO_CONTAINER) >/dev/null 2>&1 || true

clean-all: clean-minio
	docker rmi -f $(TEST_IMAGE) $(MINIO_IMAGE) >/dev/null 2>&1 || true