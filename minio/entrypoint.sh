#!/usr/bin/env bash
set -euo pipefail

MINIO_DATA_DIR="${MINIO_DATA_DIR:-/data}"
MINIO_PORT="${MINIO_PORT:-9000}"
MINIO_CONSOLE_PORT="${MINIO_CONSOLE_PORT:-9001}"
HEALTH_URL="http://127.0.0.1:${MINIO_PORT}/minio/health/live"

minio server "${MINIO_DATA_DIR}" \
  --address ":${MINIO_PORT}" \
  --console-address ":${MINIO_CONSOLE_PORT}" &
MINIO_PID=$!

cleanup() {
  if kill -0 "${MINIO_PID}" 2>/dev/null; then
    kill -TERM "${MINIO_PID}" 2>/dev/null || true
    wait "${MINIO_PID}" 2>/dev/null || true
  fi
}
trap cleanup TERM INT

echo "[entrypoint] Waiting for MinIO health at ${HEALTH_URL}..."
READY=0
for _ in $(seq 1 60); do
  if ! kill -0 "${MINIO_PID}" 2>/dev/null; then
    echo "[entrypoint] ERROR: MinIO process exited prematurely." >&2
    exit 1
  fi
  if python3 -c "import urllib.request; urllib.request.urlopen('${HEALTH_URL}', timeout=2).read()" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done

if [[ "${READY}" -ne 1 ]]; then
  echo "[entrypoint] ERROR: MinIO failed to become healthy within 60s." >&2
  cleanup
  exit 1
fi

echo "[entrypoint] Running model ingestion..."
if ! python3 /app/load_models.py; then
  echo "[entrypoint] ERROR: load_models.py failed; shutting down MinIO." >&2
  cleanup
  exit 1
fi

wait "${MINIO_PID}"