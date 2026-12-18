"""Ingest temporal_diff+erode@small and tracker/v4 config into MinIO (fail-loud)."""
from __future__ import annotations

import io
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from minio import Minio

MODEL_RUN_DIRS = [
    "/mnt/data/biohub_working/split_dataset/biohub_runs/grid/temporal_diff+erode@small",
    # Other variants intentionally disabled for the focused temporal_diff+erode@small + v4 pipeline:
    # "/mnt/data/biohub_working/split_dataset/biohub_runs/grid/temporal_diff+dog@small",
    # "/mnt/data/biohub_working/split_dataset/biohub_runs/grid/temporal_stack+erode@small",
    # "/mnt/data/biohub_working/split_dataset/biohub_runs/grid/raw_only+dog+edge+erode@small",
]

TRACKER_CONFIG_PATH = Path(os.environ.get("TRACKER_V4_CONFIG_PATH", "/app/tracker_v4_config.json"))


def _require_nonempty_file(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact not found: {path}")
    try:
        size = path.stat().st_size
    except PermissionError as exc:
        raise PermissionError(
            f"Artifact unreadable by UID {os.getuid()}: {path}. "
            "Run chmod a+rX on the run directory."
        ) from exc
    if size <= 0:
        raise ValueError(f"Required artifact is empty (0 bytes): {path}")
    # Verify read access explicitly
    with path.open("rb") as f:
        f.read(1)
    return size


def _upload_and_verify_file(client: Minio, bucket: str, object_key: str, local_path: Path) -> int:
    expected_size = _require_nonempty_file(local_path)
    client.fput_object(bucket, object_key, str(local_path))
    stat = client.stat_object(bucket, object_key)
    if stat.size != expected_size:
        raise RuntimeError(
            f"Upload size mismatch for s3://{bucket}/{object_key}: "
            f"local={expected_size}, remote={stat.size}"
        )
    print(f"[load_models] Uploaded & verified {object_key} ({expected_size} bytes)", flush=True)
    return expected_size


def _upload_and_verify_json(client: Minio, bucket: str, object_key: str, payload: dict) -> int:
    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    client.put_object(
        bucket,
        object_key,
        io.BytesIO(raw),
        length=len(raw),
        content_type="application/json",
    )
    stat = client.stat_object(bucket, object_key)
    if stat.size != len(raw):
        raise RuntimeError(
            f"JSON upload size mismatch for s3://{bucket}/{object_key}: "
            f"local={len(raw)}, remote={stat.size}"
        )
    print(f"[load_models] Uploaded & verified {object_key} ({len(raw)} bytes)", flush=True)
    return len(raw)


def _connect(endpoint: str, access_key: str, secret_key: str, secure: bool) -> Minio:
    client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure)
    last_err: Exception | None = None
    for attempt in range(1, 31):
        try:
            client.list_buckets()
            return client
        except Exception as exc:
            last_err = exc
            print(f"[load_models] Waiting for MinIO ({attempt}/30): {exc}", flush=True)
            time.sleep(1)
    raise RuntimeError(f"Could not connect to MinIO at {endpoint}: {last_err}")


def main() -> None:
    endpoint = os.environ.get("MINIO_ENDPOINT", "127.0.0.1:9000")
    access_key = os.environ.get("MINIO_ACCESS_KEY") or os.environ.get("MINIO_ROOT_USER", "minioadmin")
    secret_key = os.environ.get("MINIO_SECRET_KEY") or os.environ.get("MINIO_ROOT_PASSWORD", "minioadmin")
    bucket = os.environ.get("MINIO_BUCKET", "model-registry")
    secure = os.environ.get("MINIO_SECURE", "false").lower() in ("1", "true", "yes")

    if not MODEL_RUN_DIRS:
        raise ValueError("MODEL_RUN_DIRS is empty; at least one detector run dir is required.")

    client = _connect(endpoint, access_key, secret_key, secure)
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)
        print(f"[load_models] Created bucket '{bucket}'", flush=True)

    now_utc = datetime.now(timezone.utc).isoformat()

    # 1. Detector artifacts
    for run_dir_str in MODEL_RUN_DIRS:
        run_dir = Path(run_dir_str)
        if "@" not in run_dir.name:
            raise ValueError(f"Run directory must use '<name>@<version>' format: {run_dir}")
        model_name, version = run_dir.name.rsplit("@", 1)
        prefix = f"{model_name}/{version}"

        weights_path = run_dir / "ckpt" / "last.pt"
        config_path = run_dir / "config.yaml"

        weights_key = f"{prefix}/last.pt"
        config_key = f"{prefix}/config.yaml"
        meta_key = f"{prefix}/metadata.json"

        weights_size = _upload_and_verify_file(client, bucket, weights_key, weights_path)
        config_size = _upload_and_verify_file(client, bucket, config_key, config_path)

        metadata = {
            "name": model_name,
            "version": version,
            "size_on_disk": weights_size,
            "config_size_on_disk": config_size,
            "offline_accuracy": None,
            "weights_key": weights_key,
            "config_key": config_key,
            "run_dir": str(run_dir),
            "uploaded_at_utc": now_utc,
        }
        _upload_and_verify_json(client, bucket, meta_key, metadata)

    # 2. Tracker v4 config artifacts
    cfg_size = _require_nonempty_file(TRACKER_CONFIG_PATH)
    tracker_cfg = json.loads(TRACKER_CONFIG_PATH.read_text(encoding="utf-8"))
    trk_name = tracker_cfg["name"]
    trk_version = tracker_cfg["version"]
    trk_prefix = f"{trk_name}/{trk_version}"
    trk_cfg_key = f"{trk_prefix}/config.json"
    trk_meta_key = f"{trk_prefix}/metadata.json"

    _upload_and_verify_file(client, bucket, trk_cfg_key, TRACKER_CONFIG_PATH)
    trk_meta = {
        "name": trk_name,
        "version": trk_version,
        "variant": tracker_cfg["variant"],
        "feats": tracker_cfg["feats"],
        "thr": tracker_cfg["thr"],
        "c_div": tracker_cfg["c_div"],
        "c_birth": tracker_cfg["c_birth"],
        "c_death": tracker_cfg["c_death"],
        "w_app": tracker_cfg["w_app"],
        "size_on_disk": cfg_size,
        "config_key": trk_cfg_key,
        "uploaded_at_utc": now_utc,
    }
    _upload_and_verify_json(client, bucket, trk_meta_key, trk_meta)

    print("Ingestion complete", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[load_models] FATAL: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)