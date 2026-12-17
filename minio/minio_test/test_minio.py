"""Verify required detector and tracker artifacts exist and parse cleanly in MinIO."""
from __future__ import annotations

import json
import os
import sys

import yaml
from minio import Minio


def _read_bytes(client: Minio, bucket: str, key: str) -> bytes:
    resp = client.get_object(bucket, key)
    try:
        data = resp.read()
    finally:
        resp.close()
        resp.release_conn()
    if not data:
        raise ValueError(f"Object is empty: s3://{bucket}/{key}")
    return data


def main() -> None:
    endpoint = os.environ.get("MINIO_ENDPOINT", "127.0.0.1:9000")
    access_key = os.environ.get("MINIO_ACCESS_KEY", "minioadmin")
    secret_key = os.environ.get("MINIO_SECRET_KEY", "minioadmin")
    bucket = os.environ.get("MINIO_BUCKET", "model-registry")
    model_name = os.environ.get("MODEL_NAME", "temporal_diff+erode")
    model_version = os.environ.get("MODEL_VERSION", "small")
    tracker_name = os.environ.get("TRACKER_NAME", "tracker")
    tracker_version = os.environ.get("TRACKER_VERSION", "v4")

    client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=False)
    if not client.bucket_exists(bucket):
        raise RuntimeError(f"Bucket '{bucket}' does not exist at {endpoint}")

    det_prefix = f"{model_name}/{model_version}"
    w_stat = client.stat_object(bucket, f"{det_prefix}/last.pt")
    assert w_stat.size > 0, f"Empty weights object: {det_prefix}/last.pt"
    det_cfg = yaml.safe_load(_read_bytes(client, bucket, f"{det_prefix}/config.yaml"))
    det_meta = json.loads(_read_bytes(client, bucket, f"{det_prefix}/metadata.json"))
    assert det_meta["name"] == model_name and det_meta["version"] == model_version
    print(f"[test_minio] Detector OK: {det_prefix} weights={w_stat.size}B kind={det_cfg['features']['kind']}")

    trk_prefix = f"{tracker_name}/{tracker_version}"
    trk_cfg = json.loads(_read_bytes(client, bucket, f"{trk_prefix}/config.json"))
    trk_meta = json.loads(_read_bytes(client, bucket, f"{trk_prefix}/metadata.json"))
    assert trk_cfg["variant"] == "v4" and trk_cfg["feats"] == ["dog", "raw", "erode"]
    assert trk_meta["name"] == tracker_name and trk_meta["version"] == tracker_version
    print(f"[test_minio] Tracker OK: {trk_prefix} thr={trk_cfg['thr']} c_div={trk_cfg['c_div']} w_app={trk_cfg['w_app']}")

    print("[test_minio] ALL CHECKS PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[test_minio] FAILED: {exc}", file=sys.stderr)
        sys.exit(1)