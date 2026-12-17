"""Update metadata.json fields for registered models (placeholder entry disabled)."""
from __future__ import annotations

import io
import json
import os
import sys

from minio import Minio

UPDATES = [
    # Uncomment and fill in verified metrics before running `make update-model`:
    # {
    #     "name": "temporal_diff+erode",
    #     "version": "small",
    #     "offline_accuracy": None,  # fill with verified offline score
    # },
    # Previous placeholder disabled:
    # {
    #     "name": "temporal_diff+dog",
    #     "version": "large-6000",
    #     "offline_accuracy": 0.894,
    # },
]


def main() -> None:
    if not UPDATES:
        print(
            "[update_model] ERROR: UPDATES is empty. Uncomment an entry with real values before running.",
            file=sys.stderr,
        )
        sys.exit(1)

    endpoint = os.environ.get("MINIO_ENDPOINT", "127.0.0.1:9000")
    access_key = os.environ.get("MINIO_ACCESS_KEY", "minioadmin")
    secret_key = os.environ.get("MINIO_SECRET_KEY", "minioadmin")
    bucket = os.environ.get("MINIO_BUCKET", "model-registry")

    client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=False)
    for entry in UPDATES:
        key = f"{entry['name']}/{entry['version']}/metadata.json"
        resp = client.get_object(bucket, key)
        try:
            meta = json.loads(resp.read().decode("utf-8"))
        finally:
            resp.close()
            resp.release_conn()

        for k, v in entry.items():
            if k not in ("name", "version"):
                meta[k] = v

        raw = (json.dumps(meta, indent=2) + "\n").encode("utf-8")
        client.put_object(
            bucket,
            key,
            io.BytesIO(raw),
            length=len(raw),
            content_type="application/json",
        )
        print(f"[update_model] Updated s3://{bucket}/{key} -> {meta}")


if __name__ == "__main__":
    main()