"""Stage 1 detection wrapper for temporal_diff+erode@small.

Fetches last.pt/config.yaml/metadata.json from MinIO, validates checkpoint/config/scale parity,
runs single-pass temporal_diff+erode matching biohub/features/{builders,filters}.py (zero redundant
p_pipeline or erode_t passes), picks peaks, samples unclipped float32 [raw, P, dog, erode] features
for tracker v4, and writes both per-frame Parquet shards atomically.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
import zarr
from minio import Minio

from biohub.constants import SCALE
from biohub.data.norm import norm_raw
from biohub.features.filters import dog_t, erode_t
from biohub.infer import centroid_peaks, load_checkpoint

DET_COLUMNS = ["t", "z", "y", "x", "z_um", "y_um", "x_um", "score", "dup_frame"]
FEAT_COLUMNS = ["raw", "P", "dog", "erode"]


def _atomic_write_parquet(df: pd.DataFrame, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dst)


def _download_and_verify(client: Minio, bucket: str, key: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    stat = client.stat_object(bucket, key)
    if stat.size <= 0:
        raise ValueError(f"MinIO object is empty (0 bytes): s3://{bucket}/{key}")
    client.fget_object(bucket, key, str(tmp))
    actual_size = tmp.stat().st_size
    if actual_size != stat.size:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded size mismatch for s3://{bucket}/{key}: expected={stat.size}, actual={actual_size}"
        )
    os.replace(tmp, dst)
    return dst


def _connect_minio(endpoint: str, access_key: str, secret_key: str, secure: bool) -> Minio:
    client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure)
    last_err: Exception | None = None
    for attempt in range(1, 16):
        try:
            client.list_buckets()
            return client
        except Exception as exc:
            last_err = exc
            print(f"[detect_unet] Waiting for MinIO ({attempt}/15): {exc}", flush=True)
            time.sleep(1)
    raise RuntimeError(f"Failed to connect to MinIO at {endpoint}: {last_err}")


def _canonicalize(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: _canonicalize(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_canonicalize(v) for v in val]
    return val


def _assert_cfg_equal(a: Any, b: Any, path: str) -> None:
    a, b = _canonicalize(a), _canonicalize(b)
    if isinstance(a, dict) and isinstance(b, dict):
        a_keys, b_keys = set(a.keys()), set(b.keys())
        if a_keys != b_keys:
            raise AssertionError(
                f"Config mismatch at '{path}': yaml keys={sorted(a_keys)}, ckpt keys={sorted(b_keys)}"
            )
        for k in sorted(a_keys):
            _assert_cfg_equal(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise AssertionError(f"Config length mismatch at '{path}': yaml={a}, ckpt={b}")
        for i, (av, bv) in enumerate(zip(a, b)):
            _assert_cfg_equal(av, bv, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if not math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9):
            raise AssertionError(f"Config numeric mismatch at '{path}': yaml={a}, ckpt={b}")
    elif a != b:
        raise AssertionError(f"Config mismatch at '{path}': yaml={a!r}, ckpt={b!r}")


def _read_and_validate_zarr_scale(zarr_path: str) -> np.ndarray:
    """Validate .zarr multiscales voxel spacing against biohub.constants.SCALE."""
    group = zarr.open_group(zarr_path, mode="r")
    attrs = dict(group.attrs)
    multiscales = attrs.get("multiscales")
    if not multiscales or not isinstance(multiscales, list):
        raise ValueError(f"Missing 'multiscales' metadata in {zarr_path}")

    datasets = multiscales[0].get("datasets", [])
    if not datasets:
        raise ValueError(f"Missing 'datasets' entry in multiscales metadata of {zarr_path}")

    transforms = datasets[0].get("coordinateTransformations", [])
    scale_vals = None
    for tr in transforms:
        if tr.get("type") == "scale" and "scale" in tr:
            scale_vals = tr["scale"]
            break
    if scale_vals is None or len(scale_vals) < 3:
        raise ValueError(f"Missing spatial 'scale' coordinateTransformation in {zarr_path}")

    scale_zyx = np.asarray(scale_vals[-3:], dtype=np.float32)
    expected = np.asarray(SCALE, dtype=np.float32)
    if not np.allclose(scale_zyx, expected, rtol=1e-4, atol=1e-5):
        raise ValueError(
            f"Voxel scale mismatch for {zarr_path}: zarr={scale_zyx.tolist()} vs biohub.constants.SCALE={expected.tolist()}"
        )
    return scale_zyx


def _compute_window_scale(unique_raw: dict[int, np.ndarray]) -> tuple[float, float]:
    """Compute (lo, span) from unique frames in the 3-frame request window."""
    samples = [arr[::2, ::4, ::4].ravel() for _, arr in sorted(unique_raw.items())]
    cat = np.concatenate(samples).astype(np.float32, copy=False)
    lo, hi = np.percentile(cat, [0.1, 99.9])
    span = float(hi - lo)
    if not np.isfinite(lo) or not np.isfinite(span) or span <= 0.0:
        span = 1.0
    return float(lo), float(span)


def _empty_det_df() -> pd.DataFrame:
    return pd.DataFrame({
        "t": pd.Series(dtype="int64"),
        "z": pd.Series(dtype="int64"),
        "y": pd.Series(dtype="int64"),
        "x": pd.Series(dtype="int64"),
        "z_um": pd.Series(dtype="float64"),
        "y_um": pd.Series(dtype="float64"),
        "x_um": pd.Series(dtype="float64"),
        "score": pd.Series(dtype="float64"),
        "dup_frame": pd.Series(dtype="bool"),
    })


def _empty_feat_df() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="float32") for c in FEAT_COLUMNS})


def _parse_peaks(peaks: Any) -> tuple[np.ndarray, np.ndarray]:
    """Parse centroid_peaks output (voxel_idx [N, 3], scores [N]) into (int64, float64)."""
    if not isinstance(peaks, tuple) or len(peaks) != 2:
        raise ValueError(
            f"Expected centroid_peaks to return a 2-tuple (coords, scores), got {type(peaks).__name__}."
        )
    raw_coords, raw_scores = peaks
    coords_arr = np.asarray(raw_coords)
    scores_arr = np.asarray(raw_scores)
    if coords_arr.size == 0 and scores_arr.size == 0:
        return np.zeros((0, 3), dtype=np.int64), np.zeros((0,), dtype=np.float64)
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 3:
        raise ValueError(
            f"Unexpected centroid_peaks coords shape {coords_arr.shape}; expected (N, 3)."
        )
    if scores_arr.ndim != 1 or scores_arr.shape[0] != coords_arr.shape[0]:
        raise ValueError(
            f"Unexpected centroid_peaks scores shape {scores_arr.shape} for {coords_arr.shape[0]} coords; expected (N,)."
        )
    coords = np.rint(coords_arr).astype(np.int64)
    scores = scores_arr.astype(np.float64)
    return coords, scores


class UNetTemporalDiffErodeDetector:
    def __init__(self) -> None:
        torch_threads = int(os.environ.get("TORCH_NUM_THREADS", "6"))
        torch_interop = int(os.environ.get("TORCH_INTEROP_THREADS", "1"))
        torch.set_num_threads(torch_threads)
        try:
            torch.set_num_interop_threads(torch_interop)
        except RuntimeError:
            pass

        self.output_root = Path(os.environ.get("OUTPUT_ROOT", "/mnt/data/pipeline_outputs"))
        cache_dir = Path(os.environ.get("MODEL_CACHE_DIR", "/tmp/models"))
        model_name = os.environ.get("MODEL_NAME", "temporal_diff+erode")
        model_version = os.environ.get("MODEL_VERSION", "small")
        endpoint = os.environ.get("MINIO_ENDPOINT", "172.17.0.1:9000")
        bucket = os.environ.get("MINIO_BUCKET", "model-registry")
        secure = os.environ.get("MINIO_SECURE", "false").lower() in ("1", "true", "yes")
        access_key = os.environ["MINIO_ACCESS_KEY"]
        secret_key = os.environ["MINIO_SECRET_KEY"]

        prefix = f"{model_name}/{model_version}"
        local_dir = cache_dir / model_name / model_version
        client = _connect_minio(endpoint, access_key, secret_key, secure)

        weights_path = _download_and_verify(client, bucket, f"{prefix}/last.pt", local_dir / "last.pt")
        config_path = _download_and_verify(client, bucket, f"{prefix}/config.yaml", local_dir / "config.yaml")
        meta_path = _download_and_verify(client, bucket, f"{prefix}/metadata.json", local_dir / "metadata.json")

        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.yaml_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(self.yaml_cfg, dict):
            raise ValueError(f"Invalid YAML config at {config_path}")

        # Verify config.yaml features section matches ck["cfg"]["features"] inside last.pt
        ck = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        if "cfg" not in ck or "features" not in ck["cfg"]:
            raise KeyError(f"Checkpoint {weights_path} missing ck['cfg']['features']")
        _assert_cfg_equal(self.yaml_cfg["features"], ck["cfg"]["features"], "features")
        del ck

        # load_checkpoint returns (model, cfg, builder)
        loaded = load_checkpoint(str(weights_path), device="cpu")
        self.model, self.cfg, self.builder = loaded[0], loaded[1], loaded[2]
        self.model.eval()
        self.fc = self.cfg.features

        # Locked architecture / feature-contract assertions for temporal_diff+erode@small
        assert self.fc.kind == "temporal_diff", f"Expected kind='temporal_diff', got {self.fc.kind!r}"
        assert list(self.fc.extras) == ["erode"], f"Expected extras=['erode'], got {list(self.fc.extras)!r}"
        assert self.builder.before == 1 and self.builder.after == 1, (
            f"Expected before=1, after=1, got ({self.builder.before}, {self.builder.after})"
        )
        assert self.builder.out_ch == 5, f"Expected out_ch=5, got {self.builder.out_ch}"

        eval_cfg = self.yaml_cfg.get("eval")
        if not isinstance(eval_cfg, dict):
            raise KeyError("config.yaml missing required 'eval' section")
        for req_key in ("floor", "nms", "dup_um"):
            if req_key not in eval_cfg:
                raise KeyError(f"config.yaml missing required eval.{req_key}")

        self.eval_floor = float(eval_cfg["floor"])
        self.eval_nms = tuple(int(v) for v in eval_cfg["nms"])
        self.eval_dup_um = float(eval_cfg["dup_um"])
        self.scale_zyx = np.asarray(SCALE, dtype=np.float64)
        self._validated_zarrs: set[str] = set()

        print(
            f"[detect_unet] Ready: {prefix} | out_ch={self.builder.out_ch} "
            f"| floor={self.eval_floor} nms={self.eval_nms} dup_um={self.eval_dup_um} "
            f"| dog_um={self.fc.dog_um} dog_gain={self.fc.dog_gain} erode_um={self.fc.erode_um} "
            f"| SCALE={self.scale_zyx.tolist()}",
            flush=True,
        )

    def _detect_one(self, req: dict[str, Any]) -> dict[str, Any]:
        run_id = req["run_id"]
        video_id = req["video_id"]
        zarr_path = req["zarr_path"]
        t = int(req["t"])
        total_frames = int(req["total_frames"])
        frame_indices = [int(i) for i in req["frame_indices"]]

        if len(frame_indices) != 3:
            raise ValueError(f"Expected 3 frame_indices, got {frame_indices}")
        if frame_indices[1] != t:
            raise ValueError(f"Center frame index {frame_indices[1]} != t ({t})")
        for idx in frame_indices:
            if not (0 <= idx < total_frames):
                raise ValueError(f"frame_index {idx} out of bounds for total_frames={total_frames}")

        if zarr_path not in self._validated_zarrs:
            _read_and_validate_zarr_scale(zarr_path)
            self._validated_zarrs.add(zarr_path)

        store = zarr.open(zarr_path, mode="r")
        if "0" not in store:
            raise KeyError(f"Zarr store {zarr_path} missing resolution array '0'")
        arr = store["0"]
        if int(arr.shape[0]) != total_frames:
            raise ValueError(
                f"Zarr frame count mismatch for {zarr_path}: arr.shape[0]={arr.shape[0]} vs total_frames={total_frames}"
            )

        # Read only unique frames inside the 3-frame window
        unique_raw: dict[int, np.ndarray] = {}
        for idx in sorted(set(frame_indices)):
            vol = np.asarray(arr[idx])
            if vol.ndim != 3:
                raise ValueError(f"Expected 3D frame (Z, Y, X) for {zarr_path}[{idx}], got shape {vol.shape}")
            unique_raw[idx] = vol

        i_prev, i_cur = frame_indices[0], frame_indices[1]
        dup_frame = False if t == 0 else bool(np.array_equal(unique_raw[i_prev], unique_raw[i_cur]))

        sc = _compute_window_scale(unique_raw)
        # VERIFY against your local biohub/data/norm.py: confirm norm_raw(frame, sc) signature & clipping
        normed: dict[int, np.ndarray] = {
            idx: np.asarray(norm_raw(raw_vol, sc), dtype=np.float32)
            for idx, raw_vol in unique_raw.items()
        }
        del unique_raw

        Z, Y, X = normed[i_cur].shape
        stack_np = np.stack([normed[idx] for idx in frame_indices], axis=0)[None]  # (1, 3, Z, Y, X)
        del normed
        stack = torch.from_numpy(stack_np).to(dtype=torch.float32)

        # Single-pass temporal_diff+erode computation (bit-for-bit match to WithExtras(TemporalDiff, ["erode"]))
        R = stack[:, 1:2].clone()
        P = self.builder.p(stack)
        E = erode_t(P, self.fc.erode_um)
        x = torch.cat([R, R - stack[:, 0:1], stack[:, 2:3] - R, P, E.to(P.dtype)], dim=1).float()
        del stack
        assert x.shape[1] == 5, f"Expected 5 input channels, got {x.shape[1]}"

        with torch.inference_mode():
            heat = torch.sigmoid(self.model(x))[0, 0].float().cpu()
        del x

        peaks = centroid_peaks(heat, self.eval_floor, self.eval_nms, self.eval_dup_um)
        del heat
        coords, scores = _parse_peaks(peaks)
        n = int(coords.shape[0])

        if n == 0:
            det_df = _empty_det_df()
            feat_df = _empty_feat_df()
        else:
            z_i, y_i, x_i = coords[:, 0], coords[:, 1], coords[:, 2]
            if not (
                np.all((z_i >= 0) & (z_i < Z))
                and np.all((y_i >= 0) & (y_i < Y))
                and np.all((x_i >= 0) & (x_i < X))
            ):
                raise ValueError(
                    f"Peak coordinates out of bounds for {video_id} t={t} shape={(Z, Y, X)}"
                )
            if not np.all(np.isfinite(scores)):
                raise ValueError(f"Non-finite detection scores for {video_id} t={t}")

            # Run dog_t ONLY when len(peaks) > 0 (required by tracker v4 even though detector uses [erode])
            D = dog_t(P, self.fc.dog_um, self.fc.dog_gain)

            r_np = R[0, 0].numpy()
            p_np = P[0, 0].numpy()
            d_np = D[0, 0].numpy()
            e_np = E[0, 0].numpy()

            raw_vals = r_np[z_i, y_i, x_i].astype(np.float32, copy=False)
            p_vals = p_np[z_i, y_i, x_i].astype(np.float32, copy=False)
            dog_vals = d_np[z_i, y_i, x_i].astype(np.float32, copy=False)
            erode_vals = e_np[z_i, y_i, x_i].astype(np.float32, copy=False)
            del D

            if not (
                np.all(np.isfinite(raw_vals))
                and np.all(np.isfinite(p_vals))
                and np.all(np.isfinite(dog_vals))
                and np.all(np.isfinite(erode_vals))
            ):
                raise ValueError(f"Non-finite appearance features extracted for {video_id} t={t}")

            det_df = pd.DataFrame({
                "t": np.full(n, t, dtype=np.int64),
                "z": z_i.astype(np.int64),
                "y": y_i.astype(np.int64),
                "x": x_i.astype(np.int64),
                "z_um": z_i.astype(np.float64) * self.scale_zyx[0],
                "y_um": y_i.astype(np.float64) * self.scale_zyx[1],
                "x_um": x_i.astype(np.float64) * self.scale_zyx[2],
                "score": scores.astype(np.float64),
                "dup_frame": np.full(n, dup_frame, dtype=bool),
            })[DET_COLUMNS]

            # Unclipped float32 so graphio.py performs exact np.log(np.clip(x, 0, None) + 1e-3)
            feat_df = pd.DataFrame({
                "raw": raw_vals,
                "P": p_vals,
                "dog": dog_vals,
                "erode": erode_vals,
            })[FEAT_COLUMNS]

        del R, P, E

        run_dir = self.output_root / run_id
        det_shard = run_dir / "detections" / video_id / f"frame_{t:04d}.parquet"
        feat_shard = run_dir / "features" / video_id / f"frame_{t:04d}.parquet"
        _atomic_write_parquet(det_df, det_shard)
        _atomic_write_parquet(feat_df, feat_shard)

        return {
            "run_id": run_id,
            "video_id": video_id,
            "t": t,
            "total_frames": total_frames,
            "det_shard_path": str(det_shard),
            "feat_shard_path": str(feat_shard),
            "num_detections": n,
            "dup_frame": dup_frame,
        }

    def predict_batch(self, inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self._detect_one(req) for req in inputs]


def load_model() -> UNetTemporalDiffErodeDetector:
    return UNetTemporalDiffErodeDetector()