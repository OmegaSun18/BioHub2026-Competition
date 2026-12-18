"""Stage 1 variable-window detection wrapper for temporal_diff+erode@small.

Fetches last.pt/config.yaml/metadata.json from MinIO, validates checkpoint/config/scale parity,
reads only unique frames inside a window's W+2 clamped indices, runs single-pass
temporal_diff+erode matching biohub/features/{builders,filters}.py sequentially per target frame
(flat peak RAM across W), samples unclipped float32 [raw, P, dog, erode] features for tracker v4,
writes per-frame Parquet shards atomically, and returns per-phase timings (io_read_s, infer_s,
io_write_s).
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
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _download_and_verify(client: Minio, bucket: str, key: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}.{time.time_ns()}")
    stat = client.stat_object(bucket, key)
    if stat.size <= 0:
        raise ValueError(f"MinIO object is empty (0 bytes): s3://{bucket}/{key}")
    try:
        client.fget_object(bucket, key, str(tmp))
        actual_size = tmp.stat().st_size
        if actual_size != stat.size:
            raise RuntimeError(
                f"Downloaded size mismatch for s3://{bucket}/{key}: expected={stat.size}, actual={actual_size}"
            )
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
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
    elif (
        isinstance(a, (int, float))
        and isinstance(b, (int, float))
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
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
            f"Voxel scale mismatch for {zarr_path}: zarr={scale_zyx.tolist()} vs "
            f"biohub.constants.SCALE={expected.tolist()}"
        )
    return scale_zyx


def _compute_window_scale(unique_raw: dict[int, np.ndarray]) -> tuple[float, float]:
    """Compute (lo, span) from unique frames inside the request's W+2 window."""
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
    """Parse biohub.infer.centroid_peaks output: (coords [N, 3], scores [N]) tuple."""
    if not (isinstance(peaks, tuple) and len(peaks) == 2):
        raise ValueError(
            f"Unexpected centroid_peaks return type {type(peaks).__name__}; "
            f"expected 2-tuple (coords [N, 3], scores [N])."
        )
    coords_raw, scores_raw = peaks
    coords_arr = np.asarray(coords_raw)
    scores_arr = np.asarray(scores_raw, dtype=np.float64)
    if coords_arr.size == 0 and scores_arr.size == 0:
        return np.zeros((0, 3), dtype=np.int64), np.zeros((0,), dtype=np.float64)
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 3:
        raise ValueError(f"Expected peak coords shape (N, 3), got {coords_arr.shape}")
    if scores_arr.ndim != 1 or scores_arr.shape[0] != coords_arr.shape[0]:
        raise ValueError(
            f"Expected peak scores shape ({coords_arr.shape[0]},), got {scores_arr.shape}"
        )
    return np.rint(coords_arr).astype(np.int64), scores_arr


class UNetTemporalDiffErodeDetector:
    def __init__(self) -> None:
        torch_threads = int(os.environ.get("TORCH_NUM_THREADS", "1"))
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

        ck = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        if "cfg" not in ck or "features" not in ck["cfg"]:
            raise KeyError(f"Checkpoint {weights_path} missing ck['cfg']['features']")
        _assert_cfg_equal(self.yaml_cfg["features"], ck["cfg"]["features"], "features")
        del ck

        self.model, self.cfg, self.builder = load_checkpoint(str(weights_path), device="cpu")
        self.model.eval()
        self.fc = self.builder.fc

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
            f"| threads={torch_threads} interop={torch_interop} "
            f"| floor={self.eval_floor} nms={self.eval_nms} dup_um={self.eval_dup_um} "
            f"| dog_um={self.fc.dog_um} dog_gain={self.fc.dog_gain} erode_um={self.fc.erode_um} "
            f"| SCALE={self.scale_zyx.tolist()}",
            flush=True,
        )

    def _detect_one(self, req: dict[str, Any]) -> dict[str, Any]:
        run_id = req["run_id"]
        video_id = req["video_id"]
        zarr_path = req["zarr_path"]
        window_id = int(req["window_id"])
        t_start = int(req["t_start"])
        t_end = int(req["t_end"])
        total_frames = int(req["total_frames"])
        frame_indices = [int(i) for i in req["frame_indices"]]

        if window_id < 0:
            raise ValueError(f"window_id must be >= 0, got {window_id}")
        if total_frames <= 0:
            raise ValueError(f"total_frames must be > 0, got {total_frames}")
        if not (0 <= t_start <= t_end < total_frames):
            raise ValueError(
                f"Invalid target window [{t_start}, {t_end}] for total_frames={total_frames}"
            )

        expected_targets = list(range(t_start, t_end + 1))
        expected_indices = [max(0, t_start - 1)] + expected_targets + [min(total_frames - 1, t_end + 1)]
        if frame_indices != expected_indices:
            raise ValueError(
                f"Invalid frame_indices for window [{t_start}, {t_end}] (T={total_frames}): "
                f"expected {expected_indices}, got {frame_indices}"
            )

        # --- Phase 1: Zarr read + dup detection + window normalization ---
        t_read0 = time.perf_counter()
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

        unique_raw: dict[int, np.ndarray] = {}
        for idx in sorted(set(frame_indices)):
            vol = np.asarray(arr[idx])
            if vol.ndim != 3:
                raise ValueError(
                    f"Expected 3D frame (Z, Y, X) for {zarr_path}[{idx}], got shape {vol.shape}"
                )
            unique_raw[idx] = vol

        dup_flags: dict[int, bool] = {
            t: (False if t == 0 else bool(np.array_equal(unique_raw[max(0, t - 1)], unique_raw[t])))
            for t in expected_targets
        }

        sc = _compute_window_scale(unique_raw)
        normed: dict[int, np.ndarray] = {
            idx: np.asarray(norm_raw(raw_vol, sc), dtype=np.float32)
            for idx, raw_vol in unique_raw.items()
        }
        del unique_raw
        io_read_s = time.perf_counter() - t_read0

        run_dir = self.output_root / run_id
        shards: list[dict[str, Any]] = []
        infer_s = 0.0
        io_write_s = 0.0

        # Sequential per-target-frame loop keeps peak RAM flat across W
        for t in expected_targets:
            i_prev = max(0, t - 1)
            i_cur = t
            i_next = min(total_frames - 1, t + 1)
            dup_frame = dup_flags[t]

            # --- Phase 2: feature build + U-Net + peaks + dog_t ---
            t_inf0 = time.perf_counter()
            Z, Y, X = normed[i_cur].shape
            stack_np = np.stack([normed[i_prev], normed[i_cur], normed[i_next]], axis=0)[None]
            stack = torch.from_numpy(stack_np).to(dtype=torch.float32)
            del stack_np

            R = stack[:, 1:2].clone()
            P = self.builder.p(stack)
            E = erode_t(P, self.fc.erode_um)
            x = torch.cat([R, R - stack[:, 0:1], stack[:, 2:3] - R, P, E.to(P.dtype)], dim=1).float()
            del stack
            assert x.shape[1] == 5, f"Expected 5 input channels, got {x.shape[1]}"

            with torch.inference_mode():
                heat = torch.sigmoid(self.model(x))[0, 0].float()
            del x

            peaks = centroid_peaks(heat, self.eval_floor, self.eval_nms, self.eval_dup_um)
            del heat
            coords, scores = _parse_peaks(peaks)
            n = int(coords.shape[0])

            raw_vals = p_vals = dog_vals = erode_vals = None
            z_i = y_i = x_i = None
            if n > 0:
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

                D = dog_t(P, self.fc.dog_um, self.fc.dog_gain)
                raw_vals = R[0, 0].numpy()[z_i, y_i, x_i].astype(np.float32, copy=False)
                p_vals = P[0, 0].numpy()[z_i, y_i, x_i].astype(np.float32, copy=False)
                dog_vals = D[0, 0].numpy()[z_i, y_i, x_i].astype(np.float32, copy=False)
                erode_vals = E[0, 0].numpy()[z_i, y_i, x_i].astype(np.float32, copy=False)
                del D

                if not (
                    np.all(np.isfinite(raw_vals))
                    and np.all(np.isfinite(p_vals))
                    and np.all(np.isfinite(dog_vals))
                    and np.all(np.isfinite(erode_vals))
                ):
                    raise ValueError(
                        f"Non-finite appearance features extracted for {video_id} t={t}"
                    )
            del R, P, E
            infer_s += time.perf_counter() - t_inf0

            # --- Phase 3: DataFrame construction + atomic Parquet writes ---
            t_wr0 = time.perf_counter()
            if n == 0:
                det_df = _empty_det_df()
                feat_df = _empty_feat_df()
            else:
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

            det_shard = run_dir / "detections" / video_id / f"frame_{t:04d}.parquet"
            feat_shard = run_dir / "features" / video_id / f"frame_{t:04d}.parquet"
            _atomic_write_parquet(det_df, det_shard)
            _atomic_write_parquet(feat_df, feat_shard)
            del det_df, feat_df
            io_write_s += time.perf_counter() - t_wr0

            if i_prev < t:
                normed.pop(i_prev, None)

            shards.append({
                "t": t,
                "det_shard_path": str(det_shard),
                "feat_shard_path": str(feat_shard),
                "num_detections": n,
                "dup_frame": dup_frame,
            })

        normed.clear()
        return {
            "run_id": run_id,
            "video_id": video_id,
            "window_id": window_id,
            "t_start": t_start,
            "t_end": t_end,
            "total_frames": total_frames,
            "shards": shards,
            "io_read_s": float(io_read_s),
            "infer_s": float(infer_s),
            "io_write_s": float(io_write_s),
        }

    def predict_batch(self, inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self._detect_one(req) for req in inputs]


def load_model() -> UNetTemporalDiffErodeDetector:
    return UNetTemporalDiffErodeDetector()