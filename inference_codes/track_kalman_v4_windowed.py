"""Stage 2 localized-window tracking wrapper for tracker v4 (no ground-truth access).

Option 1 design: keeps the Track gRPC contract unchanged and loops over non-overlapping
windows [t_start, t_end] of length TRACK_WINDOW_SIZE inside a single Track RPC.
Fetches tracker/v4/{config.json,metadata.json} from MinIO, waits on the T-frame shard
barrier, merges full per-video Parquets + features/.complete for layout parity, runs
graphio.track_video independently per window (fresh Kalman state, zero cross-window edges),
remaps t_local -> global t and offsets node/edge IDs, writes tracks/<video_id>.geff
atomically, validates round-trip integrity, and saves per-window + total timing JSON.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import zarr
from minio import Minio

from tracker import graphio
from tracker.link import LinkConfig

DET_COLUMNS = ["t", "z", "y", "x", "z_um", "y_um", "x_um", "score", "dup_frame"]
FEAT_COLUMNS = ["raw", "P", "dog", "erode"]
REQUIRED_TRACKER_KEYS = (
    "name",
    "version",
    "variant",
    "feats",
    "thr",
    "c_div",
    "c_birth",
    "c_death",
    "w_app",
    "app_sigma",
    "app_cap",
    "sigma_m",
    "sigma_a",
    "sigma_v0",
    "sigma_div",
    "gate",
    "gate_div",
    "allow_division",
)


def _parse_track_window_size(raw: str) -> int | None:
    """Return positive int window size, or None for 'full' (single whole-video window)."""
    val = raw.strip().lower()
    if val in ("", "full"):
        return None
    try:
        w = int(val)
    except ValueError as exc:
        raise ValueError(
            f"TRACK_WINDOW_SIZE must be a positive integer or 'full', got {raw!r}"
        ) from exc
    if w < 1:
        raise ValueError(f"TRACK_WINDOW_SIZE must be >= 1 or 'full', got {w}")
    return w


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
            print(f"[track_kalman_v4_windowed] Waiting for MinIO ({attempt}/15): {exc}", flush=True)
            time.sleep(1)
    raise RuntimeError(f"Failed to connect to MinIO at {endpoint}: {last_err}")


def _atomic_write_parquet(df: pd.DataFrame, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dst)


def _atomic_write_json(payload: dict[str, Any], dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, dst)


def _atomic_replace_dir(tmp_dir: Path, dst_dir: Path) -> None:
    """Atomically swap a newly written .geff directory into place."""
    backup_dir: Path | None = None
    try:
        if dst_dir.exists():
            backup_dir = dst_dir.with_name(f"{dst_dir.name}.old.{os.getpid()}")
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            os.replace(dst_dir, backup_dir)
        os.replace(tmp_dir, dst_dir)
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not dst_dir.exists():
            os.replace(backup_dir, dst_dir)
        raise


def _verify_geff_roundtrip(geff_path: Path) -> tuple[int, int]:
    """Read back written .geff via Zarr and assert structural integrity (unique IDs, zero NaNs)."""
    g = zarr.open_group(str(geff_path), mode="r")
    node_ids = np.asarray(g["nodes/ids"])
    edge_ids = np.asarray(g["edges/ids"])
    n_nodes = int(node_ids.shape[0])
    n_edges = int(edge_ids.shape[0])

    if n_nodes > 0:
        if len(np.unique(node_ids)) != n_nodes:
            raise ValueError(f"GEFF contains duplicate node IDs in {geff_path}")
        for col in ("t", "z", "y", "x"):
            vals = np.asarray(g[f"nodes/props/{col}/values"])
            if len(vals) != n_nodes:
                raise ValueError(f"GEFF node property '{col}' length {len(vals)} != {n_nodes}")
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"GEFF node property '{col}' contains non-finite values")
    if n_edges > 0:
        if edge_ids.ndim != 2 or edge_ids.shape[1] != 2:
            raise ValueError(f"GEFF edges/ids has invalid shape {edge_ids.shape}")
        node_set = set(node_ids.tolist())
        for u, v in edge_ids.tolist():
            if u not in node_set or v not in node_set:
                raise ValueError(f"GEFF edge ({u} -> {v}) references missing node id")

    return n_nodes, n_edges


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


def _empty_nodes_df() -> pd.DataFrame:
    return pd.DataFrame({
        "id": pd.Series(dtype="int64"),
        "t": pd.Series(dtype="int64"),
        "z": pd.Series(dtype="float64"),
        "y": pd.Series(dtype="float64"),
        "x": pd.Series(dtype="float64"),
    })


class KalmanV4WindowedTracker:
    def __init__(self) -> None:
        self.output_root = Path(os.environ.get("OUTPUT_ROOT", "/mnt/data/pipeline_outputs"))
        self.barrier_timeout_s = float(os.environ.get("SHARD_BARRIER_TIMEOUT_S", "600"))
        self.track_window_size_raw = os.environ.get("TRACK_WINDOW_SIZE", "full").strip() or "full"
        self.track_window_size = _parse_track_window_size(self.track_window_size_raw)

        cache_dir = Path(os.environ.get("MODEL_CACHE_DIR", "/tmp/models"))
        model_name = os.environ.get("MODEL_NAME", "tracker")
        model_version = os.environ.get("MODEL_VERSION", "v4")
        endpoint = os.environ.get("MINIO_ENDPOINT", "172.17.0.1:9000")
        bucket = os.environ.get("MINIO_BUCKET", "model-registry")
        secure = os.environ.get("MINIO_SECURE", "false").lower() in ("1", "true", "yes")
        access_key = os.environ["MINIO_ACCESS_KEY"]
        secret_key = os.environ["MINIO_SECRET_KEY"]

        prefix = f"{model_name}/{model_version}"
        local_dir = cache_dir / model_name / model_version
        client = _connect_minio(endpoint, access_key, secret_key, secure)

        cfg_path = _download_and_verify(client, bucket, f"{prefix}/config.json", local_dir / "config.json")
        meta_path = _download_and_verify(client, bucket, f"{prefix}/metadata.json", local_dir / "metadata.json")

        self.cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))

        missing = [k for k in REQUIRED_TRACKER_KEYS if k not in self.cfg_dict]
        if missing:
            raise KeyError(f"tracker_v4 config.json missing required keys: {missing}")

        if self.cfg_dict["variant"] != "v4":
            raise ValueError(f"Expected variant='v4', got {self.cfg_dict['variant']!r}")
        if list(self.cfg_dict["feats"]) != ["dog", "raw", "erode"]:
            raise ValueError(f"Expected feats=['dog', 'raw', 'erode'], got {self.cfg_dict['feats']!r}")

        self.variant = str(self.cfg_dict["variant"])
        self.feats = list(self.cfg_dict["feats"])
        self.thr = float(self.cfg_dict["thr"])
        self.link_cfg = LinkConfig(
            c_div=float(self.cfg_dict["c_div"]),
            c_birth=float(self.cfg_dict["c_birth"]),
            c_death=float(self.cfg_dict["c_death"]),
            w_app=float(self.cfg_dict["w_app"]),
            app_sigma=float(self.cfg_dict["app_sigma"]),
            app_cap=float(self.cfg_dict["app_cap"]),
            sigma_m=tuple(float(v) for v in self.cfg_dict["sigma_m"]),
            sigma_a=float(self.cfg_dict["sigma_a"]),
            sigma_v0=float(self.cfg_dict["sigma_v0"]),
            sigma_div=float(self.cfg_dict["sigma_div"]),
            gate=float(self.cfg_dict["gate"]),
            gate_div=float(self.cfg_dict["gate_div"]),
            allow_division=bool(self.cfg_dict["allow_division"]),
        )

        print(
            f"[track_kalman_v4_windowed] Ready: {prefix} | track_window_size={self.track_window_size_raw} "
            f"| feats={self.feats} | thr={self.thr} "
            f"| c_div={self.link_cfg.c_div} c_birth={self.link_cfg.c_birth} "
            f"c_death={self.link_cfg.c_death} w_app={self.link_cfg.w_app} "
            f"| barrier_timeout_s={self.barrier_timeout_s}",
            flush=True,
        )

    def _wait_and_merge_shards(
        self,
        det_shard_dir: Path,
        feat_shard_dir: Path,
        total_frames: int,
        merged_det_path: Path,
        merged_feat_path: Path,
    ) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
        deadline = time.monotonic() + self.barrier_timeout_s
        expected_det = [det_shard_dir / f"frame_{t:04d}.parquet" for t in range(total_frames)]
        expected_feat = [feat_shard_dir / f"frame_{t:04d}.parquet" for t in range(total_frames)]

        while True:
            missing_det = [t for t, p in enumerate(expected_det) if not p.is_file()]
            missing_feat = [t for t, p in enumerate(expected_feat) if not p.is_file()]
            if not missing_det and not missing_feat:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Shard barrier timeout after {self.barrier_timeout_s}s: "
                    f"missing_det_frames={missing_det[:15]} (total {len(missing_det)}), "
                    f"missing_feat_frames={missing_feat[:15]} (total {len(missing_feat)})"
                )
            time.sleep(0.2)

        det_frames: list[pd.DataFrame] = []
        feat_frames: list[pd.DataFrame] = []
        for t in range(total_frames):
            dd = pd.read_parquet(expected_det[t])
            fd = pd.read_parquet(expected_feat[t])

            miss_d = [c for c in DET_COLUMNS if c not in dd.columns]
            miss_f = [c for c in FEAT_COLUMNS if c not in fd.columns]
            if miss_d:
                raise ValueError(f"Detection shard frame {t} missing columns {miss_d}")
            if miss_f:
                raise ValueError(f"Feature shard frame {t} missing columns {miss_f}")
            if len(fd) != len(dd):
                raise AssertionError(
                    f"Shard row-count mismatch at frame {t}: len(feat)={len(fd)} != len(det)={len(dd)}"
                )

            if len(dd) > 0:
                if not (dd["t"].to_numpy() == t).all():
                    raise AssertionError(f"Detection shard frame {t} contains mismatched t values")
                for col in ("z", "y", "x", "z_um", "y_um", "x_um", "score"):
                    if not np.all(np.isfinite(dd[col].to_numpy())):
                        raise ValueError(f"Detection shard frame {t} column '{col}' has non-finite values")
                for col in FEAT_COLUMNS:
                    if not np.all(np.isfinite(fd[col].to_numpy())):
                        raise ValueError(f"Feature shard frame {t} column '{col}' has non-finite values")

            det_frames.append(dd[DET_COLUMNS].copy())
            feat_frames.append(fd[FEAT_COLUMNS].astype("float32").copy())

        merged_det = pd.concat(det_frames, ignore_index=True) if det_frames else _empty_det_df()
        merged_feat = pd.concat(feat_frames, ignore_index=True) if feat_frames else _empty_feat_df()
        assert len(merged_feat) == len(merged_det), (
            f"Merged row-count mismatch: feat={len(merged_feat)} != det={len(merged_det)}"
        )

        _atomic_write_parquet(merged_det, merged_det_path)
        _atomic_write_parquet(merged_feat, merged_feat_path)

        complete_marker = merged_feat_path.parent / ".complete"
        tmp_marker = complete_marker.with_name(f".complete.tmp.{os.getpid()}")
        tmp_marker.write_text("", encoding="utf-8")
        os.replace(tmp_marker, complete_marker)

        return det_frames, feat_frames

    def _track_one(self, req: dict[str, Any]) -> dict[str, Any]:
        run_id = req["run_id"]
        video_id = req["video_id"]
        total_frames = int(req["total_frames"])
        if total_frames <= 0:
            raise ValueError(f"total_frames must be > 0, got {total_frames}")
        det_shard_dir = Path(req["det_shard_dir"])
        feat_shard_dir = Path(req["feat_shard_dir"])

        run_dir = self.output_root / run_id
        merged_det_path = run_dir / "detections" / f"{video_id}.parquet"
        merged_feat_path = run_dir / "features" / f"{video_id}.parquet"
        tracks_dir = run_dir / "tracks"
        tracks_dir.mkdir(parents=True, exist_ok=True)
        dst_geff = tracks_dir / f"{video_id}.geff"
        tmp_geff = tracks_dir / f".{video_id}.geff.tmp.{os.getpid()}"
        # Kept outside *.geff glob so tracker.score.score_dir() only sees track graphs
        timing_json_path = tracks_dir / f"{video_id}.timing_track.json"

        t_read0 = time.perf_counter()
        det_frames, feat_frames = self._wait_and_merge_shards(
            det_shard_dir, feat_shard_dir, total_frames, merged_det_path, merged_feat_path
        )
        read_s = time.perf_counter() - t_read0

        w_size = total_frames if self.track_window_size is None else min(self.track_window_size, total_frames)
        windows = [
            (w_id, t_start, min(total_frames - 1, t_start + w_size - 1))
            for w_id, t_start in enumerate(range(0, total_frames, w_size))
        ]

        all_nodes: list[pd.DataFrame] = []
        all_edges: list[np.ndarray] = []
        window_timings: list[dict[str, Any]] = []
        node_id_offset = 0
        link_s = 0.0
        assemble_s = 0.0
        track_s = 0.0

        t_loop0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"trk_win_{video_id}_") as tmp_root_str:
            tmp_root = Path(tmp_root_str)
            for w_id, t_start, t_end in windows:
                w_len = t_end - t_start + 1
                win_det = pd.concat(det_frames[t_start : t_end + 1], ignore_index=True)
                win_feat = pd.concat(feat_frames[t_start : t_end + 1], ignore_index=True)
                assert len(win_feat) == len(win_det), (
                    f"Window {w_id} [{t_start}..{t_end}] row mismatch: feat={len(win_feat)} != det={len(win_det)}"
                )

                if len(win_det) > 0:
                    win_det = win_det.copy()
                    win_det["t"] = win_det["t"].astype("int64") - t_start
                    t_min = int(win_det["t"].min())
                    t_max = int(win_det["t"].max())
                    if t_min < 0 or t_max >= w_len:
                        raise ValueError(
                            f"Window {w_id} [{t_start}..{t_end}] local t out of [0, {w_len - 1}]: [{t_min}, {t_max}]"
                        )

                win_det_path = tmp_root / f"win_{w_id:04d}_det.parquet"
                win_feat_path = tmp_root / f"win_{w_id:04d}_feat.parquet"
                win_det.to_parquet(win_det_path, index=False)
                win_feat.to_parquet(win_feat_path, index=False)

                win_timer: dict[str, float] = {}
                t_w0 = time.perf_counter()
                w_nodes, w_edges = graphio.track_video(
                    win_det_path,
                    thr=self.thr,
                    cfg=self.link_cfg,
                    feat_path=win_feat_path,
                    feats=self.feats,
                    timer=win_timer,
                    total_frames=w_len,
                )
                w_wall_s = time.perf_counter() - t_w0

                w_read_s = float(win_timer.get("read_s", 0.0))
                w_link_s = float(win_timer.get("link_s", 0.0))
                w_assemble_s = float(win_timer.get("assemble_s", 0.0))
                w_track_s = float(win_timer.get("track_s", w_wall_s))
                link_s += w_link_s
                assemble_s += w_assemble_s
                track_s += w_track_s

                w_edges_arr = np.asarray(w_edges, dtype=np.int64).reshape(-1, 2)
                if len(w_edges_arr) > 0 and len(w_nodes) == 0:
                    raise RuntimeError(
                        f"Window {w_id} [{t_start}..{t_end}] returned {len(w_edges_arr)} edges with 0 nodes"
                    )

                if len(w_nodes) > 0:
                    local_ids = w_nodes["id"].to_numpy(dtype=np.int64)
                    expected_ids = np.arange(len(w_nodes), dtype=np.int64)
                    if not np.array_equal(local_ids, expected_ids):
                        raise RuntimeError(
                            f"Window {w_id} [{t_start}..{t_end}] returned non-contiguous node IDs"
                        )
                    w_nodes_global = w_nodes.copy()
                    w_nodes_global["id"] = local_ids + node_id_offset
                    w_nodes_global["t"] = w_nodes_global["t"].astype("int64") + t_start
                    all_nodes.append(w_nodes_global)

                    if len(w_edges_arr) > 0:
                        all_edges.append(w_edges_arr + node_id_offset)
                    node_id_offset += len(w_nodes_global)

                window_timings.append({
                    "window_id": w_id,
                    "t_start": t_start,
                    "t_end": t_end,
                    "w_len": w_len,
                    "num_nodes": int(len(w_nodes)),
                    "num_edges": int(len(w_edges_arr)),
                    "read_s": w_read_s,
                    "link_s": w_link_s,
                    "assemble_s": w_assemble_s,
                    "track_s": w_track_s,
                })
        window_loop_wall_s = time.perf_counter() - t_loop0

        merged_nodes = pd.concat(all_nodes, ignore_index=True) if all_nodes else _empty_nodes_df()
        merged_edges = np.concatenate(all_edges, axis=0) if all_edges else np.zeros((0, 2), dtype=np.int64)

        if len(merged_nodes) > 0:
            merged_ids = merged_nodes["id"].to_numpy(dtype=np.int64)
            if not np.array_equal(merged_ids, np.arange(len(merged_nodes), dtype=np.int64)):
                raise RuntimeError("Merged node IDs are not contiguous 0..N-1")
            if int(merged_nodes["t"].min()) < 0 or int(merged_nodes["t"].max()) >= total_frames:
                raise RuntimeError("Merged node frame indices fall outside [0, T-1]")
        if len(merged_edges) > 0:
            if int(merged_edges.min()) < 0 or int(merged_edges.max()) >= len(merged_nodes):
                raise RuntimeError("Merged edge references out-of-range node ID")
            t_arr = merged_nodes["t"].to_numpy(dtype=np.int64)
            if np.any(t_arr[merged_edges[:, 1]] <= t_arr[merged_edges[:, 0]]):
                raise RuntimeError("Merged graph contains non-forward edge (t_target <= t_source)")

        t_wr0 = time.perf_counter()
        if tmp_geff.exists():
            shutil.rmtree(tmp_geff)
        try:
            graphio.write_geff(merged_nodes, merged_edges, tmp_geff)
            n_nodes, n_edges = _verify_geff_roundtrip(tmp_geff)
            _atomic_replace_dir(tmp_geff, dst_geff)
        except Exception:
            if tmp_geff.exists():
                shutil.rmtree(tmp_geff, ignore_errors=True)
            raise
        write_s = time.perf_counter() - t_wr0

        timing_payload = {
            "run_id": run_id,
            "video_id": video_id,
            "variant": self.variant,
            "track_window_size": self.track_window_size_raw,
            "num_windows": len(windows),
            "severed_boundaries": max(0, len(windows) - 1),
            "total_frames": total_frames,
            "num_nodes": n_nodes,
            "num_edges": n_edges,
            "read_s": read_s,
            "link_s": link_s,
            "assemble_s": assemble_s,
            "track_s": track_s,
            "window_loop_wall_s": window_loop_wall_s,
            "write_s": write_s,
            "mean_track_s_per_video": track_s,
            "windows": window_timings,
        }
        _atomic_write_json(timing_payload, timing_json_path)

        return {
            "run_id": run_id,
            "video_id": video_id,
            "geff_path": str(dst_geff),
            "num_nodes": n_nodes,
            "num_edges": n_edges,
            "read_s": read_s,
            "link_s": link_s,
            "assemble_s": assemble_s,
            "track_s": track_s,
            "write_s": write_s,
            "timing_json_path": str(timing_json_path),
            "structural_ok": True,
        }

    def predict_batch(self, inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self._track_one(req) for req in inputs]


def load_model() -> KalmanV4WindowedTracker:
    return KalmanV4WindowedTracker()