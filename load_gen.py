"""Variable-window gRPC load generator and post-tracking evaluator (fail-loud).

Runs inside biohub-base:latest (k8s/load-gen.yaml). Selects NUM_VIDEOS annotated test videos
deterministically using SAMPLE_SEED, partitions each video into non-overlapping target windows
of size WINDOW_SIZE (sending clamped W+2 frame_indices per Detect RPC via round_robin across
cell-detection replicas), waits for all window shards and verifies exact frame coverage before
calling Track once per video, verifies .geff round-trip integrity, writes submission.csv, runs
both patched eval/evaluate_all.py and tracker.score.score_dir() inside /opt/eval-venv,
cross-checks both scorers within 1e-4, writes JSON/CSV/Markdown artifacts under
<OUTPUT_ROOT>/<run_id>/eval/, and updates tracking-window aggregates under <OUTPUT_ROOT>/.
"""
from __future__ import annotations

import asyncio
import csv
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import grpc
import numpy as np
import pandas as pd
import zarr

import pipeline_pb2
import pipeline_pb2_grpc

MAX_MSG_BYTES = 64 * 1024 * 1024
SUBMISSION_COLUMNS = [
    "id",
    "dataset",
    "row_type",
    "node_id",
    "t",
    "z",
    "y",
    "x",
    "source_id",
    "target_id",
]
CROSS_CHECK_TOL = 1e-4
INT64_MAX = (1 << 63) - 1


def _to_json_safe(obj: Any) -> Any:
    """Convert numpy scalars to Python natives and non-finite floats to None (strict JSON)."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    return obj


def _atomic_write_json(payload: Any, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(_to_json_safe(payload), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, dst)


def _to_float_or_nan(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _inspect_gt_video(data_root: Path, video_id: str) -> dict[str, Any]:
    """Read GT node/edge/division counts from .geff and frame count T from .zarr['0']."""
    geff_path = data_root / f"{video_id}.geff"
    zarr_path = data_root / f"{video_id}.zarr"
    if not geff_path.exists():
        raise FileNotFoundError(f"GT GEFF missing for {video_id}: {geff_path}")
    if not zarr_path.exists():
        raise FileNotFoundError(f"Zarr store missing for {video_id}: {zarr_path}")

    gt_grp = zarr.open_group(str(geff_path), mode="r")
    node_ids = np.asarray(gt_grp["nodes/ids"])
    edge_ids = np.asarray(gt_grp["edges/ids"])
    n_nodes = int(node_ids.shape[0])
    n_edges = int(edge_ids.shape[0]) if edge_ids.ndim >= 1 else 0

    n_divisions = 0
    if n_edges > 0:
        if edge_ids.ndim != 2 or edge_ids.shape[1] != 2:
            raise ValueError(f"GT {geff_path} edges/ids has invalid shape {edge_ids.shape}")
        _, out_counts = np.unique(edge_ids[:, 0], return_counts=True)
        n_divisions = int(np.sum(out_counts >= 2))

    z_grp = zarr.open_group(str(zarr_path), mode="r")
    if "0" not in z_grp:
        raise KeyError(f"Zarr store {zarr_path} missing resolution array '0'")
    arr = z_grp["0"]
    if arr.ndim != 4:
        raise ValueError(f"Zarr array {zarr_path}/0 expected 4D (T,Z,Y,X), got shape {arr.shape}")
    total_frames = int(arr.shape[0])
    if total_frames <= 0:
        raise ValueError(f"Zarr array {zarr_path}/0 has invalid T={total_frames}")

    return {
        "video_id": video_id,
        "zarr_path": str(zarr_path),
        "geff_path": str(geff_path),
        "total_frames": total_frames,
        "shape": [int(s) for s in arr.shape],
        "gt_nodes": n_nodes,
        "gt_edges": n_edges,
        "gt_divisions": n_divisions,
    }


def select_videos(
    data_root: Path,
    num_videos: int,
    seed: int,
    explicit_videos: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Select annotated test videos (gt_nodes > 0 and gt_edges > 0), matching score.py."""
    if not data_root.is_dir():
        raise FileNotFoundError(f"DATA_ROOT does not exist: {data_root}")

    if explicit_videos:
        selected = []
        for vid in explicit_videos:
            info = _inspect_gt_video(data_root, vid)
            if info["gt_nodes"] <= 0 or info["gt_edges"] <= 0:
                raise ValueError(
                    f"Explicit VIDEO_NAMES entry '{vid}' has no annotated edges "
                    f"(nodes={info['gt_nodes']}, edges={info['gt_edges']})."
                )
            selected.append(info)
        return selected

    if num_videos <= 0:
        raise ValueError(f"NUM_VIDEOS must be > 0, got {num_videos}")

    geff_files = sorted(data_root.glob("*.geff"))
    if not geff_files:
        raise FileNotFoundError(f"No .geff files found in {data_root}")

    eligible: list[dict[str, Any]] = []
    skipped_empty = 0
    for geff_path in geff_files:
        vid = geff_path.stem
        zarr_path = data_root / f"{vid}.zarr"
        if not zarr_path.exists():
            continue
        info = _inspect_gt_video(data_root, vid)
        if info["gt_nodes"] > 0 and info["gt_edges"] > 0:
            eligible.append(info)
        else:
            skipped_empty += 1

    if len(eligible) < num_videos:
        raise ValueError(
            f"Found only {len(eligible)} annotated test videos in {data_root} "
            f"(skipped {skipped_empty} empty), need NUM_VIDEOS={num_videos}."
        )

    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(len(eligible), size=num_videos, replace=False)
    selected = sorted((eligible[int(i)] for i in chosen_idx), key=lambda d: d["video_id"])
    return selected


def _verify_and_read_geff(geff_path: Path, video_id: str, total_frames: int) -> dict[str, Any]:
    """Read back predicted .geff via Zarr and enforce round-trip integrity (zero NaNs, int coords)."""
    if not geff_path.exists():
        raise FileNotFoundError(f"Predicted GEFF missing for {video_id}: {geff_path}")

    g = zarr.open_group(str(geff_path), mode="r")
    raw_node_ids = np.asarray(g["nodes/ids"])
    raw_edge_ids = np.asarray(g["edges/ids"])
    n_nodes = int(raw_node_ids.shape[0])
    n_edges = int(raw_edge_ids.shape[0]) if raw_edge_ids.ndim >= 1 else 0

    node_ids: list[int] = []
    coords: dict[str, list[int]] = {"t": [], "z": [], "y": [], "x": []}

    if n_nodes > 0:
        for raw_id in raw_node_ids.tolist():
            nid = int(raw_id)
            if nid < 0 or nid > INT64_MAX:
                raise ValueError(f"{video_id}: node_id {raw_id!r} out of non-negative int64 range")
            node_ids.append(nid)
        if len(set(node_ids)) != n_nodes:
            raise ValueError(f"{video_id}: duplicate node IDs found in {geff_path}")

        for col in ("t", "z", "y", "x"):
            vals = np.asarray(g[f"nodes/props/{col}/values"])
            if len(vals) != n_nodes:
                raise ValueError(f"{video_id}: nodes/props/{col} length {len(vals)} != {n_nodes}")
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"{video_id}: nodes/props/{col} contains NaN/Inf in {geff_path}")
            if np.issubdtype(vals.dtype, np.floating):
                if not np.all(vals == np.floor(vals)):
                    raise ValueError(
                        f"{video_id}: nodes/props/{col} contains non-integer values in {geff_path}"
                    )
            elif not np.issubdtype(vals.dtype, np.integer):
                raise ValueError(
                    f"{video_id}: nodes/props/{col} has unsupported dtype {vals.dtype}"
                )
            coords[col] = [int(v) for v in vals.tolist()]

        t_vals = coords["t"]
        if min(t_vals) < 0 or max(t_vals) >= total_frames:
            raise ValueError(
                f"{video_id}: frame indices [{min(t_vals)}, {max(t_vals)}] out of [0, {total_frames - 1}]"
            )

    edges: list[tuple[int, int]] = []
    if n_edges > 0:
        if raw_edge_ids.ndim != 2 or raw_edge_ids.shape[1] != 2:
            raise ValueError(f"{video_id}: edges/ids has invalid shape {raw_edge_ids.shape}")
        node_set = set(node_ids)
        for u_raw, v_raw in raw_edge_ids.tolist():
            u, v = int(u_raw), int(v_raw)
            if u not in node_set or v not in node_set:
                raise ValueError(f"{video_id}: edge ({u} -> {v}) references missing node_id")
            edges.append((u, v))

    return {
        "video_id": video_id,
        "node_ids": node_ids,
        "t": coords["t"],
        "z": coords["z"],
        "y": coords["y"],
        "x": coords["x"],
        "edges": edges,
    }


def _write_submission_csv(graphs: list[dict[str, Any]], dst_csv: Path) -> int:
    """Atomically write the exact 10-column competition submission.csv."""
    dst_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = dst_csv.with_name(f"{dst_csv.name}.tmp.{os.getpid()}")
    row_id = 0
    with tmp_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(SUBMISSION_COLUMNS)
        for graph in graphs:
            ds = graph["video_id"]
            for i, nid in enumerate(graph["node_ids"]):
                writer.writerow([
                    row_id,
                    ds,
                    "node",
                    nid,
                    graph["t"][i],
                    graph["z"][i],
                    graph["y"][i],
                    graph["x"][i],
                    -1,
                    -1,
                ])
                row_id += 1
            for src, dst in graph["edges"]:
                writer.writerow([
                    row_id,
                    ds,
                    "edge",
                    -1,
                    -1,
                    -1,
                    -1,
                    -1,
                    src,
                    dst,
                ])
                row_id += 1
    os.replace(tmp_csv, dst_csv)
    return row_id


def _build_windows(total_frames: int, window_size: int) -> list[tuple[int, int, int]]:
    """Partition [0, total_frames - 1] into non-overlapping inclusive (window_id, t_start, t_end)."""
    if total_frames <= 0:
        raise ValueError(f"total_frames must be > 0, got {total_frames}")
    if window_size < 1:
        raise ValueError(f"WINDOW_SIZE must be >= 1, got {window_size}")
    windows: list[tuple[int, int, int]] = []
    for win_id, t_start in enumerate(range(0, total_frames, window_size)):
        t_end = min(total_frames - 1, t_start + window_size - 1)
        windows.append((win_id, t_start, t_end))
    return windows


def _pick_metric(d: dict[str, Any], keys: tuple[str, ...]) -> float:
    for k in keys:
        if k in d and d[k] is not None:
            try:
                return float(d[k])
            except (TypeError, ValueError):
                return float("nan")
    return float("nan")


def _finite_stats(values: list[float]) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return {"n_finite": 0, "mean": None, "min": None, "max": None}
    return {
        "n_finite": int(fin.size),
        "mean": float(np.mean(fin)),
        "min": float(np.min(fin)),
        "max": float(np.max(fin)),
    }


def _update_tracking_window_aggregates(
    output_root: Path,
    run_row: dict[str, Any],
) -> dict[str, Any]:
    """Upsert this run into tracking_window_runs.csv and aggregate scores per tracking window."""
    runs_csv = output_root / "tracking_window_runs.csv"
    agg_csv = output_root / "tracking_window_aggregates.csv"
    agg_json = output_root / "tracking_window_aggregates.json"

    new_df = pd.DataFrame([run_row])
    if runs_csv.is_file():
        prev_df = pd.read_csv(
            runs_csv,
            dtype={"run_id": str, "track_window_size": str, "selected_videos": str},
        )
        prev_df = prev_df[prev_df["run_id"] != str(run_row["run_id"])]
        all_df = pd.concat([prev_df, new_df], ignore_index=True)
    else:
        all_df = new_df

    all_df["track_window_size"] = all_df["track_window_size"].astype(str)
    all_df["det_window_size"] = all_df["det_window_size"].astype(int)

    output_root.mkdir(parents=True, exist_ok=True)
    tmp_runs = runs_csv.with_name(f"{runs_csv.name}.tmp.{os.getpid()}")
    all_df.to_csv(tmp_runs, index=False)
    os.replace(tmp_runs, runs_csv)

    metric_cols = (
        "score_py_score",
        "score_py_edge_jaccard",
        "score_py_adj_edge_jaccard",
        "score_py_division_jaccard",
        "score_py_node_recall",
        "eval_all_score",
        "eval_all_edge_jaccard",
        "eval_all_division_jaccard",
        "detect_window_p50_s",
        "detect_amortized_frame_s",
        "track_s_mean",
        "e2e_s_mean",
    )

    by_pair: list[dict[str, Any]] = []
    for (trk_w, det_w), grp in all_df.groupby(["track_window_size", "det_window_size"], sort=True):
        entry: dict[str, Any] = {
            "track_window_size": str(trk_w),
            "det_window_size": int(det_w),
            "num_runs": int(len(grp)),
            "total_video_evals": int(grp["num_videos"].sum()),
            "latest_run_id": str(grp.iloc[-1]["run_id"]),
        }
        for col in metric_cols:
            stats = _finite_stats(grp[col].astype(float).tolist())
            entry[f"{col}_mean"] = stats["mean"]
            entry[f"{col}_min"] = stats["min"]
            entry[f"{col}_max"] = stats["max"]
        by_pair.append(entry)

    by_track_window: list[dict[str, Any]] = []
    for trk_w, grp in all_df.groupby("track_window_size", sort=True):
        entry = {
            "track_window_size": str(trk_w),
            "det_window_sizes": sorted({int(v) for v in grp["det_window_size"].tolist()}),
            "num_runs": int(len(grp)),
            "total_video_evals": int(grp["num_videos"].sum()),
            "latest_run_id": str(grp.iloc[-1]["run_id"]),
        }
        for col in metric_cols:
            stats = _finite_stats(grp[col].astype(float).tolist())
            entry[f"{col}_mean"] = stats["mean"]
        by_track_window.append(entry)

    agg_df = pd.DataFrame(by_pair)
    tmp_agg_csv = agg_csv.with_name(f"{agg_csv.name}.tmp.{os.getpid()}")
    agg_df.to_csv(tmp_agg_csv, index=False)
    os.replace(tmp_agg_csv, agg_csv)

    payload = {
        "updated_by_run_id": str(run_row["run_id"]),
        "runs_csv": str(runs_csv),
        "aggregates_csv": str(agg_csv),
        "by_track_and_det_window": by_pair,
        "by_track_window_size": by_track_window,
    }
    _atomic_write_json(payload, agg_json)
    return payload


async def _detect_one_window(
    stub: pipeline_pb2_grpc.CellDetectionStub,
    sem: asyncio.Semaphore,
    run_id: str,
    video_info: dict[str, Any],
    window_id: int,
    t_start: int,
    t_end: int,
    timeout_s: float,
) -> tuple[pipeline_pb2.DetectResponse, float]:
    total_frames = video_info["total_frames"]
    expected_targets = list(range(t_start, t_end + 1))
    frame_indices = [max(0, t_start - 1)] + expected_targets + [min(total_frames - 1, t_end + 1)]
    req = pipeline_pb2.DetectRequest(
        run_id=run_id,
        video_id=video_info["video_id"],
        zarr_path=video_info["zarr_path"],
        window_id=window_id,
        t_start=t_start,
        t_end=t_end,
        total_frames=total_frames,
        frame_indices=frame_indices,
    )
    async with sem:
        t0 = time.perf_counter()
        resp = await stub.Detect(req, timeout=timeout_s)
        elapsed = time.perf_counter() - t0

    if resp.run_id != run_id or resp.video_id != video_info["video_id"]:
        raise RuntimeError(
            f"DetectResponse mismatch for {video_info['video_id']} win={window_id}: "
            f"got run_id={resp.run_id!r}, video_id={resp.video_id!r}"
        )
    if (
        int(resp.window_id) != window_id
        or int(resp.t_start) != t_start
        or int(resp.t_end) != t_end
        or int(resp.total_frames) != total_frames
    ):
        raise RuntimeError(
            f"DetectResponse window mismatch for {video_info['video_id']} win={window_id}: "
            f"expected [{t_start}..{t_end}]/T={total_frames}, "
            f"got win={resp.window_id} [{resp.t_start}..{resp.t_end}]/T={resp.total_frames}"
        )

    returned_ts = [int(s.t) for s in resp.shards]
    if returned_ts != expected_targets:
        raise RuntimeError(
            f"DetectResponse shard indices mismatch for {video_info['video_id']} win={window_id}: "
            f"expected {expected_targets}, got {returned_ts}"
        )
    for s in resp.shards:
        if not s.det_shard_path or not Path(s.det_shard_path).is_file():
            raise FileNotFoundError(
                f"Detect shard missing for {video_info['video_id']} t={s.t}: {s.det_shard_path!r}"
            )
        if not s.feat_shard_path or not Path(s.feat_shard_path).is_file():
            raise FileNotFoundError(
                f"Feature shard missing for {video_info['video_id']} t={s.t}: {s.feat_shard_path!r}"
            )
    return resp, elapsed


async def _run_pipeline_for_videos(
    selected: list[dict[str, Any]],
    run_id: str,
    det_addr: str,
    track_addr: str,
    detect_concurrency: int,
    rpc_timeout_s: float,
    window_size: int,
    track_window_size: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[float], float, int]:
    channel_opts = [
        ("grpc.lb_policy_name", "round_robin"),
        ("grpc.max_send_message_length", MAX_MSG_BYTES),
        ("grpc.max_receive_message_length", MAX_MSG_BYTES),
    ]
    det_channel = grpc.aio.insecure_channel(det_addr, options=channel_opts)
    track_channel = grpc.aio.insecure_channel(track_addr, options=channel_opts)
    det_stub = pipeline_pb2_grpc.CellDetectionStub(det_channel)
    track_stub = pipeline_pb2_grpc.CellTrackingStub(track_channel)
    sem = asyncio.Semaphore(detect_concurrency)

    video_metrics: list[dict[str, Any]] = []
    parsed_graphs: list[dict[str, Any]] = []
    all_window_latencies: list[float] = []
    total_detect_wall_s = 0.0
    total_frames_detected = 0

    try:
        for info in selected:
            vid = info["video_id"]
            total_frames = info["total_frames"]
            windows = _build_windows(total_frames, window_size)
            print(
                f"\n[load_gen] === Video {vid} | T={total_frames} shape={info['shape']} "
                f"| det_W={window_size} ({len(windows)} windows) track_W={track_window_size} | "
                f"GT nodes={info['gt_nodes']} edges={info['gt_edges']} divs={info['gt_divisions']} ===",
                flush=True,
            )

            t_vid0 = time.perf_counter()
            t_det0 = time.perf_counter()
            tasks = [
                asyncio.create_task(
                    _detect_one_window(
                        det_stub, sem, run_id, info, win_id, t_start, t_end, rpc_timeout_s
                    )
                )
                for win_id, t_start, t_end in windows
            ]
            raw_results = await asyncio.gather(*tasks, return_exceptions=True)
            detect_wall_s = time.perf_counter() - t_det0

            failures = [
                (windows[i], r) for i, r in enumerate(raw_results) if isinstance(r, BaseException)
            ]
            if failures:
                preview = "; ".join(
                    f"win={w[0]}[{w[1]}..{w[2]}]: {err}" for w, err in failures[:5]
                )
                raise RuntimeError(
                    f"Detection failed for {vid} on {len(failures)}/{len(windows)} windows: {preview}"
                )

            win_resps = [r[0] for r in raw_results]
            win_lats = [float(r[1]) for r in raw_results]
            all_window_latencies.extend(win_lats)
            total_detect_wall_s += detect_wall_s
            total_frames_detected += total_frames

            all_shards = [s for resp in win_resps for s in resp.shards]
            seen_counts = Counter(int(s.t) for s in all_shards)
            expected_set = set(range(total_frames))
            if set(seen_counts.keys()) != expected_set or any(c != 1 for c in seen_counts.values()):
                missing = sorted(expected_set - set(seen_counts.keys()))
                dups = sorted(t for t, c in seen_counts.items() if c > 1)
                raise RuntimeError(
                    f"Shard coverage mismatch for {vid}: got {len(all_shards)} shards for T={total_frames} "
                    f"(missing={missing[:10]}, dups={dups[:10]})"
                )

            det_shard_dirs = {str(Path(s.det_shard_path).parent) for s in all_shards}
            feat_shard_dirs = {str(Path(s.feat_shard_path).parent) for s in all_shards}
            if len(det_shard_dirs) != 1 or len(feat_shard_dirs) != 1:
                raise RuntimeError(
                    f"Inconsistent shard directories for {vid}: "
                    f"det={sorted(det_shard_dirs)}, feat={sorted(feat_shard_dirs)}"
                )
            det_shard_dir = next(iter(det_shard_dirs))
            feat_shard_dir = next(iter(feat_shard_dirs))
            total_dets = sum(int(s.num_detections) for s in all_shards)
            dup_frames = sum(1 for s in all_shards if s.dup_frame)
            amortized_frame_s = detect_wall_s / total_frames

            print(
                f"[load_gen]   Detect OK: {total_frames} frames in {len(windows)} windows "
                f"(det_W={window_size}) wall={detect_wall_s:.2f}s ({amortized_frame_s:.2f}s/frame) | "
                f"win p50={np.percentile(win_lats, 50):.2f}s p95={np.percentile(win_lats, 95):.2f}s "
                f"mean={np.mean(win_lats):.2f}s max={np.max(win_lats):.2f}s | "
                f"dets={total_dets} dup_frames={dup_frames}",
                flush=True,
            )

            track_req = pipeline_pb2.TrackRequest(
                run_id=run_id,
                video_id=vid,
                total_frames=total_frames,
                det_shard_dir=det_shard_dir,
                feat_shard_dir=feat_shard_dir,
            )
            t_trk0 = time.perf_counter()
            track_resp = await track_stub.Track(track_req, timeout=rpc_timeout_s)
            track_rpc_s = time.perf_counter() - t_trk0
            e2e_s = time.perf_counter() - t_vid0

            if track_resp.run_id != run_id or track_resp.video_id != vid:
                raise RuntimeError(
                    f"TrackResponse mismatch for {vid}: "
                    f"got run_id={track_resp.run_id!r}, video_id={track_resp.video_id!r}"
                )

            geff_path = Path(track_resp.geff_path)
            graph = _verify_and_read_geff(geff_path, vid, total_frames)
            if len(graph["node_ids"]) != int(track_resp.num_nodes):
                raise ValueError(
                    f"{vid}: GEFF node count {len(graph['node_ids'])} != RPC num_nodes {track_resp.num_nodes}"
                )
            if len(graph["edges"]) != int(track_resp.num_edges):
                raise ValueError(
                    f"{vid}: GEFF edge count {len(graph['edges'])} != RPC num_edges {track_resp.num_edges}"
                )

            parsed_graphs.append(graph)
            vm = {
                **info,
                "det_shard_dir": det_shard_dir,
                "feat_shard_dir": feat_shard_dir,
                "geff_path": str(geff_path),
                "timing_json_path": track_resp.timing_json_path,
                "num_detections": total_dets,
                "dup_frames": dup_frames,
                "pred_nodes": int(track_resp.num_nodes),
                "pred_edges": int(track_resp.num_edges),
                "det_window_size": window_size,
                "track_window_size": track_window_size,
                "num_windows": len(windows),
                "detect_wall_s": detect_wall_s,
                "detect_amortized_frame_s": amortized_frame_s,
                "detect_window_p50_s": float(np.percentile(win_lats, 50)),
                "detect_window_p95_s": float(np.percentile(win_lats, 95)),
                "detect_window_mean_s": float(np.mean(win_lats)),
                "detect_window_max_s": float(np.max(win_lats)),
                "read_s": float(track_resp.read_s),
                "link_s": float(track_resp.link_s),
                "assemble_s": float(track_resp.assemble_s),
                "track_s": float(track_resp.track_s),
                "write_s": float(track_resp.write_s),
                "track_rpc_s": track_rpc_s,
                "e2e_s": e2e_s,
            }
            video_metrics.append(vm)
            print(
                f"[load_gen]   Track  OK: nodes={vm['pred_nodes']} edges={vm['pred_edges']} | "
                f"read={vm['read_s']:.2f}s link={vm['link_s']:.2f}s assemble={vm['assemble_s']:.2f}s "
                f"track={vm['track_s']:.2f}s write={vm['write_s']:.2f}s | e2e={e2e_s:.2f}s",
                flush=True,
            )
    finally:
        await det_channel.close()
        await track_channel.close()

    return (
        video_metrics,
        parsed_graphs,
        all_window_latencies,
        total_detect_wall_s,
        total_frames_detected,
    )


def _run_evaluate_all(
    eval_venv_python: str,
    eval_script_path: str,
    data_root: Path,
    submissions_root: Path,
    eval_dir: Path,
    selected_ids: list[str],
) -> tuple[Path, Path, Path]:
    if not Path(eval_venv_python).is_file():
        raise FileNotFoundError(f"EVAL_VENV_PYTHON not found: {eval_venv_python}")
    if not Path(eval_script_path).is_file():
        raise FileNotFoundError(f"EVAL_SCRIPT_PATH not found: {eval_script_path}")

    out_md = eval_dir / "evaluation_results_summary.md"
    out_summary_csv = eval_dir / "evaluation_summary_table.csv"
    out_per_video_csv = eval_dir / "evaluation_per_video_metrics.csv"

    env = os.environ.copy()
    env.update({
        "GT_DIR": str(data_root),
        "ZARR_DIR": str(data_root),
        "SUBMISSIONS_ROOT": str(submissions_root),
        "FIJI_TRACKS_ROOT": "",  # disabled
        "OUTPUT_MD": str(out_md),
        "OUTPUT_SUMMARY_CSV": str(out_summary_csv),
        "OUTPUT_PER_VIDEO_CSV": str(out_per_video_csv),
        "MAX_WORKERS": "1",
        "INTERNET_AVAILABLE": "0",
        "TARGET_DATASETS": ",".join(selected_ids),
        "FIXED_THRESHOLD_T": "0.15",
        "MAX_PARENT_CHILD_DIST_UM": "14.0",
        "MAX_DISTANCE": "7.0",
        "COMPETITION_REPO_DIR": "/opt/kaggle-cell-tracking-competition",
        "PYTHONPATH": "/opt/eval",
    })

    print(f"\n[load_gen] Running patched evaluate_all.py inside {eval_venv_python}...", flush=True)
    proc = subprocess.run(
        [eval_venv_python, eval_script_path],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.stdout:
        print(proc.stdout, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"evaluate_all.py exited with code {proc.returncode}.\n"
            f"--- stderr ---\n{proc.stderr}\n--- stdout ---\n{proc.stdout}"
        )
    for p in (out_md, out_summary_csv, out_per_video_csv):
        if not p.is_file():
            raise FileNotFoundError(f"Expected output from evaluate_all.py missing: {p}")
    return out_md, out_summary_csv, out_per_video_csv


def _run_score_py(
    eval_venv_python: str,
    tracks_dir: Path,
    data_root: Path,
    selected_ids: list[str],
    out_json: Path,
) -> dict[str, Any]:
    inline = (
        "import json, math, sys\n"
        "from pathlib import Path\n"
        "from tracker.score import score_dir\n"
        "pred_dir, gt_dir, names_csv, out_path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]\n"
        "names = [x for x in names_csv.split(',') if x]\n"
        "summary, rows = score_dir(pred_dir, gt_dir, names=names, verbose=True)\n"
        "def clean(obj):\n"
        "    if isinstance(obj, dict):\n"
        "        return {str(k): clean(v) for k, v in obj.items()}\n"
        "    if isinstance(obj, (list, tuple)):\n"
        "        return [clean(v) for v in obj]\n"
        "    if hasattr(obj, 'item'):\n"
        "        obj = obj.item()\n"
        "    if isinstance(obj, float) and not math.isfinite(obj):\n"
        "        return None\n"
        "    return obj\n"
        "payload = clean({'summary': summary, 'rows': rows})\n"
        "Path(out_path).write_text(json.dumps(payload, indent=2) + '\\n', encoding='utf-8')\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = "/opt/eval"

    print(f"\n[load_gen] Running tracker.score.score_dir() inside {eval_venv_python}...", flush=True)
    proc = subprocess.run(
        [eval_venv_python, "-c", inline, str(tracks_dir), str(data_root), ",".join(selected_ids), str(out_json)],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.stdout:
        print(proc.stdout, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"tracker.score.score_dir() exited with code {proc.returncode}.\n"
            f"--- stderr ---\n{proc.stderr}\n--- stdout ---\n{proc.stdout}"
        )
    if not out_json.is_file():
        raise FileNotFoundError(f"score_py.json not produced: {out_json}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def _cross_check_scores(
    summary_csv: Path,
    score_py_data: dict[str, Any],
    detector_label: str,
    trk_variant: str,
    total_gt_divs: int,
) -> dict[str, Any]:
    df = pd.read_csv(summary_csv)
    matched = df[(df["detector"] == detector_label) & (df["tracker"] == trk_variant)]
    if len(matched) != 1:
        raise ValueError(
            f"Expected exactly 1 row for ({detector_label}, {trk_variant}) in {summary_csv}, "
            f"got {len(matched)}."
        )
    ev_row = matched.iloc[0].to_dict()
    sp = score_py_data["summary"]

    checks = [
        ("aggregate_score", "score", True),
        ("edge_jaccard", "edge_jaccard", True),
        ("division_jaccard", "division_jaccard", total_gt_divs > 0),
    ]
    deltas: dict[str, float | None] = {}
    for ev_key, sp_key, must_be_finite in checks:
        ev_val = _to_float_or_nan(ev_row.get(ev_key))
        sp_val = _to_float_or_nan(sp.get(sp_key))
        ev_fin = math.isfinite(ev_val)
        sp_fin = math.isfinite(sp_val)

        if must_be_finite and (not ev_fin or not sp_fin):
            raise AssertionError(
                f"Non-finite {sp_key} with total_gt_divs={total_gt_divs}: "
                f"evaluate_all={ev_val!r}, score_py={sp_val!r}"
            )
        if ev_fin != sp_fin:
            raise AssertionError(
                f"Finite/NaN mismatch on {sp_key}: evaluate_all={ev_val!r}, score_py={sp_val!r}"
            )
        if ev_fin and sp_fin:
            delta = abs(ev_val - sp_val)
            deltas[sp_key] = delta
            if delta > CROSS_CHECK_TOL:
                raise AssertionError(
                    f"Score divergence on {sp_key}: evaluate_all={ev_val:.6f} vs "
                    f"score_py={sp_val:.6f} (|delta|={delta:.6f} > {CROSS_CHECK_TOL})"
                )
        else:
            deltas[sp_key] = None

    return {"evaluate_all_row": ev_row, "deltas": deltas}


def main() -> None:
    det_addr = os.environ.get("DETECTION_ADDR", "dns:///cell-detection:50051")
    track_addr = os.environ.get("TRACKING_ADDR", "dns:///cell-tracking:50051")
    data_root = Path(os.environ.get("DATA_ROOT", "/mnt/data/biohub_working/split_dataset/test"))
    output_root = Path(os.environ.get("OUTPUT_ROOT", "/mnt/data/pipeline_outputs"))
    num_videos = int(os.environ.get("NUM_VIDEOS", "3"))
    sample_seed = int(os.environ.get("SAMPLE_SEED", "8001"))
    det_model_name = os.environ.get("DET_MODEL_NAME", "temporal_diff+erode")
    det_model_version = os.environ.get("DET_MODEL_VERSION", "small")
    trk_variant = os.environ.get("TRK_VARIANT", "v4")
    eval_venv_python = os.environ.get("EVAL_VENV_PYTHON", "/opt/eval-venv/bin/python")
    eval_script_path = os.environ.get("EVAL_SCRIPT_PATH", "/opt/eval/evaluate_all.py")
    detect_concurrency = int(os.environ.get("DETECT_CONCURRENCY", "4"))
    window_size = int(os.environ.get("WINDOW_SIZE", "1"))
    if window_size < 1:
        raise ValueError(f"WINDOW_SIZE must be >= 1, got {window_size}")
    track_window_size = os.environ.get("TRACK_WINDOW_SIZE", "full").strip() or "full"
    rpc_timeout_s = float(
        os.environ.get("GRPC_RPC_TIMEOUT_S", os.environ.get("RPC_TIMEOUT_S", "600"))
    )
    explicit_env = os.environ.get("VIDEO_NAMES", "").strip()
    explicit_videos = [v.strip() for v in explicit_env.split(",") if v.strip()] or None

    detector_label = f"{det_model_name}@{det_model_version}"
    run_id = os.environ.get("RUN_ID") or datetime.now(timezone.utc).strftime("smoke_%Y%m%d_%H%M%S")
    run_dir = output_root / run_id
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    submissions_root = run_dir / "submissions"
    submission_csv = submissions_root / detector_label / trk_variant / "submission.csv"
    tracks_dir = run_dir / "tracks"

    selected = select_videos(data_root, num_videos, sample_seed, explicit_videos=explicit_videos)
    selected_ids = [v["video_id"] for v in selected]
    total_gt_divs = sum(v["gt_divisions"] for v in selected)

    print(
        f"[load_gen] run_id={run_id} | model={detector_label} + {trk_variant} | "
        f"det_W={window_size} | track_W={track_window_size} | "
        f"seed={sample_seed} | detect_concurrency={detect_concurrency}",
        flush=True,
    )
    for v in selected:
        print(
            f"[load_gen]   Selected: {v['video_id']} (T={v['total_frames']}, "
            f"GT edges={v['gt_edges']}, GT divisions={v['gt_divisions']})",
            flush=True,
        )
    if total_gt_divs == 0:
        print(
            "[load_gen] NOTE: 0 GT divisions across selected videos; "
            "division_jaccard is expected to be NaN per official/metrics.py.",
            flush=True,
        )

    (
        video_metrics,
        parsed_graphs,
        all_window_latencies,
        total_detect_wall_s,
        total_frames_detected,
    ) = asyncio.run(
        _run_pipeline_for_videos(
            selected=selected,
            run_id=run_id,
            det_addr=det_addr,
            track_addr=track_addr,
            detect_concurrency=detect_concurrency,
            rpc_timeout_s=rpc_timeout_s,
            window_size=window_size,
            track_window_size=track_window_size,
        )
    )

    n_csv_rows = _write_submission_csv(parsed_graphs, submission_csv)
    print(f"\n[load_gen] Wrote {n_csv_rows} rows -> {submission_csv}", flush=True)

    out_md, out_summary_csv, out_per_video_csv = _run_evaluate_all(
        eval_venv_python=eval_venv_python,
        eval_script_path=eval_script_path,
        data_root=data_root,
        submissions_root=submissions_root,
        eval_dir=eval_dir,
        selected_ids=selected_ids,
    )

    score_py_json = eval_dir / "score_py.json"
    score_py_data = _run_score_py(
        eval_venv_python=eval_venv_python,
        tracks_dir=tracks_dir,
        data_root=data_root,
        selected_ids=selected_ids,
        out_json=score_py_json,
    )

    crosscheck = _cross_check_scores(
        summary_csv=out_summary_csv,
        score_py_data=score_py_data,
        detector_label=detector_label,
        trk_variant=trk_variant,
        total_gt_divs=total_gt_divs,
    )
    ev_row = crosscheck["evaluate_all_row"]
    sp_summary = score_py_data["summary"]

    track_lats = [m["track_s"] for m in video_metrics]
    e2e_lats = [m["e2e_s"] for m in video_metrics]
    win_lats_all = np.asarray(all_window_latencies, dtype=np.float64)
    amortized_frame_mean_s = float(total_detect_wall_s / total_frames_detected)

    run_window_row = {
        "run_id": run_id,
        "det_window_size": window_size,
        "track_window_size": track_window_size,
        "num_videos": len(selected_ids),
        "selected_videos": ",".join(selected_ids),
        "total_gt_divisions": int(total_gt_divs),
        "score_py_score": _pick_metric(sp_summary, ("score",)),
        "score_py_edge_jaccard": _pick_metric(sp_summary, ("edge_jaccard",)),
        "score_py_adj_edge_jaccard": _pick_metric(sp_summary, ("adj_edge_jaccard",)),
        "score_py_division_jaccard": _pick_metric(sp_summary, ("division_jaccard",)),
        "score_py_node_recall": _pick_metric(sp_summary, ("node_recall",)),
        "eval_all_score": _pick_metric(ev_row, ("score", "aggregate_score")),
        "eval_all_edge_jaccard": _pick_metric(ev_row, ("edge_jaccard", "edge_j")),
        "eval_all_division_jaccard": _pick_metric(ev_row, ("division_jaccard", "division_j", "div_j")),
        "detect_window_p50_s": float(np.percentile(win_lats_all, 50)),
        "detect_window_p95_s": float(np.percentile(win_lats_all, 95)),
        "detect_amortized_frame_s": amortized_frame_mean_s,
        "track_s_mean": float(np.mean(track_lats)),
        "e2e_s_mean": float(np.mean(e2e_lats)),
    }
    tracking_window_aggs = _update_tracking_window_aggregates(output_root, run_window_row)

    report = {
        "run_id": run_id,
        "detector": detector_label,
        "window_size": window_size,
        "track_window_size": track_window_size,
        "tracker": trk_variant,
        "sample_seed": sample_seed,
        "selected_videos": selected_ids,
        "total_gt_divisions": total_gt_divs,
        "submission_csv": str(submission_csv),
        "submission_rows": n_csv_rows,
        "latency_summary": {
            "total_windows_detected": int(len(win_lats_all)),
            "total_frames_detected": int(total_frames_detected),
            "total_detect_wall_s": float(total_detect_wall_s),
            "detect_amortized_frame_mean_s": amortized_frame_mean_s,
            "detect_window_p50_s": float(np.percentile(win_lats_all, 50)),
            "detect_window_p95_s": float(np.percentile(win_lats_all, 95)),
            "detect_window_mean_s": float(np.mean(win_lats_all)),
            "detect_window_max_s": float(np.max(win_lats_all)),
            "track_s_p50": float(np.percentile(track_lats, 50)),
            "track_s_p95": float(np.percentile(track_lats, 95)),
            "track_s_mean": float(np.mean(track_lats)),
            "e2e_s_p50": float(np.percentile(e2e_lats, 50)),
            "e2e_s_p95": float(np.percentile(e2e_lats, 95)),
            "e2e_s_mean": float(np.mean(e2e_lats)),
        },
        "per_video": video_metrics,
        "score_py_summary": sp_summary,
        "evaluate_all_summary": ev_row,
        "cross_check_abs_deltas": crosscheck["deltas"],
        "tracking_window_run_aggregate": run_window_row,
        "tracking_window_aggregates": tracking_window_aggs,
        "artifacts": {
            "evaluation_md": str(out_md),
            "evaluation_summary_csv": str(out_summary_csv),
            "evaluation_per_video_csv": str(out_per_video_csv),
            "score_py_json": str(score_py_json),
            "tracking_window_runs_csv": str(output_root / "tracking_window_runs.csv"),
            "tracking_window_aggregates_csv": str(output_root / "tracking_window_aggregates.csv"),
            "tracking_window_aggregates_json": str(output_root / "tracking_window_aggregates.json"),
        },
    }
    report_path = eval_dir / "run_report.json"
    _atomic_write_json(report, report_path)

    print("\n================ SMOKE RUN SUMMARY ================", flush=True)
    print(f"Run ID          : {run_id}", flush=True)
    print(f"Windows         : det_W={window_size} | track_W={track_window_size}", flush=True)
    print(f"Videos ({len(selected_ids)})      : {', '.join(selected_ids)} (GT divs={total_gt_divs})", flush=True)
    print(
        f"Detect window   : p50={report['latency_summary']['detect_window_p50_s']:.2f}s | "
        f"p95={report['latency_summary']['detect_window_p95_s']:.2f}s | "
        f"mean={report['latency_summary']['detect_window_mean_s']:.2f}s | "
        f"max={report['latency_summary']['detect_window_max_s']:.2f}s | "
        f"amortized={amortized_frame_mean_s:.2f}s/frame",
        flush=True,
    )
    print(
        f"Track video     : p50={report['latency_summary']['track_s_p50']:.2f}s | "
        f"p95={report['latency_summary']['track_s_p95']:.2f}s | "
        f"mean={report['latency_summary']['track_s_mean']:.2f}s",
        flush=True,
    )
    print(
        f"End-to-end      : p50={report['latency_summary']['e2e_s_p50']:.2f}s | "
        f"p95={report['latency_summary']['e2e_s_p95']:.2f}s",
        flush=True,
    )
    print(
        f"score.py        : score={sp_summary.get('score')} | edge_j={sp_summary.get('edge_jaccard')} | "
        f"adj_edge_j={sp_summary.get('adj_edge_jaccard')} | div_j={sp_summary.get('division_jaccard')} | "
        f"node_recall={sp_summary.get('node_recall')}",
        flush=True,
    )
    print(
        f"evaluate_all.py : score={ev_row.get('aggregate_score')} | "
        f"edge_j={ev_row.get('edge_jaccard')} | div_j={ev_row.get('division_jaccard')}",
        flush=True,
    )
    print(
        f"Cross-check Δ   : {crosscheck['deltas']} (tol={CROSS_CHECK_TOL}) — PASS",
        flush=True,
    )
    print(
        f"Assertions      : A1={ev_row.get('a1_pass_rate')} (t={ev_row.get('threshold_t')}) | "
        f"A2={ev_row.get('a2_pass_rate')} (merges={ev_row.get('total_a2_merges')}) | "
        f"A3={ev_row.get('a3_pass_rate')} (dups={ev_row.get('total_a3_dup_ids')}) | "
        f"A4={ev_row.get('a4_pass_rate')} (div_rules={ev_row.get('total_a4_div_rules')}) | "
        f"A5={ev_row.get('a5_pass_rate')} (temporal={ev_row.get('total_a5_temporal')}) | "
        f"A6={ev_row.get('a6_pass_rate')} (dist>14um={ev_row.get('total_a6_dist_gt_14um')})",
        flush=True,
    )
    print("\n---- Aggregate Score by Tracking Window ----", flush=True)
    for row in tracking_window_aggs["by_track_and_det_window"]:
        s_mean = "NaN" if row["score_py_score_mean"] is None else f"{row['score_py_score_mean']:.4f}"
        e_mean = "NaN" if row["score_py_edge_jaccard_mean"] is None else f"{row['score_py_edge_jaccard_mean']:.4f}"
        d_mean = "NaN" if row["score_py_division_jaccard_mean"] is None else f"{row['score_py_division_jaccard_mean']:.4f}"
        print(
            f"  track_W={row['track_window_size']:>4} | det_W={row['det_window_size']} | "
            f"runs={row['num_runs']} video_evals={row['total_video_evals']} | "
            f"score={s_mean} edge_j={e_mean} div_j={d_mean}",
            flush=True,
        )
    print(f"Aggregates saved: {output_root / 'tracking_window_aggregates.json'}", flush=True)
    print(f"Report saved    : {report_path}", flush=True)
    print("===================================================", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[load_gen] FATAL: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)