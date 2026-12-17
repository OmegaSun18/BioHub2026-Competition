"""3-frame sliding-window gRPC load generator and post-tracking evaluator (fail-loud).

Runs inside biohub-base:latest (k8s/load-gen.yaml). Selects NUM_VIDEOS annotated test videos
deterministically using SAMPLE_SEED, fans out T clamped 3-frame Detect RPCs per video via
round_robin across cell-detection replicas, waits for all T shards before calling Track once
per video, verifies .geff round-trip integrity, writes submission.csv, runs both patched
eval/evaluate_all.py and tracker.score.score_dir() inside /opt/eval-venv, cross-checks both
scorers within 1e-4, and writes JSON/CSV/Markdown artifacts under <OUTPUT_ROOT>/<run_id>/eval/.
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


async def _detect_one_frame(
    stub: pipeline_pb2_grpc.CellDetectionStub,
    sem: asyncio.Semaphore,
    run_id: str,
    video_info: dict[str, Any],
    t: int,
    timeout_s: float,
) -> tuple[pipeline_pb2.DetectResponse, float]:
    total_frames = video_info["total_frames"]
    frame_indices = [max(0, t - 1), t, min(total_frames - 1, t + 1)]
    req = pipeline_pb2.DetectRequest(
        run_id=run_id,
        video_id=video_info["video_id"],
        zarr_path=video_info["zarr_path"],
        t=t,
        total_frames=total_frames,
        frame_indices=frame_indices,
    )
    async with sem:
        t0 = time.perf_counter()
        resp = await stub.Detect(req, timeout=timeout_s)
        elapsed = time.perf_counter() - t0

    if resp.run_id != run_id or resp.video_id != video_info["video_id"]:
        raise RuntimeError(
            f"DetectResponse mismatch for {video_info['video_id']} t={t}: "
            f"got run_id={resp.run_id!r}, video_id={resp.video_id!r}"
        )
    if int(resp.t) != t or int(resp.total_frames) != total_frames:
        raise RuntimeError(
            f"DetectResponse frame mismatch for {video_info['video_id']} t={t}: "
            f"got t={resp.t}, total_frames={resp.total_frames}"
        )
    if not resp.det_shard_path or not Path(resp.det_shard_path).is_file():
        raise FileNotFoundError(
            f"Detect shard missing for {video_info['video_id']} t={t}: {resp.det_shard_path!r}"
        )
    if not resp.feat_shard_path or not Path(resp.feat_shard_path).is_file():
        raise FileNotFoundError(
            f"Feature shard missing for {video_info['video_id']} t={t}: {resp.feat_shard_path!r}"
        )
    return resp, elapsed


async def _run_pipeline_for_videos(
    selected: list[dict[str, Any]],
    run_id: str,
    det_addr: str,
    track_addr: str,
    detect_concurrency: int,
    rpc_timeout_s: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[float]]:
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
    all_frame_latencies: list[float] = []

    try:
        for info in selected:
            vid = info["video_id"]
            total_frames = info["total_frames"]
            print(
                f"\n[load_gen] === Video {vid} | T={total_frames} shape={info['shape']} | "
                f"GT nodes={info['gt_nodes']} edges={info['gt_edges']} divs={info['gt_divisions']} ===",
                flush=True,
            )

            t_vid0 = time.perf_counter()
            t_det0 = time.perf_counter()
            tasks = [
                asyncio.create_task(_detect_one_frame(det_stub, sem, run_id, info, t, rpc_timeout_s))
                for t in range(total_frames)
            ]
            raw_results = await asyncio.gather(*tasks, return_exceptions=True)
            detect_wall_s = time.perf_counter() - t_det0

            failures = [
                (t, r) for t, r in enumerate(raw_results) if isinstance(r, BaseException)
            ]
            if failures:
                preview = "; ".join(f"t={t}: {err}" for t, err in failures[:5])
                raise RuntimeError(
                    f"Detection failed for {vid} on {len(failures)}/{total_frames} frames: {preview}"
                )

            frame_resps = [r[0] for r in raw_results]
            frame_lats = [float(r[1]) for r in raw_results]
            all_frame_latencies.extend(frame_lats)

            seen_ts = {int(r.t) for r in frame_resps}
            if seen_ts != set(range(total_frames)):
                raise RuntimeError(f"Incomplete frame set returned for {vid}: got {len(seen_ts)}/{total_frames}")

            det_shard_dirs = {str(Path(r.det_shard_path).parent) for r in frame_resps}
            feat_shard_dirs = {str(Path(r.feat_shard_path).parent) for r in frame_resps}
            if len(det_shard_dirs) != 1 or len(feat_shard_dirs) != 1:
                raise RuntimeError(
                    f"Shards for {vid} split across multiple dirs: "
                    f"det={sorted(det_shard_dirs)} feat={sorted(feat_shard_dirs)}"
                )
            det_shard_dir = next(iter(det_shard_dirs))
            feat_shard_dir = next(iter(feat_shard_dirs))
            total_dets = sum(int(r.num_detections) for r in frame_resps)
            dup_frames = sum(1 for r in frame_resps if r.dup_frame)

            print(
                f"[load_gen]   Detect OK: {total_frames} frames in {detect_wall_s:.2f}s "
                f"(p50={np.percentile(frame_lats, 50):.2f}s, p95={np.percentile(frame_lats, 95):.2f}s) | "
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
                "detect_wall_s": detect_wall_s,
                "detect_frame_p50_s": float(np.percentile(frame_lats, 50)),
                "detect_frame_p95_s": float(np.percentile(frame_lats, 95)),
                "detect_frame_mean_s": float(np.mean(frame_lats)),
                "detect_frame_max_s": float(np.max(frame_lats)),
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

    return video_metrics, parsed_graphs, all_frame_latencies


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
    rpc_timeout_s = float(os.environ.get("GRPC_RPC_TIMEOUT_S", "600"))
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

    video_metrics, parsed_graphs, frame_lats = asyncio.run(
        _run_pipeline_for_videos(
            selected=selected,
            run_id=run_id,
            det_addr=det_addr,
            track_addr=track_addr,
            detect_concurrency=detect_concurrency,
            rpc_timeout_s=rpc_timeout_s,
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
    report = {
        "run_id": run_id,
        "detector": detector_label,
        "tracker": trk_variant,
        "sample_seed": sample_seed,
        "selected_videos": selected_ids,
        "total_gt_divisions": total_gt_divs,
        "submission_csv": str(submission_csv),
        "submission_rows": n_csv_rows,
        "latency_summary": {
            "total_frames_detected": len(frame_lats),
            "detect_frame_p50_s": float(np.percentile(frame_lats, 50)),
            "detect_frame_p95_s": float(np.percentile(frame_lats, 95)),
            "detect_frame_mean_s": float(np.mean(frame_lats)),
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
        "artifacts": {
            "evaluation_md": str(out_md),
            "evaluation_summary_csv": str(out_summary_csv),
            "evaluation_per_video_csv": str(out_per_video_csv),
            "score_py_json": str(score_py_json),
        },
    }
    report_path = eval_dir / "run_report.json"
    _atomic_write_json(report, report_path)

    print("\n================ SMOKE RUN SUMMARY ================", flush=True)
    print(f"Run ID          : {run_id}", flush=True)
    print(f"Videos ({len(selected_ids)})      : {', '.join(selected_ids)} (GT divs={total_gt_divs})", flush=True)
    print(
        f"Detect frame    : p50={report['latency_summary']['detect_frame_p50_s']:.2f}s | "
        f"p95={report['latency_summary']['detect_frame_p95_s']:.2f}s | "
        f"mean={report['latency_summary']['detect_frame_mean_s']:.2f}s",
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
    print(f"Report saved    : {report_path}", flush=True)
    print("===================================================", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[load_gen] FATAL: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)