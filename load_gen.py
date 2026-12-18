"""Phase 1 load generator supporting closed_loop, poisson (open-loop), and trace replay.

Outputs under <OUTPUT_ROOT>/<run_id>/eval/:
  - window_metrics.csv
  - track_metrics.csv
  - dispatch_trace.csv (or TRACE_OUT_PATH)
  - run_report.json
  - score_py.json, evaluation_*.{csv,md} (when RUN_TRACKING=true and >=1 complete video)
Updates <OUTPUT_ROOT>/tracking_window_{runs.csv,aggregates.csv,aggregates.json} when scored.
"""
from __future__ import annotations

import asyncio
import csv
import json
import math
import os
import random
import subprocess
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

MAX_MSG_BYTES = int(os.environ.get("GRPC_MAX_MESSAGE_BYTES", str(64 * 1024 * 1024)))
CROSSCHECK_TOL = 1e-4


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _atomic_write_json(payload: Any, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(_json_sanitize(payload), indent=2), encoding="utf-8")
    os.replace(tmp, dst)


def _atomic_write_csv(rows: list[dict[str, Any]], dst: Path, fieldnames: list[str] | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}.{time.time_ns()}")
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
    os.replace(tmp, dst)


def _parse_bool(val: str | None, default: bool = False) -> bool:
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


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


def _pct_summary(values: list[float]) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return {"count": 0, "p50": None, "p95": None, "p99": None, "mean": None, "max": None}
    return {
        "count": int(fin.size),
        "p50": float(np.percentile(fin, 50)),
        "p95": float(np.percentile(fin, 95)),
        "p99": float(np.percentile(fin, 99)),
        "mean": float(np.mean(fin)),
        "max": float(np.max(fin)),
    }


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


def _count_gt_stats(gt_geff_path: Path) -> tuple[int, int, int]:
    """Read GT node/edge/division counts from a .geff zarr group."""
    g = zarr.open_group(str(gt_geff_path), mode="r")
    nodes = g["nodes"]
    edges = g["edges"]
    n_nodes = int(nodes["ids"].shape[0])
    edge_ids = np.asarray(edges["ids"][:])
    n_edges = int(edge_ids.shape[0]) if edge_ids.ndim >= 1 else 0
    if n_edges > 0 and edge_ids.ndim == 2:
        src = edge_ids[:, 0]
        _, counts = np.unique(src, return_counts=True)
        n_divs = int(np.sum(counts >= 2))
    else:
        n_divs = 0
    return n_nodes, n_edges, n_divs


def _discover_test_videos(data_root: Path) -> dict[str, dict[str, Any]]:
    """Discover annotated test videos under DATA_ROOT."""
    if not data_root.is_dir():
        raise FileNotFoundError(f"DATA_ROOT does not exist: {data_root}")
    found: dict[str, dict[str, Any]] = {}
    for zarr_dir in sorted(data_root.glob("*.zarr")):
        vid = zarr_dir.name[:-5]
        gt_geff = data_root / f"{vid}.geff"
        if not gt_geff.is_dir():
            continue
        store = zarr.open(str(zarr_dir), mode="r")
        if "0" not in store:
            continue
        shape = [int(s) for s in store["0"].shape]
        gt_nodes, gt_edges, gt_divs = _count_gt_stats(gt_geff)
        if gt_nodes <= 0 or gt_edges <= 0:
            continue
        found[vid] = {
            "video_id": vid,
            "zarr_path": str(zarr_dir),
            "gt_geff_path": str(gt_geff),
            "shape": shape,
            "total_frames": int(shape[0]),
            "gt_nodes": gt_nodes,
            "gt_edges": gt_edges,
            "gt_divisions": gt_divs,
        }
    return found


def _select_videos(
    catalog: dict[str, dict[str, Any]],
    num_videos: int,
    sample_seed: int,
    video_names_env: str,
) -> list[dict[str, Any]]:
    # VERIFY vs local load_gen.py if your selection filters videos differently
    if video_names_env.strip():
        requested = [v.strip() for v in video_names_env.split(",") if v.strip()]
        missing = [v for v in requested if v not in catalog]
        if missing:
            raise ValueError(f"VIDEO_NAMES not found/annotated in DATA_ROOT: {missing}")
        return [catalog[v] for v in requested]

    all_ids = sorted(catalog.keys())
    if len(all_ids) < num_videos:
        raise RuntimeError(
            f"Requested NUM_VIDEOS={num_videos}, but only {len(all_ids)} annotated videos exist."
        )
    rng = random.Random(sample_seed)
    chosen = sorted(rng.sample(all_ids, num_videos))
    return [catalog[v] for v in chosen]


# VERIFY vs local load_gen.py: exact .geff node/edge attribute layout if customized locally
def _verify_and_read_geff(geff_path: Path, video_id: str, total_frames: int) -> dict[str, Any]:
    if not geff_path.is_dir():
        raise FileNotFoundError(f"Predicted .geff directory missing for {video_id}: {geff_path}")
    g = zarr.open_group(str(geff_path), mode="r")
    nodes = g["nodes"]
    edges = g["edges"]

    ids = np.asarray(nodes["ids"][:], dtype=np.int64)
    props = nodes["props"]
    t = np.asarray(props["t"]["values"][:], dtype=np.int64)
    z = np.asarray(props["z"]["values"][:], dtype=np.float64)
    y = np.asarray(props["y"]["values"][:], dtype=np.float64)
    x = np.asarray(props["x"]["values"][:], dtype=np.float64)

    if ids.size != t.size or not (z.size == y.size == x.size == t.size):
        raise ValueError(f"Node array length mismatch in {geff_path}")
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"Duplicate node IDs in {geff_path}")
    if not (np.all(np.isfinite(z)) and np.all(np.isfinite(y)) and np.all(np.isfinite(x))):
        raise ValueError(f"Non-finite coordinates in {geff_path}")
    if t.size > 0 and (int(t.min()) < 0 or int(t.max()) >= total_frames):
        raise ValueError(f"Node time out of [0, {total_frames - 1}] in {geff_path}")

    edge_arr = np.asarray(edges["ids"][:], dtype=np.int64)
    if edge_arr.size == 0:
        edge_arr = np.zeros((0, 2), dtype=np.int64)
    elif edge_arr.ndim != 2 or edge_arr.shape[1] != 2:
        raise ValueError(f"Unexpected edge shape {edge_arr.shape} in {geff_path}")

    return {
        "video_id": video_id,
        "ids": ids,
        "t": t,
        "z": np.rint(z).astype(np.int64),
        "y": np.rint(y).astype(np.int64),
        "x": np.rint(x).astype(np.int64),
        "edges": edge_arr,
    }


# VERIFY vs local load_gen.py: exact 10-column header expected by your local eval/evaluate_all.py
def _write_submission_csv(parsed_graphs: list[dict[str, Any]], dst_csv: Path) -> int:
    dst_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = dst_csv.with_name(f"{dst_csv.name}.tmp.{os.getpid()}.{time.time_ns()}")
    row_id = 0
    with tmp_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "row_id",
            "dataset",
            "node_id",
            "parent_id",
            "t",
            "z",
            "y",
            "x",
            "edge_id",
            "track_id",
        ])
        for g in parsed_graphs:
            vid = g["video_id"]
            ids = g["ids"]
            parent_map: dict[int, int] = {}
            for src, dst in g["edges"]:
                parent_map[int(dst)] = int(src)
            idx_by_id = {int(nid): i for i, nid in enumerate(ids)}
            track_map: dict[int, int] = {}
            next_track = 0
            order = np.argsort(g["t"], kind="stable")
            for i in order:
                nid = int(ids[i])
                pid = parent_map.get(nid, -1)
                if pid in track_map:
                    tid = track_map[pid]
                else:
                    tid = next_track
                    next_track += 1
                track_map[nid] = tid
                writer.writerow([
                    row_id,
                    vid,
                    nid,
                    pid,
                    int(g["t"][i]),
                    int(g["z"][i]),
                    int(g["y"][i]),
                    int(g["x"][i]),
                    row_id if pid != -1 else -1,
                    tid,
                ])
                row_id += 1
    os.replace(tmp_csv, dst_csv)
    return row_id


# VERIFY vs local load_gen.py: exact env var names expected by your local /opt/eval/evaluate_all.py
def _run_evaluate_all(
    eval_venv_python: str,
    eval_script_path: str,
    data_root: Path,
    submissions_root: Path,
    eval_dir: Path,
    target_ids: list[str],
) -> tuple[dict[str, Any], Path]:
    print(f"\n[load_gen] Running patched evaluate_all.py inside {eval_venv_python}...", flush=True)
    out_summary_csv = eval_dir / "evaluation_summary_table.csv"
    out_per_video_csv = eval_dir / "evaluation_per_video_metrics.csv"
    out_md = eval_dir / "evaluation_results_summary.md"

    env = os.environ.copy()
    env.update({
        "INTERNET_AVAILABLE": "False",
        "GT_DIR": str(data_root),
        "ZARR_DIR": str(data_root),
        "SUBMISSIONS_ROOT": str(submissions_root),
        "FIJI_TRACKS_ROOT": "",
        "TARGET_DATASETS": ",".join(target_ids),
        "MAX_WORKERS": "1",
        "OUTPUT_DIR": str(eval_dir),
        "OUTPUT_SUMMARY_CSV": str(out_summary_csv),
        "OUTPUT_PER_VIDEO_CSV": str(out_per_video_csv),
        "OUTPUT_REPORT_MD": str(out_md),
    })
    proc = subprocess.run([eval_venv_python, eval_script_path], env=env, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"evaluate_all.py exited with code {proc.returncode}")
    if not out_summary_csv.is_file():
        raise FileNotFoundError(f"evaluate_all.py did not produce {out_summary_csv}")
    df = pd.read_csv(out_summary_csv)
    if df.empty:
        raise RuntimeError(f"Empty evaluation summary table: {out_summary_csv}")
    return df.iloc[0].to_dict(), out_md


# VERIFY vs local load_gen.py: exact score_dir signature / arguments in /opt/eval/tracker/score.py
def _run_score_py(
    eval_venv_python: str,
    tracks_dir: Path,
    gt_dir: Path,
    target_ids: list[str],
    out_json: Path,
) -> dict[str, Any]:
    print(f"\n[load_gen] Running tracker.score.score_dir() inside {eval_venv_python}...", flush=True)
    snippet = (
        "import json, sys; from pathlib import Path; "
        "sys.path.insert(0, '/opt/eval'); "
        "from tracker.score import score_dir; "
        "tracks_dir, gt_dir, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); "
        "names = json.loads(sys.argv[4]); "
        "summary, rows = score_dir(tracks_dir, gt_dir, names=names); "
        "payload = dict(summary); payload['per_video'] = rows; "
        "out_json.write_text(json.dumps(payload, indent=2), encoding='utf-8')"
    )
    proc = subprocess.run(
        [eval_venv_python, "-c", snippet, str(tracks_dir), str(gt_dir), str(out_json), json.dumps(target_ids)],
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"tracker.score.score_dir() exited with code {proc.returncode}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def _cross_check_scores(sp_summary: dict[str, Any], ev_row: dict[str, Any]) -> dict[str, Any]:
    mapping = {
        "score": (("score",), ("score", "aggregate_score")),
        "edge_jaccard": (("edge_jaccard",), ("edge_jaccard", "edge_j")),
        "division_jaccard": (("division_jaccard",), ("division_jaccard", "division_j", "div_j")),
    }
    deltas: dict[str, float | None] = {}
    for label, (sp_keys, ev_keys) in mapping.items():
        sv = _pick_metric(sp_summary, sp_keys)
        ev = _pick_metric(ev_row, ev_keys)
        if math.isfinite(sv) and math.isfinite(ev):
            d = abs(sv - ev)
            deltas[label] = d
            if d > CROSSCHECK_TOL:
                raise AssertionError(
                    f"Cross-check failed for {label}: score.py={sv} vs evaluate_all.py={ev} "
                    f"(|Δ|={d} > {CROSSCHECK_TOL})"
                )
        else:
            deltas[label] = None
    return {"tolerance": CROSSCHECK_TOL, "deltas": deltas, "passed": True}


def _update_tracking_window_aggregates(output_root: Path, run_row: dict[str, Any]) -> dict[str, Any]:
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
    tmp_runs = runs_csv.with_name(f"{runs_csv.name}.tmp.{os.getpid()}.{time.time_ns()}")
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
            if col in grp.columns:
                stats = _finite_stats(grp[col].astype(float).tolist())
            else:
                stats = {"mean": None, "min": None, "max": None}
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
            if col in grp.columns:
                stats = _finite_stats(grp[col].astype(float).tolist())
            else:
                stats = {"mean": None}
            entry[f"{col}_mean"] = stats["mean"]
        by_track_window.append(entry)

    agg_df = pd.DataFrame(by_pair)
    tmp_agg_csv = agg_csv.with_name(f"{agg_csv.name}.tmp.{os.getpid()}.{time.time_ns()}")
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


def _build_dispatch_schedule(
    selected: list[dict[str, Any]],
    window_size: int,
    window_order: str,
    dispatch_mode: str,
    arrival_rate_wps: float,
    poisson_seed: int,
    max_windows: int,
    warmup_windows: int,
    trace_in_path: str,
) -> list[dict[str, Any]]:
    if dispatch_mode == "trace":
        if not trace_in_path:
            raise ValueError("TRACE_IN_PATH must be set when DISPATCH_MODE=trace")
        df = pd.read_csv(trace_in_path)
        req_cols = {"video_id", "window_id", "t_start", "t_end", "scheduled_offset_s"}
        missing = req_cols - set(df.columns)
        if missing:
            raise ValueError(f"TRACE_IN_PATH missing required columns: {sorted(missing)}")
        by_vid = {v["video_id"]: v for v in selected}
        schedule: list[dict[str, Any]] = []
        for idx, row in df.reset_index(drop=True).iterrows():
            vid = str(row["video_id"])
            if vid not in by_vid:
                raise ValueError(f"Trace video_id '{vid}' not present in selected videos {sorted(by_vid)}")
            is_wu = bool(row["is_warmup"]) if "is_warmup" in df.columns else (idx < warmup_windows)
            schedule.append({
                "seq_idx": int(idx),
                "video_id": vid,
                "window_id": int(row["window_id"]),
                "t_start": int(row["t_start"]),
                "t_end": int(row["t_end"]),
                "scheduled_offset_s": float(row["scheduled_offset_s"]),
                "is_warmup": is_wu,
            })
        return schedule

    items: list[dict[str, Any]] = []
    for info in selected:
        for win_id, t_start, t_end in _build_windows(info["total_frames"], window_size):
            items.append({
                "video_id": info["video_id"],
                "window_id": int(win_id),
                "t_start": int(t_start),
                "t_end": int(t_end),
            })

    if window_order == "shuffled":
        rng_ord = random.Random(poisson_seed + 17)
        rng_ord.shuffle(items)
    elif window_order != "by_video":
        raise ValueError(f"Invalid WINDOW_ORDER='{window_order}'; expected 'by_video' or 'shuffled'")

    if max_windows > 0:
        items = items[:max_windows]

    if dispatch_mode == "poisson":
        if arrival_rate_wps <= 0:
            raise ValueError(f"ARRIVAL_RATE_WPS must be > 0 in poisson mode, got {arrival_rate_wps}")
        np_rng = np.random.default_rng(poisson_seed)
        inter = np_rng.exponential(scale=1.0 / arrival_rate_wps, size=len(items))
        offsets = np.cumsum(inter) - inter[0]
    elif dispatch_mode == "closed_loop":
        offsets = np.zeros(len(items), dtype=np.float64)
    else:
        raise ValueError(f"Invalid DISPATCH_MODE='{dispatch_mode}'; expected closed_loop, poisson, or trace")

    schedule = []
    for idx, item in enumerate(items):
        schedule.append({
            "seq_idx": int(idx),
            "video_id": item["video_id"],
            "window_id": item["window_id"],
            "t_start": item["t_start"],
            "t_end": item["t_end"],
            "scheduled_offset_s": float(offsets[idx]),
            "is_warmup": idx < warmup_windows,
        })
    return schedule


async def _detect_one_window(
    stub: pipeline_pb2_grpc.CellDetectionStub,
    sem: asyncio.Semaphore | None,
    run_id: str,
    video_info: dict[str, Any],
    sched: dict[str, Any],
    t_origin: float,
    timeout_s: float,
    slo_target_s: float,
    is_open_loop: bool,
) -> dict[str, Any]:
    seq_idx = int(sched["seq_idx"])
    vid = video_info["video_id"]
    window_id = int(sched["window_id"])
    t_start = int(sched["t_start"])
    t_end = int(sched["t_end"])
    total_frames = int(video_info["total_frames"])
    expected_targets = list(range(t_start, t_end + 1))
    frame_indices = [max(0, t_start - 1)] + expected_targets + [min(total_frames - 1, t_end + 1)]
    request_id = f"{run_id}_{seq_idx:05d}_{vid}_w{window_id}"

    req = pipeline_pb2.DetectRequest(
        run_id=run_id,
        video_id=vid,
        zarr_path=video_info["zarr_path"],
        window_id=window_id,
        t_start=t_start,
        t_end=t_end,
        total_frames=total_frames,
        frame_indices=frame_indices,
        request_id=request_id,
    )

    row: dict[str, Any] = {
        "seq_idx": seq_idx,
        "request_id": request_id,
        "video_id": vid,
        "window_id": window_id,
        "t_start": t_start,
        "t_end": t_end,
        "is_warmup": bool(sched["is_warmup"]),
        "status": "error",
        "error_code": "",
        "error_detail": "",
        "scheduled_offset_s": float(sched["scheduled_offset_s"]),
        "actual_send_offset_s": float("nan"),
        "send_lag_s": float("nan"),
        "client_latency_s": float("nan"),
        "queue_wait_s": float("nan"),
        "io_read_s": float("nan"),
        "infer_s": float("nan"),
        "io_write_s": float("nan"),
        "server_total_s": float("nan"),
        "overhead_s": float("nan"),
        "pod_name": "",
        "num_detections": 0,
        "dup_frames": 0,
        "within_slo": False,
        "_shards": [],
        "_send_mono": float("nan"),
        "_done_mono": float("nan"),
    }

    async def _invoke() -> None:
        t_send = time.perf_counter()
        row["_send_mono"] = t_send
        row["actual_send_offset_s"] = t_send - t_origin
        row["send_lag_s"] = (
            (t_send - (t_origin + float(sched["scheduled_offset_s"]))) if is_open_loop else 0.0
        )
        try:
            resp = await stub.Detect(req, timeout=timeout_s)
            t_done = time.perf_counter()
            row["_done_mono"] = t_done
            elapsed = t_done - t_send
            row["client_latency_s"] = elapsed

            returned_ts = [int(s.t) for s in resp.shards]
            if (
                resp.run_id != run_id
                or resp.video_id != vid
                or int(resp.window_id) != window_id
                or returned_ts != expected_targets
                or any((not s.det_shard_path or not s.feat_shard_path) for s in resp.shards)
            ):
                row["status"] = "error"
                row["error_code"] = "BAD_RESPONSE"
                row["error_detail"] = (
                    f"Mismatch: got vid={resp.video_id} win={resp.window_id} ts={returned_ts}"
                )
                return

            q_w = float(resp.queue_wait_s)
            io_r = float(resp.io_read_s)
            inf_s = float(resp.infer_s)
            io_w = float(resp.io_write_s)
            srv_tot = float(resp.server_total_s)

            row.update({
                "status": "ok",
                "pod_name": str(resp.pod_name),
                "queue_wait_s": q_w,
                "io_read_s": io_r,
                "infer_s": inf_s,
                "io_write_s": io_w,
                "server_total_s": srv_tot,
                "overhead_s": elapsed - srv_tot,
                "num_detections": sum(int(s.num_detections) for s in resp.shards),
                "dup_frames": sum(1 for s in resp.shards if s.dup_frame),
                "within_slo": elapsed <= slo_target_s,
                "_shards": list(resp.shards),
            })
        except grpc.aio.AioRpcError as exc:
            row["_done_mono"] = time.perf_counter()
            row["client_latency_s"] = row["_done_mono"] - t_send
            code_name = exc.code().name if exc.code() is not None else "RPC_ERROR"
            row["status"] = "timeout" if code_name == "DEADLINE_EXCEEDED" else "error"
            row["error_code"] = code_name
            row["error_detail"] = str(exc.details() or exc)
        except Exception as exc:
            row["_done_mono"] = time.perf_counter()
            row["client_latency_s"] = row["_done_mono"] - t_send
            row["status"] = "error"
            row["error_code"] = type(exc).__name__
            row["error_detail"] = str(exc)

    if sem is not None:
        async with sem:
            await _invoke()
    else:
        await _invoke()
    return row


async def _track_one_video(
    stub: pipeline_pb2_grpc.CellTrackingStub,
    run_id: str,
    info: dict[str, Any],
    shards: list[Any],
    detect_wall_s: float,
    first_sched_mono: float,
    timeout_s: float,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    vid = info["video_id"]
    total_frames = int(info["total_frames"])
    det_shard_dirs = {str(Path(s.det_shard_path).parent) for s in shards}
    feat_shard_dirs = {str(Path(s.feat_shard_path).parent) for s in shards}
    total_dets = sum(int(s.num_detections) for s in shards)
    dup_frames = sum(1 for s in shards if s.dup_frame)

    trow: dict[str, Any] = {
        "video_id": vid,
        "status": "error",
        "error_code": "",
        "error_detail": "",
        "pod_name": "",
        "total_frames": total_frames,
        "num_detections": total_dets,
        "dup_frames": dup_frames,
        "pred_nodes": 0,
        "pred_edges": 0,
        "detect_wall_s": detect_wall_s,
        "queue_wait_s": float("nan"),
        "read_s": float("nan"),
        "link_s": float("nan"),
        "assemble_s": float("nan"),
        "track_s": float("nan"),
        "write_s": float("nan"),
        "server_total_s": float("nan"),
        "track_rpc_s": float("nan"),
        "e2e_s": float("nan"),
        "geff_path": "",
        "timing_json_path": "",
    }

    if len(det_shard_dirs) != 1 or len(feat_shard_dirs) != 1:
        trow["error_code"] = "BAD_SHARD_DIRS"
        trow["error_detail"] = f"det={sorted(det_shard_dirs)} feat={sorted(feat_shard_dirs)}"
        return trow, None

    req = pipeline_pb2.TrackRequest(
        run_id=run_id,
        video_id=vid,
        total_frames=total_frames,
        det_shard_dir=next(iter(det_shard_dirs)),
        feat_shard_dir=next(iter(feat_shard_dirs)),
    )
    t0 = time.perf_counter()
    try:
        resp = await stub.Track(req, timeout=timeout_s)
        t_done = time.perf_counter()
        if resp.run_id != run_id or resp.video_id != vid:
            raise RuntimeError(f"TrackResponse mismatch: got {resp.run_id}/{resp.video_id}")
        geff_path = Path(resp.geff_path)
        parsed = _verify_and_read_geff(geff_path, vid, total_frames)
        trow.update({
            "status": "ok",
            "pod_name": str(resp.pod_name),
            "pred_nodes": int(resp.num_nodes),
            "pred_edges": int(resp.num_edges),
            "queue_wait_s": float(resp.queue_wait_s),
            "read_s": float(resp.read_s),
            "link_s": float(resp.link_s),
            "assemble_s": float(resp.assemble_s),
            "track_s": float(resp.track_s),
            "write_s": float(resp.write_s),
            "server_total_s": float(resp.server_total_s),
            "track_rpc_s": t_done - t0,
            "e2e_s": t_done - first_sched_mono,
            "geff_path": str(geff_path),
            "timing_json_path": str(resp.timing_json_path),
        })
        print(
            f"[load_gen]   Track OK ({vid}): pod={trow['pod_name']} nodes={trow['pred_nodes']} "
            f"edges={trow['pred_edges']} | q={trow['queue_wait_s']:.2f}s read={trow['read_s']:.2f}s "
            f"link={trow['link_s']:.2f}s track={trow['track_s']:.2f}s write={trow['write_s']:.2f}s "
            f"| e2e={trow['e2e_s']:.2f}s",
            flush=True,
        )
        return trow, parsed
    except grpc.aio.AioRpcError as exc:
        t_done = time.perf_counter()
        code_name = exc.code().name if exc.code() is not None else "RPC_ERROR"
        trow["status"] = "timeout" if code_name == "DEADLINE_EXCEEDED" else "error"
        trow["error_code"] = code_name
        trow["error_detail"] = str(exc.details() or exc)
        trow["track_rpc_s"] = t_done - t0
        trow["e2e_s"] = t_done - first_sched_mono
        print(f"[load_gen]   Track FAIL ({vid}): {code_name} {trow['error_detail']}", flush=True)
        return trow, None
    except Exception as exc:
        t_done = time.perf_counter()
        trow["status"] = "error"
        trow["error_code"] = type(exc).__name__
        trow["error_detail"] = str(exc)
        trow["track_rpc_s"] = t_done - t0
        trow["e2e_s"] = t_done - first_sched_mono
        print(f"[load_gen]   Track FAIL ({vid}): {trow['error_code']} {trow['error_detail']}", flush=True)
        return trow, None


async def main() -> None:
    det_addr = os.environ.get("DETECTION_ADDR", "dns:///cell-detection:50051")
    track_addr = os.environ.get("TRACKING_ADDR", "dns:///cell-tracking:50051")
    data_root = Path(os.environ.get("DATA_ROOT", "/mnt/data/biohub_working/split_dataset/test"))
    output_root = Path(os.environ.get("OUTPUT_ROOT", "/mnt/data/pipeline_outputs"))

    det_model_name = os.environ.get("DET_MODEL_NAME", "temporal_diff+erode")
    det_model_version = os.environ.get("DET_MODEL_VERSION", "small")
    trk_variant = os.environ.get("TRK_VARIANT", "v4")

    eval_venv_python = os.environ.get("EVAL_VENV_PYTHON", "/opt/eval-venv/bin/python")
    eval_script_path = os.environ.get("EVAL_SCRIPT_PATH", "/opt/eval/evaluate_all.py")

    window_size = int(os.environ.get("WINDOW_SIZE", "1"))
    if window_size < 1:
        raise ValueError(f"WINDOW_SIZE must be >= 1, got {window_size}")
    track_window_size = os.environ.get("TRACK_WINDOW_SIZE", "full").strip() or "full"

    dispatch_mode = os.environ.get("DISPATCH_MODE", "closed_loop").strip().lower()
    window_order = os.environ.get("WINDOW_ORDER", "by_video").strip().lower()
    arrival_rate_wps = float(os.environ.get("ARRIVAL_RATE_WPS", "0.0"))
    poisson_seed = int(os.environ.get("POISSON_SEED", "8001"))
    max_windows = int(os.environ.get("MAX_WINDOWS", "0"))
    warmup_windows = int(os.environ.get("WARMUP_WINDOWS", "0"))
    run_tracking = _parse_bool(os.environ.get("RUN_TRACKING"), default=True)
    slo_target_s = float(os.environ.get("SLO_TARGET_S", "30.0"))
    detect_concurrency = int(os.environ.get("DETECT_CONCURRENCY", "4"))
    rpc_timeout_s = float(os.environ.get("GRPC_RPC_TIMEOUT_S", os.environ.get("RPC_TIMEOUT_S", "1800")))
    trace_in_path = os.environ.get("TRACE_IN_PATH", "").strip()
    trace_out_env = os.environ.get("TRACE_OUT_PATH", "").strip()

    num_videos = int(os.environ.get("NUM_VIDEOS", "5"))
    sample_seed = int(os.environ.get("SAMPLE_SEED", "8001"))
    video_names_env = os.environ.get("VIDEO_NAMES", "")

    run_id = os.environ.get("RUN_ID", "").strip() or (
        f"{dispatch_mode}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    )
    run_dir = output_root / run_id
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    trace_out_path = Path(trace_out_env) if trace_out_env else (eval_dir / "dispatch_trace.csv")

    catalog = _discover_test_videos(data_root)
    selected = _select_videos(catalog, num_videos, sample_seed, video_names_env)
    info_by_vid = {v["video_id"]: v for v in selected}
    selected_ids = [v["video_id"] for v in selected]
    total_gt_divs = sum(int(v["gt_divisions"]) for v in selected)

    schedule = _build_dispatch_schedule(
        selected=selected,
        window_size=window_size,
        window_order=window_order,
        dispatch_mode=dispatch_mode,
        arrival_rate_wps=arrival_rate_wps,
        poisson_seed=poisson_seed,
        max_windows=max_windows,
        warmup_windows=warmup_windows,
        trace_in_path=trace_in_path,
    )
    _atomic_write_csv(
        schedule,
        trace_out_path,
        ["seq_idx", "video_id", "window_id", "t_start", "t_end", "scheduled_offset_s", "is_warmup"],
    )

    # Track which windows belong to each video in the scheduled plan
    expected_full_frames: dict[str, set[int]] = {
        vid: set(range(info_by_vid[vid]["total_frames"])) for vid in selected_ids
    }
    scheduled_frames_by_vid: dict[str, set[int]] = {vid: set() for vid in selected_ids}
    for s in schedule:
        scheduled_frames_by_vid[s["video_id"]].update(range(s["t_start"], s["t_end"] + 1))

    print(
        f"[load_gen] run_id={run_id} | mode={dispatch_mode} order={window_order} "
        f"rate={arrival_rate_wps} wps | det_W={window_size} track_W={track_window_size} "
        f"windows={len(schedule)} warmup={warmup_windows} run_tracking={run_tracking} "
        f"slo={slo_target_s}s timeout={rpc_timeout_s}s",
        flush=True,
    )
    print(
        f"[load_gen] Selected {len(selected_ids)} videos (seed={sample_seed}, GT divs={total_gt_divs}): "
        f"{', '.join(selected_ids)}",
        flush=True,
    )

    channel_opts = [
        ("grpc.lb_policy_name", "round_robin"),
        ("grpc.dns_min_time_between_resolutions_ms", 1000),
        ("grpc.keepalive_time_ms", 60000),
        ("grpc.keepalive_timeout_ms", 20000),
        ("grpc.keepalive_permit_without_calls", 0),
        ("grpc.http2.max_pings_without_data", 0),
        ("grpc.max_send_message_length", MAX_MSG_BYTES),
        ("grpc.max_receive_message_length", MAX_MSG_BYTES),
    ]
    det_channel = grpc.aio.insecure_channel(det_addr, options=channel_opts)
    track_channel = grpc.aio.insecure_channel(track_addr, options=channel_opts)
    det_stub = pipeline_pb2_grpc.CellDetectionStub(det_channel)
    track_stub = pipeline_pb2_grpc.CellTrackingStub(track_channel)

    is_open_loop = dispatch_mode in {"poisson", "trace"}
    sem = None if is_open_loop else asyncio.Semaphore(detect_concurrency)

    ok_shards_by_vid: dict[str, dict[int, Any]] = {vid: {} for vid in selected_ids}
    first_sched_mono_by_vid: dict[str, float] = {}
    last_done_mono_by_vid: dict[str, float] = {}
    video_failed: set[str] = set()
    track_triggered: set[str] = set()
    track_tasks: list[asyncio.Task] = []
    detect_tasks: list[asyncio.Task] = []

    run_start_epoch = time.time()
    t_origin = time.perf_counter()

    try:
        for sched in schedule:
            vid = sched["video_id"]
            if is_open_loop:
                target_mono = t_origin + float(sched["scheduled_offset_s"])
                delay = target_mono - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
                sched_mono = target_mono
            else:
                sched_mono = time.perf_counter()

            first_sched_mono_by_vid.setdefault(vid, sched_mono)
            task = asyncio.create_task(
                _detect_one_window(
                    det_stub,
                    sem,
                    run_id,
                    info_by_vid[vid],
                    sched,
                    t_origin,
                    rpc_timeout_s,
                    slo_target_s,
                    is_open_loop,
                )
            )
            detect_tasks.append(task)

        window_rows: list[dict[str, Any]] = []
        for done_task in asyncio.as_completed(detect_tasks):
            row = await done_task
            vid = row["video_id"]
            shards = row.pop("_shards")
            _send_mono = row.pop("_send_mono")
            done_mono = row.pop("_done_mono")
            if math.isfinite(done_mono):
                last_done_mono_by_vid[vid] = max(last_done_mono_by_vid.get(vid, done_mono), done_mono)
            window_rows.append(row)

            if row["status"] == "ok":
                for s in shards:
                    ok_shards_by_vid[vid][int(s.t)] = s
            else:
                video_failed.add(vid)

            # Fire Track asynchronously as soon as all T frames of a video succeed
            if (
                run_tracking
                and vid not in track_triggered
                and vid not in video_failed
                and set(ok_shards_by_vid[vid].keys()) == expected_full_frames[vid]
            ):
                track_triggered.add(vid)
                ordered_shards = [
                    ok_shards_by_vid[vid][t] for t in sorted(ok_shards_by_vid[vid].keys())
                ]
                detect_wall_s = last_done_mono_by_vid[vid] - first_sched_mono_by_vid[vid]
                track_tasks.append(
                    asyncio.create_task(
                        _track_one_video(
                            track_stub,
                            run_id,
                            info_by_vid[vid],
                            ordered_shards,
                            detect_wall_s,
                            first_sched_mono_by_vid[vid],
                            rpc_timeout_s,
                        )
                    )
                )

        track_rows: list[dict[str, Any]] = []
        parsed_graphs: list[dict[str, Any]] = []
        complete_ids: list[str] = []
        if track_tasks:
            track_results = await asyncio.gather(*track_tasks)
            for trow, parsed in track_results:
                track_rows.append(trow)
                if trow["status"] == "ok" and parsed is not None:
                    parsed_graphs.append(parsed)
                    complete_ids.append(trow["video_id"])
    finally:
        await det_channel.close()
        await track_channel.close()

    run_end_epoch = time.time()
    total_wall_s = run_end_epoch - run_start_epoch

    window_rows.sort(key=lambda r: int(r["seq_idx"]))
    win_cols = [
        "seq_idx",
        "request_id",
        "video_id",
        "window_id",
        "t_start",
        "t_end",
        "is_warmup",
        "status",
        "error_code",
        "error_detail",
        "scheduled_offset_s",
        "actual_send_offset_s",
        "send_lag_s",
        "client_latency_s",
        "queue_wait_s",
        "io_read_s",
        "infer_s",
        "io_write_s",
        "server_total_s",
        "overhead_s",
        "pod_name",
        "num_detections",
        "dup_frames",
        "within_slo",
    ]
    window_csv = eval_dir / "window_metrics.csv"
    _atomic_write_csv(window_rows, window_csv, win_cols)

    track_cols = [
        "video_id",
        "status",
        "error_code",
        "error_detail",
        "pod_name",
        "total_frames",
        "num_detections",
        "dup_frames",
        "pred_nodes",
        "pred_edges",
        "detect_wall_s",
        "queue_wait_s",
        "read_s",
        "link_s",
        "assemble_s",
        "track_s",
        "write_s",
        "server_total_s",
        "track_rpc_s",
        "e2e_s",
        "geff_path",
        "timing_json_path",
    ]
    track_csv = eval_dir / "track_metrics.csv"
    _atomic_write_csv(track_rows, track_csv, track_cols)

    non_warmup = [r for r in window_rows if not r["is_warmup"]]
    non_warmup_ok = [r for r in non_warmup if r["status"] == "ok"]
    failed_or_timed_out = [r for r in non_warmup if r["status"] != "ok"]
    slo_pass = sum(1 for r in non_warmup if r["within_slo"])
    slo_attainment_pct = (100.0 * slo_pass / len(non_warmup)) if non_warmup else None

    if len(non_warmup) >= 2:
        span_send = max(r["actual_send_offset_s"] for r in non_warmup if math.isfinite(r["actual_send_offset_s"])) - min(
            r["actual_send_offset_s"] for r in non_warmup if math.isfinite(r["actual_send_offset_s"])
        )
        achieved_wps = len(non_warmup) / max(span_send, 1e-6)
    else:
        achieved_wps = None

    completed_wps = len(non_warmup_ok) / max(total_wall_s, 1e-6)
    per_pod_counts = dict(sorted(Counter(r["pod_name"] for r in non_warmup_ok if r["pod_name"]).items()))
    all_per_pod_counts = dict(sorted(Counter(r["pod_name"] for r in window_rows if r["status"] == "ok" and r["pod_name"]).items()))

    breakdown = {
        field: _pct_summary([float(r[field]) for r in non_warmup_ok])
        for field in (
            "send_lag_s",
            "client_latency_s",
            "queue_wait_s",
            "io_read_s",
            "infer_s",
            "io_write_s",
            "server_total_s",
            "overhead_s",
        )
    }

    sp_summary: dict[str, Any] | None = None
    ev_row: dict[str, Any] | None = None
    crosscheck: dict[str, Any] | None = None
    submission_csv_path: str | None = None
    n_csv_rows = 0
    out_md_path: str | None = None
    tracking_window_aggs: dict[str, Any] | None = None

    if run_tracking and complete_ids:
        complete_ids_sorted = sorted(complete_ids)
        parsed_graphs.sort(key=lambda g: g["video_id"])
        submissions_root = run_dir / "submissions"
        submission_csv = submissions_root / f"{det_model_name}@{det_model_version}" / trk_variant / "submission.csv"
        n_csv_rows = _write_submission_csv(parsed_graphs, submission_csv)
        submission_csv_path = str(submission_csv)
        print(f"\n[load_gen] Wrote {n_csv_rows} rows -> {submission_csv}", flush=True)

        tracks_dir = run_dir / "tracks"
        score_json_path = eval_dir / "score_py.json"
        ev_row, out_md = _run_evaluate_all(
            eval_venv_python,
            eval_script_path,
            data_root,
            submissions_root,
            eval_dir,
            complete_ids_sorted,
        )
        out_md_path = str(out_md)
        sp_summary = _run_score_py(
            eval_venv_python,
            tracks_dir,
            data_root,
            complete_ids_sorted,
            score_json_path,
        )
        crosscheck = _cross_check_scores(sp_summary, ev_row)

        ok_track_rows = [r for r in track_rows if r["status"] == "ok"]
        win_ok_lats = [float(r["client_latency_s"]) for r in non_warmup_ok if math.isfinite(r["client_latency_s"])]
        total_det_wall = sum(float(r["detect_wall_s"]) for r in ok_track_rows)
        total_frames_ok = sum(int(r["total_frames"]) for r in ok_track_rows)
        amortized_frame_s = total_det_wall / max(total_frames_ok, 1)

        run_window_row = {
            "run_id": run_id,
            "det_window_size": window_size,
            "track_window_size": track_window_size,
            "num_videos": len(complete_ids_sorted),
            "selected_videos": ",".join(complete_ids_sorted),
            "total_gt_divisions": sum(int(info_by_vid[v]["gt_divisions"]) for v in complete_ids_sorted),
            "score_py_score": _pick_metric(sp_summary, ("score",)),
            "score_py_edge_jaccard": _pick_metric(sp_summary, ("edge_jaccard",)),
            "score_py_adj_edge_jaccard": _pick_metric(sp_summary, ("adj_edge_jaccard",)),
            "score_py_division_jaccard": _pick_metric(sp_summary, ("division_jaccard",)),
            "score_py_node_recall": _pick_metric(sp_summary, ("node_recall",)),
            "eval_all_score": _pick_metric(ev_row, ("score", "aggregate_score")),
            "eval_all_edge_jaccard": _pick_metric(ev_row, ("edge_jaccard", "edge_j")),
            "eval_all_division_jaccard": _pick_metric(ev_row, ("division_jaccard", "division_j", "div_j")),
            "detect_window_p50_s": float(np.percentile(win_ok_lats, 50)) if win_ok_lats else float("nan"),
            "detect_window_p95_s": float(np.percentile(win_ok_lats, 95)) if win_ok_lats else float("nan"),
            "detect_amortized_frame_s": amortized_frame_s,
            "track_s_mean": float(np.mean([float(r["track_s"]) for r in ok_track_rows])),
            "e2e_s_mean": float(np.mean([float(r["e2e_s"]) for r in ok_track_rows])),
        }
        tracking_window_aggs = _update_tracking_window_aggregates(output_root, run_window_row)
    else:
        reason = "RUN_TRACKING=false" if not run_tracking else "no complete tracked videos"
        print(f"\n[load_gen] Skipping scoring ({reason}).", flush=True)

    ok_tracks = [r for r in track_rows if r["status"] == "ok"]
    report = {
        "run_id": run_id,
        "run_start_epoch": run_start_epoch,
        "run_end_epoch": run_end_epoch,
        "total_wall_s": total_wall_s,
        "dispatch_mode": dispatch_mode,
        "window_order": window_order,
        "target_arrival_rate_wps": arrival_rate_wps if dispatch_mode == "poisson" else None,
        "achieved_wps": achieved_wps,
        "completed_wps": completed_wps,
        "poisson_seed": poisson_seed,
        "window_size": window_size,
        "track_window_size": track_window_size,
        "detector": f"{det_model_name}@{det_model_version}",
        "tracker": trk_variant,
        "sample_seed": sample_seed,
        "selected_videos": selected_ids,
        "complete_videos": sorted(complete_ids),
        "failed_videos": sorted(video_failed),
        "total_gt_divisions": total_gt_divs,
        "dispatched_windows_total": len(window_rows),
        "warmup_windows": sum(1 for r in window_rows if r["is_warmup"]),
        "non_warmup_dispatched": len(non_warmup),
        "non_warmup_ok": len(non_warmup_ok),
        "failed_or_timed_out": len(failed_or_timed_out),
        "slo_target_s": slo_target_s,
        "slo_attainment_pct": slo_attainment_pct,
        "per_pod_counts_non_warmup": per_pod_counts,
        "per_pod_counts_all": all_per_pod_counts,
        "detect_breakdown": breakdown,
        "track_summary": {
            "completed": len(ok_tracks),
            "read_s": _pct_summary([float(r["read_s"]) for r in ok_tracks]),
            "track_s": _pct_summary([float(r["track_s"]) for r in ok_tracks]),
            "write_s": _pct_summary([float(r["write_s"]) for r in ok_tracks]),
            "queue_wait_s": _pct_summary([float(r["queue_wait_s"]) for r in ok_tracks]),
            "e2e_s": _pct_summary([float(r["e2e_s"]) for r in ok_tracks]),
        },
        "submission_csv": submission_csv_path,
        "submission_rows": n_csv_rows,
        "score_py_summary": sp_summary,
        "evaluate_all_summary": ev_row,
        "cross_check": crosscheck,
        "tracking_window_aggregates": tracking_window_aggs,
        "artifacts": {
            "window_metrics_csv": str(window_csv),
            "track_metrics_csv": str(track_csv),
            "dispatch_trace_csv": str(trace_out_path),
            "evaluation_md": out_md_path,
            "run_report_json": str(eval_dir / "run_report.json"),
        },
    }
    report_path = eval_dir / "run_report.json"
    _atomic_write_json(report, report_path)

    cl = breakdown["client_latency_s"]
    qw = breakdown["queue_wait_s"]
    inf = breakdown["infer_s"]
    print("\n================ PHASE 1 RUN SUMMARY ================", flush=True)
    print(f"Run ID          : {run_id} | mode={dispatch_mode} | det_W={window_size} track_W={track_window_size}", flush=True)
    print(f"Videos          : selected={len(selected_ids)} complete={len(complete_ids)} failed={len(video_failed)}", flush=True)
    print(
        f"Windows         : non_warmup={len(non_warmup)} ok={len(non_warmup_ok)} "
        f"fail/timeout={len(failed_or_timed_out)} | achieved={achieved_wps} wps",
        flush=True,
    )
    print(f"SLO ({slo_target_s}s)     : {slo_attainment_pct:.2f}%" if slo_attainment_pct is not None else "SLO             : N/A", flush=True)
    print(f"Per-pod counts  : {per_pod_counts}", flush=True)
    print(
        f"Client latency  : p50={cl['p50']} | p95={cl['p95']} | p99={cl['p99']} | max={cl['max']}",
        flush=True,
    )
    print(
        f"Queue wait      : p50={qw['p50']} | p95={qw['p95']} | infer p50={inf['p50']} | p95={inf['p95']}",
        flush=True,
    )
    if sp_summary is not None and ev_row is not None:
        print(
            f"score.py        : score={sp_summary.get('score')} | edge_j={sp_summary.get('edge_jaccard')} | "
            f"div_j={sp_summary.get('division_jaccard')} | node_recall={sp_summary.get('node_recall')}",
            flush=True,
        )
        print(
            f"Cross-check Δ   : {crosscheck['deltas']} (tol={CROSSCHECK_TOL}) — PASS",
            flush=True,
        )
    print(f"Report saved    : {report_path}", flush=True)
    print("=====================================================", flush=True)


if __name__ == "__main__":
    asyncio.run(main())