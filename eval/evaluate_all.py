"""Patched offline evaluator for /opt/eval-venv (fail-loud, scoped, no runtime clone/pip).

Supports env overrides for GT_DIR, ZARR_DIR, SUBMISSIONS_ROOT, FIJI_TRACKS_ROOT ("" disables),
OUTPUT_MD, OUTPUT_SUMMARY_CSV, OUTPUT_PER_VIDEO_CSV, MAX_WORKERS, INTERNET_AVAILABLE,
TARGET_DATASETS, FIXED_THRESHOLD_T, MAX_PARENT_CHILD_DIST_UM, MAX_DISTANCE, and
COMPETITION_REPO_DIR.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import zarr

# --- Environment Configuration ---
GT_DIR = Path(os.environ.get("GT_DIR", "/mnt/data/biohub_working/split_dataset/test"))
ZARR_DIR = Path(os.environ.get("ZARR_DIR", str(GT_DIR)))
SUBMISSIONS_ROOT = Path(os.environ.get("SUBMISSIONS_ROOT", "/mnt/data/submissions"))
_FIJI_RAW = os.environ.get("FIJI_TRACKS_ROOT", "").strip()
FIJI_TRACKS_ROOT = Path(_FIJI_RAW) if _FIJI_RAW else None

OUTPUT_MD = Path(os.environ.get("OUTPUT_MD", "/mnt/data/evaluation_results_summary.md"))
OUTPUT_SUMMARY_CSV = Path(
    os.environ.get("OUTPUT_SUMMARY_CSV", "/mnt/data/evaluation_summary_table.csv")
)
OUTPUT_PER_VIDEO_CSV = Path(
    os.environ.get("OUTPUT_PER_VIDEO_CSV", "/mnt/data/evaluation_per_video_metrics.csv")
)

MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "1"))
INTERNET_AVAILABLE = os.environ.get("INTERNET_AVAILABLE", "0").strip().lower() in (
    "1",
    "true",
    "yes",
)
COMPETITION_REPO_DIR = Path(
    os.environ.get("COMPETITION_REPO_DIR", "/opt/kaggle-cell-tracking-competition")
)
TARGET_DATASETS_RAW = os.environ.get("TARGET_DATASETS", "").strip()
TARGET_DATASETS = [s.strip() for s in TARGET_DATASETS_RAW.split(",") if s.strip()] or None

FIXED_THRESHOLD_T = float(os.environ.get("FIXED_THRESHOLD_T", "0.15"))
MAX_PARENT_CHILD_DIST_UM = float(os.environ.get("MAX_PARENT_CHILD_DIST_UM", "14.0"))
MAX_DISTANCE = float(os.environ.get("MAX_DISTANCE", "7.0"))

# --- Threshold fine-tuning intentionally commented out for smoke testing ---
# SCORE_CORRECT_THRESHOLD = 0.66
# THRESHOLD_GRID = [round(0.05 * i, 2) for i in range(1, 20)]
# def tune_node_count_threshold(per_video_df: pd.DataFrame) -> tuple[float, float]:
#     best_t, best_ba = FIXED_THRESHOLD_T, -1.0
#     y_true = (per_video_df["video_score"] >= SCORE_CORRECT_THRESHOLD).to_numpy()
#     if len(np.unique(y_true)) < 2:
#         return best_t, float("nan")
#     rel_err = per_video_df["rel_node_error"].to_numpy()
#     for t in THRESHOLD_GRID:
#         y_pred = rel_err <= t
#         tpr = np.mean(y_pred[y_true])
#         tnr = np.mean(~y_pred[~y_true])
#         ba = 0.5 * (tpr + tnr)
#         if ba > best_ba:
#             best_ba, best_t = float(ba), float(t)
#     return best_t, best_ba


def _read_estimated_nodes(geff_path: Path) -> float:
    """Read estimated_number_of_nodes via GeffMetadata.extra first, then Zarr attrs (fail-loud)."""
    if not geff_path.exists():
        raise FileNotFoundError(f"GT GEFF not found: {geff_path}")

    val = None
    try:
        from geff import GeffMetadata

        extra = GeffMetadata.read(geff_path).extra or {}
        if "estimated_number_of_nodes" in extra:
            val = extra["estimated_number_of_nodes"]
    except ImportError:
        pass

    if val is None:
        g = zarr.open_group(str(geff_path), mode="r")
        geff_attrs = dict(g.attrs).get("geff", {})
        if isinstance(geff_attrs, dict):
            extra = geff_attrs.get("extra", {}) or {}
            if "estimated_number_of_nodes" in extra:
                val = extra["estimated_number_of_nodes"]
            elif "estimated_number_of_nodes" in geff_attrs:
                val = geff_attrs["estimated_number_of_nodes"]

    if val is None:
        raise KeyError(f"Missing 'estimated_number_of_nodes' in {geff_path}")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"Invalid estimated_number_of_nodes={val!r} in {geff_path}")
    return fval


def _read_voxel_scale(zarr_path: Path) -> tuple[float, float, float]:
    """Read spatial (z, y, x) voxel scale from .zarr multiscales metadata (fail-loud)."""
    if not zarr_path.exists():
        raise FileNotFoundError(f"Zarr store not found: {zarr_path}")

    attrs = dict(zarr.open_group(str(zarr_path), mode="r").attrs)
    multiscales = attrs.get("multiscales")
    if not multiscales or not multiscales[0].get("datasets"):
        raise ValueError(f"Missing multiscales metadata in {zarr_path}")

    transforms = multiscales[0]["datasets"][0].get("coordinateTransformations", [])
    for tr in transforms:
        if tr.get("type") == "scale" and "scale" in tr and len(tr["scale"]) >= 3:
            sz, sy, sx = (float(v) for v in tr["scale"][-3:])
            if not all(math.isfinite(x) for x in (sz, sy, sx)) or min(sz, sy, sx) <= 0.0:
                raise ValueError(f"Invalid voxel scale {(sz, sy, sx)} in {zarr_path}")
            return (sz, sy, sx)
    raise ValueError(f"No spatial 'scale' coordinateTransformation found in {zarr_path}")


def load_ground_truth_metadata(
    gt_dir: Path,
    zarr_dir: Path,
    target_datasets: list[str] | None,
) -> dict[str, dict[str, Any]]:
    """Load estimated_number_of_nodes and voxel scale strictly for target_datasets (or all GT)."""
    if not gt_dir.is_dir():
        raise FileNotFoundError(f"GT_DIR not found: {gt_dir}")

    if target_datasets is not None:
        stems = list(target_datasets)
    else:
        stems = sorted(p.stem for p in gt_dir.glob("*.geff"))

    if not stems:
        raise ValueError(f"No ground-truth datasets selected from {gt_dir}")

    meta: dict[str, dict[str, Any]] = {}
    for stem in stems:
        geff_path = gt_dir / f"{stem}.geff"
        zarr_path = zarr_dir / f"{stem}.zarr"
        meta[stem] = {
            "n_est_nodes": _read_estimated_nodes(geff_path),
            "scale": _read_voxel_scale(zarr_path),
            "geff_path": geff_path,
            "zarr_path": zarr_path,
        }
    return meta


def discover_variants(
    submissions_root: Path,
    fiji_tracks_root: Path | None,
) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []

    if submissions_root.is_dir():
        for csv_path in sorted(submissions_root.glob("*/*/submission.csv")):
            tracker = csv_path.parent.name
            detector = csv_path.parent.parent.name
            variants.append({
                "source_group": "submissions",
                "detector": detector,
                "tracker": tracker,
                "csv_path": csv_path,
            })

    if fiji_tracks_root is not None and fiji_tracks_root.is_dir():
        for det_dir in sorted(p for p in fiji_tracks_root.iterdir() if p.is_dir()):
            csvs = sorted(det_dir.glob("*_tracks.csv"))
            if csvs:
                variants.append({
                    "source_group": "fiji_tracks",
                    "detector": det_dir.name,
                    "tracker": "fiji_lap",
                    "csv_paths": csvs,
                })

    if not variants:
        raise FileNotFoundError(
            f"No variants discovered under submissions={submissions_root} "
            f"(fiji_tracks={fiji_tracks_root})."
        )
    return variants


def _load_variant_df(variant: dict[str, Any], allowed_datasets: set[str] | None) -> pd.DataFrame:
    if "csv_path" in variant:
        df = pd.read_csv(variant["csv_path"])
    else:
        parts = [pd.read_csv(p) for p in variant["csv_paths"]]
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    required = ["id", "dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Variant {variant['detector']}/{variant['tracker']} CSV missing columns: {missing}")

    if allowed_datasets is not None and not df.empty:
        df = df[df["dataset"].astype(str).isin(allowed_datasets)].copy()
    return df


def _parse_float_token(raw: str) -> float:
    low = raw.strip().lower()
    if low in ("nan", "none", "null", "n/a", "na"):
        return float("nan")
    return float(raw)


def parse_evaluate_stdout(stdout: str) -> dict[str, float]:
    """Parse aggregate_score, edge_jaccard, and division_jaccard from scripts/evaluate.py stdout."""
    text = stdout.strip()
    if not text:
        raise ValueError("scripts/evaluate.py produced empty stdout")

    # 1. Try JSON object (either entire stdout or last JSON line)
    for candidate in (text, *reversed(text.splitlines())):
        candidate = candidate.strip()
        if candidate.startswith("{") and candidate.endswith("}"):
            try:
                data = json.loads(candidate)
                if isinstance(data, dict):
                    lower = {str(k).lower(): v for k, v in data.items()}
                    score = lower.get("score", lower.get("aggregate_score"))
                    edge_j = lower.get("edge_jaccard", lower.get("edge jaccard"))
                    div_j = lower.get("division_jaccard", lower.get("division jaccard"))
                    if score is not None and edge_j is not None:
                        return {
                            "aggregate_score": float("nan") if score is None else float(score),
                            "edge_jaccard": float("nan") if edge_j is None else float(edge_j),
                            "division_jaccard": float("nan") if div_j is None else float(div_j),
                        }
            except json.JSONDecodeError:
                pass

    # 2. Label/value regex matching
    patterns = {
        "aggregate_score": [
            r"(?i)(?:overall|final|aggregate)?\s*score\s*[:=]\s*(nan|none|-?\d+(?:\.\d+)?(?:e[-+]?\d+)?)",
        ],
        "edge_jaccard": [
            r"(?i)edge[_\s]+jaccard\s*[:=]\s*(nan|none|-?\d+(?:\.\d+)?(?:e[-+]?\d+)?)",
        ],
        "division_jaccard": [
            r"(?i)division[_\s]+jaccard\s*[:=]\s*(nan|none|-?\d+(?:\.\d+)?(?:e[-+]?\d+)?)",
        ],
    }
    parsed: dict[str, float] = {}
    for key, pat_list in patterns.items():
        for pat in pat_list:
            m = re.search(pat, text)
            if m:
                parsed[key] = _parse_float_token(m.group(1))
                break

    if "aggregate_score" not in parsed or "edge_jaccard" not in parsed:
        raise ValueError(
            "Could not parse required score/edge_jaccard from scripts/evaluate.py stdout:\n" + stdout
        )
    parsed.setdefault("division_jaccard", float("nan"))
    return parsed


def _run_official_evaluate(
    scoped_csv: Path,
    gt_dir: Path,
    tmp_dir: Path,
    max_distance: float,
) -> dict[str, float]:
    csv_to_geffs = COMPETITION_REPO_DIR / "scripts" / "csv_to_geffs.py"
    evaluate_py = COMPETITION_REPO_DIR / "scripts" / "evaluate.py"
    if not csv_to_geffs.is_file():
        raise FileNotFoundError(f"Missing official script: {csv_to_geffs}")
    if not evaluate_py.is_file():
        raise FileNotFoundError(f"Missing official script: {evaluate_py}")

    if INTERNET_AVAILABLE:
        # Runtime clone/pip install intentionally disabled even if flag is set.
        print("[evaluate_all] INTERNET_AVAILABLE ignored; using baked /opt/eval-venv.", flush=True)

    pred_geff_dir = tmp_dir / "pred_geffs"
    pred_geff_dir.mkdir(parents=True, exist_ok=True)

    # VERIFY against /opt/kaggle-cell-tracking-competition/scripts/csv_to_geffs.py --help
    # (or copy exact argv from your original evaluate_all.py's evaluate_single_variant_worker).
    conv_cmd = [
        sys.executable,
        str(csv_to_geffs),
        "--csv",
        str(scoped_csv),
        "--out-dir",
        str(pred_geff_dir),
    ]
    conv = subprocess.run(conv_cmd, capture_output=True, text=True)
    if conv.returncode != 0:
        raise RuntimeError(
            f"csv_to_geffs.py failed (rc={conv.returncode}).\n"
            f"cmd={conv_cmd}\n--- stderr ---\n{conv.stderr}\n--- stdout ---\n{conv.stdout}"
        )

    # VERIFY against /opt/kaggle-cell-tracking-competition/scripts/evaluate.py --help
    # (or copy exact argv from your original evaluate_all.py's evaluate_single_variant_worker).
    eval_cmd = [
        sys.executable,
        str(evaluate_py),
        "--pred-dir",
        str(pred_geff_dir),
        "--gt-dir",
        str(gt_dir),
        "--max-distance",
        str(max_distance),
    ]
    ev = subprocess.run(eval_cmd, capture_output=True, text=True)
    if ev.returncode != 0:
        raise RuntimeError(
            f"evaluate.py failed (rc={ev.returncode}).\n"
            f"cmd={eval_cmd}\n--- stderr ---\n{ev.stderr}\n--- stdout ---\n{ev.stdout}"
        )

    scores = parse_evaluate_stdout(ev.stdout)
    # Fail loudly if aggregate_score or edge_jaccard is NaN/Inf.
    # division_jaccard is allowed to be NaN when sampled videos have 0 GT divisions.
    for key in ("aggregate_score", "edge_jaccard"):
        if not math.isfinite(scores[key]):
            raise ValueError(
                f"Official evaluate.py returned non-finite {key}={scores[key]!r}.\nstdout:\n{ev.stdout}"
            )
    return scores


def evaluate_video_assertions(
    dataset: str,
    ds_df: pd.DataFrame,
    n_est_nodes: float,
    scale: tuple[float, float, float],
    threshold_t: float,
    max_dist_um: float,
) -> dict[str, Any]:
    """Evaluate Assertions A1-A6 for a single dataset."""
    sz, sy, sx = scale
    nodes_df = ds_df[ds_df["row_type"] == "node"]
    edges_df = ds_df[ds_df["row_type"] == "edge"]

    n_pred_nodes = int(len(nodes_df))
    n_edges = int(len(edges_df))
    rel_node_error = abs(n_pred_nodes - n_est_nodes) / n_est_nodes
    a1_pass = bool(rel_node_error <= threshold_t)

    # Node lookup & A3 (duplicate node IDs allowed only if consecutive in t)
    node_t: dict[int, int] = {}
    node_xyz: dict[int, tuple[float, float, float]] = {}
    id_times: dict[int, list[int]] = defaultdict(list)

    for row in nodes_df.itertuples(index=False):
        nid = int(row.node_id)
        t_val = int(row.t)
        node_t[nid] = t_val
        node_xyz[nid] = (float(row.z), float(row.y), float(row.x))
        id_times[nid].append(t_val)

    a3_violations = 0
    for nid, ts in id_times.items():
        if len(ts) > 1:
            ts_sorted = sorted(ts)
            for i in range(1, len(ts_sorted)):
                if ts_sorted[i] - ts_sorted[i - 1] not in (0, 1):
                    a3_violations += 1
    a3_pass = a3_violations == 0

    # Edges, A2 (no merges / duplicate edges), A5 (temporal order), A6 (<= 14 um)
    in_deg: dict[int, int] = defaultdict(int)
    children_of: dict[int, list[int]] = defaultdict(list)
    seen_edges: set[tuple[int, int]] = set()
    dup_edge_count = 0
    a5_violations = 0
    a6_violations = 0
    max_observed_dist = 0.0

    for row in edges_df.itertuples(index=False):
        u = int(row.source_id)
        v = int(row.target_id)
        edge = (u, v)
        if edge in seen_edges:
            dup_edge_count += 1
            continue
        seen_edges.add(edge)
        in_deg[v] += 1
        children_of[u].append(v)

        if u not in node_t or v not in node_t:
            a5_violations += 1
            continue

        if node_t[u] >= node_t[v]:
            a5_violations += 1

        zu, yu, xu = node_xyz[u]
        zv, yv, xv = node_xyz[v]
        dist_um = math.sqrt(
            ((zv - zu) * sz) ** 2 + ((yv - yu) * sy) ** 2 + ((xv - xu) * sx) ** 2
        )
        if dist_um > max_observed_dist:
            max_observed_dist = dist_um
        if dist_um > max_dist_um:
            a6_violations += 1

    a2_violations = dup_edge_count + sum(max(0, deg - 1) for deg in in_deg.values())
    a2_pass = a2_violations == 0

    # A4: dividing parent must have exactly 2 children, neither immediately dividing next step
    a4_violations = 0
    for u, ch_list in children_of.items():
        if len(ch_list) > 1:
            if len(ch_list) != 2:
                a4_violations += 1
            for c in ch_list:
                if len(children_of.get(c, [])) > 1:
                    a4_violations += 1
    a4_pass = a4_violations == 0
    a5_pass = a5_violations == 0
    a6_pass = a6_violations == 0

    all_pass = a1_pass and a2_pass and a3_pass and a4_pass and a5_pass and a6_pass
    return {
        "dataset": dataset,
        "video_score": float("nan"),
        "n_pred_nodes": n_pred_nodes,
        "n_est_nodes": n_est_nodes,
        "rel_node_error": float(rel_node_error),
        "n_edges": n_edges,
        "threshold_t": float(threshold_t),
        "a1_pass": a1_pass,
        "a2_pass": a2_pass,
        "a2_violations": int(a2_violations),
        "a3_pass": a3_pass,
        "a3_violations": int(a3_violations),
        "a4_pass": a4_pass,
        "a4_violations": int(a4_violations),
        "a5_pass": a5_pass,
        "a5_violations": int(a5_violations),
        "a6_pass": a6_pass,
        "a6_violations": int(a6_violations),
        "max_parent_child_dist_um": float(max_observed_dist),
        "all_assertions_pass": all_pass,
    }


def evaluate_single_variant_worker(
    variant: dict[str, Any],
    gt_meta: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    allowed = set(gt_meta.keys())
    df = _load_variant_df(variant, allowed_datasets=allowed)

    with tempfile.TemporaryDirectory(prefix="eval_variant_") as tmp_str:
        tmp_dir = Path(tmp_str)
        scoped_csv = tmp_dir / "submission.csv"
        df.to_csv(scoped_csv, index=False)
        scores = _run_official_evaluate(scoped_csv, GT_DIR, tmp_dir, MAX_DISTANCE)

    per_video_rows: list[dict[str, Any]] = []
    grouped = {str(k): g for k, g in df.groupby("dataset")} if not df.empty else {}
    empty_df = pd.DataFrame(columns=df.columns)

    for ds in sorted(gt_meta.keys()):
        info = gt_meta[ds]
        ds_df = grouped.get(ds, empty_df)
        row = evaluate_video_assertions(
            dataset=ds,
            ds_df=ds_df,
            n_est_nodes=info["n_est_nodes"],
            scale=info["scale"],
            threshold_t=FIXED_THRESHOLD_T,
            max_dist_um=MAX_PARENT_CHILD_DIST_UM,
        )
        row = {
            "source_group": variant["source_group"],
            "detector": variant["detector"],
            "tracker": variant["tracker"],
            **row,
        }
        per_video_rows.append(row)

    pv_df = pd.DataFrame(per_video_rows)
    struct_all = (
        pv_df["a2_pass"]
        & pv_df["a3_pass"]
        & pv_df["a4_pass"]
        & pv_df["a5_pass"]
        & pv_df["a6_pass"]
    )
    summary_row = {
        "source_group": variant["source_group"],
        "detector": variant["detector"],
        "tracker": variant["tracker"],
        "n_videos": int(len(pv_df)),
        "aggregate_score": round(float(scores["aggregate_score"]), 6),
        "edge_jaccard": round(float(scores["edge_jaccard"]), 6),
        "division_jaccard": (
            round(float(scores["division_jaccard"]), 6)
            if math.isfinite(scores["division_jaccard"])
            else float("nan")
        ),
        "threshold_t": FIXED_THRESHOLD_T,
        "overall_assertion_pass_rate": round(float(pv_df["all_assertions_pass"].mean()), 6),
        "a1_pass_rate": round(float(pv_df["a1_pass"].mean()), 6),
        "a2_pass_rate": round(float(pv_df["a2_pass"].mean()), 6),
        "a3_pass_rate": round(float(pv_df["a3_pass"].mean()), 6),
        "a4_pass_rate": round(float(pv_df["a4_pass"].mean()), 6),
        "a5_pass_rate": round(float(pv_df["a5_pass"].mean()), 6),
        "a6_pass_rate": round(float(pv_df["a6_pass"].mean()), 6),
        "total_a2_merges": int(pv_df["a2_violations"].sum()),
        "total_a3_dup_ids": int(pv_df["a3_violations"].sum()),
        "total_a4_div_rules": int(pv_df["a4_violations"].sum()),
        "total_a5_temporal": int(pv_df["a5_violations"].sum()),
        "total_a6_dist_gt_14um": int(pv_df["a6_violations"].sum()),
        "struct_all_pass_rate": round(float(struct_all.mean()), 6),
        "mean_assertion_pass_rate": round(
            float(
                pv_df[["a1_pass", "a2_pass", "a3_pass", "a4_pass", "a5_pass", "a6_pass"]]
                .mean(axis=1)
                .mean()
            ),
            6,
        ),
    }
    return summary_row, per_video_rows


def _write_markdown_report(
    summary_df: pd.DataFrame,
    per_video_df: pd.DataFrame,
    dst_md: Path,
) -> None:
    dst_md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Evaluation Results Summary",
        "",
        f"- **GT Directory:** `{GT_DIR}`",
        f"- **Zarr Directory:** `{ZARR_DIR}`",
        f"- **Scoped Datasets ({len(per_video_df['dataset'].unique())}):** "
        f"`{', '.join(sorted(per_video_df['dataset'].unique()))}`",
        f"- **Fixed A1 Threshold (`t`):** `{FIXED_THRESHOLD_T}`",
        f"- **Max Parent-Child Distance (A6):** `{MAX_PARENT_CHILD_DIST_UM} um`",
        f"- **Official Match `max_distance`:** `{MAX_DISTANCE} um`",
        "",
        "## Variant Summary",
        "",
        summary_df.to_markdown(index=False)
        if hasattr(summary_df, "to_markdown") and _has_tabulate()
        else summary_df.to_string(index=False),
        "",
        "## Per-Video Assertions",
        "",
        per_video_df.to_markdown(index=False)
        if hasattr(per_video_df, "to_markdown") and _has_tabulate()
        else per_video_df.to_string(index=False),
        "",
    ]
    tmp = dst_md.with_name(f"{dst_md.name}.tmp.{os.getpid()}")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, dst_md)


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> None:
    gt_meta = load_ground_truth_metadata(GT_DIR, ZARR_DIR, TARGET_DATASETS)
    variants = discover_variants(SUBMISSIONS_ROOT, FIJI_TRACKS_ROOT)

    print(
        f"[evaluate_all] Evaluating {len(variants)} variant(s) across {len(gt_meta)} "
        f"dataset(s) (MAX_WORKERS={MAX_WORKERS}, t={FIXED_THRESHOLD_T})",
        flush=True,
    )

    summary_rows: list[dict[str, Any]] = []
    per_video_rows: list[dict[str, Any]] = []

    if MAX_WORKERS <= 1 or len(variants) == 1:
        for v in variants:
            s_row, pv_rows = evaluate_single_variant_worker(v, gt_meta)
            summary_rows.append(s_row)
            per_video_rows.extend(pv_rows)
    else:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futs = [pool.submit(evaluate_single_variant_worker, v, gt_meta) for v in variants]
            for fut in as_completed(futs):
                s_row, pv_rows = fut.result()
                summary_rows.append(s_row)
                per_video_rows.extend(pv_rows)

    summary_df = pd.DataFrame(summary_rows).sort_values("aggregate_score", ascending=False)
    per_video_df = pd.DataFrame(per_video_rows)

    for dst, df in ((OUTPUT_SUMMARY_CSV, summary_df), (OUTPUT_PER_VIDEO_CSV, per_video_df)):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
        df.to_csv(tmp, index=False)
        os.replace(tmp, dst)

    _write_markdown_report(summary_df, per_video_df, OUTPUT_MD)
    print(f"[evaluate_all] Wrote {OUTPUT_SUMMARY_CSV}, {OUTPUT_PER_VIDEO_CSV}, {OUTPUT_MD}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[evaluate_all] FATAL: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)