"""Official scoring (tracking_cellmot.metrics, vendored unchanged in tracker/official) of predicted .geff files against ground-truth .geff files.
Same procedure as the organisers' scripts/evaluate.py: voxel scale from the video's zarr metadata, T_true from the GT's estimated_number_of_nodes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import zarr

from .official.metrics import evaluate as compute_metric, node_recall, per_sample_metrics, summarise

DEFAULT_SCALE = (1.625, 0.40625, 0.40625)


def _graph(p):
    import tracksdata as td
    r = td.graph.IndexedRXGraph.from_geff(str(p))
    return r[0] if isinstance(r, tuple) else r


def read_scale(gt_dir: Path, name: str) -> tuple[float, float, float]:
    zarr_path = Path(gt_dir) / f"{name}.zarr"
    if not zarr_path.exists():
        raise FileNotFoundError(f"Zarr store not found for scale lookup: {zarr_path}")
    attrs = dict(zarr.open_group(str(zarr_path), mode="r").attrs)
    multiscales = attrs.get("multiscales")
    if not multiscales or not multiscales[0].get("datasets"):
        raise ValueError(f"Missing multiscales metadata in {zarr_path}")
    transforms = multiscales[0]["datasets"][0].get("coordinateTransformations", [])
    for tr in transforms:
        if tr.get("type") == "scale" and "scale" in tr and len(tr["scale"]) >= 3:
            sz, sy, sx = (float(v) for v in tr["scale"][-3:])
            if not np.all(np.isfinite([sz, sy, sx])) or min(sz, sy, sx) <= 0.0:
                raise ValueError(f"Invalid voxel scale {(sz, sy, sx)} in {zarr_path}")
            return (sz, sy, sx)
    raise ValueError(f"No spatial 'scale' coordinateTransformation found in {zarr_path}")


def estimated_nodes(geff_path: Path) -> float:
    from geff import GeffMetadata
    geff_path = Path(geff_path)
    if not geff_path.exists():
        raise FileNotFoundError(f"GT GEFF not found for estimated_number_of_nodes: {geff_path}")
    extra = GeffMetadata.read(geff_path).extra or {}
    val = extra.get("estimated_number_of_nodes")
    if val is None:
        raise KeyError(f"Missing 'estimated_number_of_nodes' in GeffMetadata.extra of {geff_path}")
    fval = float(val)
    if not np.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"Invalid estimated_number_of_nodes={val!r} in {geff_path}")
    return fval


def score_dir(pred_dir, gt_dir, names=None, verbose=False):
    """-> (summary dict, per-video rows). Videos without annotated cells (empty .geff) are skipped, like the organisers do (no edges to score)."""
    pred_dir, gt_dir = Path(pred_dir), Path(gt_dir)
    names = names or sorted({p.stem for p in pred_dir.glob("*.geff")} & {p.stem for p in gt_dir.glob("*.geff")})
    rows, used = [], []
    for n in names:
        gt = _graph(gt_dir / f"{n}.geff")
        if gt.num_nodes() == 0 or gt.num_edges() == 0:
            continue
        pr = _graph(pred_dir / f"{n}.geff")
        er = compute_metric(pr, gt, scale=read_scale(gt_dir, n), max_distance=7.0)
        rec = node_recall(pr, gt) if pr.num_edges() and pr.num_nodes() else 0.0
        row = per_sample_metrics(er, estimated_nodes(gt_dir / f"{n}.geff"), rec)
        row["video"] = n
        rows.append(row); used.append(n)
        if verbose:
            print(f"  {n}: edge TP/FP/FN {er.edge_tp}/{er.edge_fp}/{er.edge_fn}  div {er.division_tp}/{er.division_fp}/{er.division_fn}  pred nodes {er.num_pred_nodes}")
    if len(rows) == 0:
        raise ValueError(f"score_dir found 0 scorable videos in {pred_dir} vs {gt_dir}")
    s = summarise(rows)
    s["n_videos"] = len(rows)
    for metric_key in ("score", "edge_jaccard", "adj_edge_jaccard"):
        if metric_key not in s:
            raise KeyError(f"score_dir summary missing expected key {metric_key!r}: {sorted(s)}")
        if not np.isfinite(float(s[metric_key])):
            raise ValueError(f"score_dir produced non-finite {metric_key}={s[metric_key]!r}")
    return s, rows