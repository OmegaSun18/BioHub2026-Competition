"""Detections (parquet from biohub detect) -> tracks -> .geff in the organisers' format."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd

from .link import LinkConfig, link


FEATURES = {"raw": "raw", "dog": "dog", "erode": "erode", "P": "P"}
VARIANTS = {"v0": [], "v1": ["raw"], "v2": ["dog"], "v3": ["dog", "raw"], "v4": ["dog", "raw", "erode"]}
_REQ_DET_COLS = ("t", "z", "y", "x", "z_um", "y_um", "x_um", "score")


def read_detections(
    path,
    thr: float,
    feat_path=None,
    feats=(),
    total_frames: int | None = None,
):
    """-> frames (list of (N,3) um arrays), voxel indices per frame, real_idx list, T, feature arrays per frame (or None).
    Detections below score thr are dropped. Features (log of the value + 1e-3, negatives clipped to 0) come from a file with the SAME rows as the detections file."""
    full = pd.read_parquet(path)
    missing_det = [c for c in _REQ_DET_COLS if c not in full.columns]
    if missing_det:
        raise KeyError(f"Missing required detection columns in {path}: {missing_det}")

    if len(full) > 0:
        t_vals = full["t"].to_numpy()
        if not np.all(np.isfinite(t_vals)):
            raise ValueError(f"Non-finite frame index 't' in {path}")
        if np.any(t_vals < 0):
            raise ValueError(f"Negative frame index 't' in {path}")

    if total_frames is not None:
        T = int(total_frames)
        if T <= 0:
            raise ValueError(f"total_frames must be > 0, got {total_frames}")
        if len(full) > 0 and np.any(full["t"].to_numpy() >= T):
            raise ValueError(f"Detection frame index out of [0, {T - 1}] in {path}")
    else:
        T = int(full["t"].max()) + 1 if len(full) > 0 else 0

    F = None
    if feats:
        if feat_path is None:
            raise ValueError(f"feat_path is required when feats={list(feats)!r}")
        fd = pd.read_parquet(feat_path)
        assert len(fd) == len(full), f"{feat_path}: {len(fd)} rows but {len(full)} detections - extract the features again"
        missing_feats = [c for c in feats if c not in fd.columns]
        if missing_feats:
            raise KeyError(f"Missing required feature columns in {feat_path}: {missing_feats}")
        raw_f = fd[list(feats)].to_numpy(float)
        if raw_f.size > 0 and not np.all(np.isfinite(raw_f)):
            raise ValueError(f"Non-finite raw feature values in {feat_path}")
        F = np.log(np.clip(raw_f, 0.0, None) + 1e-3)
        assert np.all(np.isfinite(F)), f"Non-finite log-transformed features in {feat_path}"

    if T == 0:
        return [], [], [], 0, ([] if F is not None else None)

    dup = np.zeros(T, bool)
    if "dup_frame" in full.columns and len(full) > 0:         # older detection files have no such column: then no frame counts as repeated
        g = full.groupby("t")["dup_frame"].first()
        dup[g.index.to_numpy().astype(int)] = g.to_numpy().astype(bool)
    dup[0] = False
    real = np.cumsum(~dup) - 1
    keep = (full["score"] >= thr).to_numpy()

    um, vox, fts = [], [], []
    for t in range(T):
        m = ((full["t"] == t).to_numpy()) & keep
        d = full[m]
        um.append(d[["z_um", "y_um", "x_um"]].to_numpy(float))
        vox.append(d[["z", "y", "x"]].to_numpy())
        if F is not None:
            fts.append(F[m])
    return um, vox, real.tolist(), T, (fts if F is not None else None)


def track_video(
    path,
    thr: float,
    cfg: LinkConfig,
    keep_singletons: bool = False,
    feat_path=None,
    feats=(),
    timer: dict | None = None,
    total_frames: int | None = None,
):
    """-> nodes DataFrame (id, t, z, y, x voxel) and edges array (source id, target id). Only nodes with an edge are kept unless keep_singletons."""
    t0 = time.perf_counter()
    um, vox, real, T, fts = read_detections(path, thr, feat_path, feats, total_frames=total_frames)
    t1 = time.perf_counter()
    edges = link(um, real, cfg, fts)
    t2 = time.perf_counter()
    offs = np.cumsum([0] + [len(v) for v in vox])
    e = np.array([(offs[t] + i, offs[t + 1] + j) for t, i, j in edges], dtype=np.int64).reshape(-1, 2)
    allv = np.concatenate([v.reshape(-1, 3) for v in vox]) if offs[-1] else np.zeros((0, 3))
    tt = np.concatenate([np.full(len(v), t) for t, v in enumerate(vox)]) if offs[-1] else np.zeros(0, int)
    keep = np.ones(offs[-1], bool) if keep_singletons else np.isin(np.arange(offs[-1]), e.ravel())
    newid = np.cumsum(keep) - 1
    nodes = pd.DataFrame({"id": newid[keep], "t": tt[keep], "z": allv[keep, 0], "y": allv[keep, 1], "x": allv[keep, 2]})
    if timer is not None:
        t3 = time.perf_counter()
        timer["read_s"] = timer.get("read_s", 0.0) + (t1 - t0)
        timer["link_s"] = timer.get("link_s", 0.0) + (t2 - t1)
        timer["assemble_s"] = timer.get("assemble_s", 0.0) + (t3 - t2)
        timer["track_s"] = timer.get("track_s", 0.0) + (t3 - t0)
    return nodes, np.stack([newid[e[:, 0]], newid[e[:, 1]]], 1) if len(e) else e


def write_geff(nodes: pd.DataFrame, edges: np.ndarray, out: Path):
    import polars as pl
    import shutil
    import tracksdata as td
    if len(edges) and not len(nodes):
        raise ValueError(f"Cannot write {len(edges)} edges with 0 nodes to {out}")
    g = td.graph.InMemoryGraph()
    for k in ("z", "y", "x"):
        g.add_node_attr_key(k, pl.Float64, -999999.0)
    if len(nodes):
        ids = g.bulk_add_nodes(
            nodes.assign(**{k: nodes[k].astype(float) for k in "zyx"})[["t", "z", "y", "x"]]
            .astype({"t": "int64"})
            .to_dict("records")
        )
        if len(edges):
            g.bulk_add_edges([{"source_id": ids[s], "target_id": ids[t]} for s, t in edges])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        shutil.rmtree(out)
    g.to_geff(out)