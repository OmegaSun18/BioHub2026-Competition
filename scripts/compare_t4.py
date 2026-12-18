#!/usr/bin/env python3
"""Compare T4 HPA vs Static runs and generate a 4-panel stacked plot."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def load_run(run_dir: Path, cluster_csv: Path, slo_s: float) -> dict:
    rep = json.load(open(run_dir / "eval" / "run_report.json"))
    wm = pd.read_csv(run_dir / "eval" / "window_metrics.csv")
    cm = pd.read_csv(cluster_csv).sort_values("epoch").reset_index(drop=True)

    # Resolve run_start_epoch / run_end_epoch
    t0 = float(rep.get("run_start_epoch") or cm["epoch"].min())
    t1 = float(rep.get("run_end_epoch") or cm["epoch"].max())

    cm["t_rel_s"] = cm["epoch"] - t0
    cm_win = cm[(cm["t_rel_s"] >= -5.0) & (cm["t_rel_s"] <= (cm["t_rel_s"].max()))].copy()

    # Robust column lookup for window_metrics.csv
    lat_col = next(c for c in ("client_total_s", "client_latency_s") if c in wm.columns)
    off_col = next(c for c in ("t_sched_rel_s", "scheduled_offset_s", "t_send_rel_s") if c in wm.columns)
    done_col = "t_done_rel_s" if "t_done_rel_s" in wm.columns else None

    if "is_warmup" in wm.columns:
        wm_nw = wm[~wm["is_warmup"].astype(bool)].copy()
    else:
        wm_nw = wm.copy()

    if "status" in wm_nw.columns:
        ok_mask = wm_nw["status"].astype(str).str.lower() == "ok"
    else:
        ok_mask = wm_nw[lat_col].notna()

    ok_lats = wm_nw.loc[ok_mask, lat_col].astype(float).to_numpy()
    n_total = len(wm_nw)
    n_ok = int(ok_mask.sum())
    n_fail = n_total - n_ok

    if "within_slo" in wm_nw.columns:
        slo_pct = 100.0 * float(wm_nw["within_slo"].astype(bool).sum()) / max(n_total, 1)
    else:
        slo_pct = 100.0 * float(((ok_lats <= slo_s).sum())) / max(n_total, 1)

    # Integrate cost over full sampled window starting at t=0 (includes drain/scale-down if kept running)
    cm_pos = cm[cm["t_rel_s"] >= 0.0].copy()
    if len(cm_pos) >= 2:
        ts = cm_pos["t_rel_s"].to_numpy(dtype=float)
        ready = cm_pos["ready_replicas"].to_numpy(dtype=float)
        cpu_cores = cm_pos["total_cpu_m"].to_numpy(dtype=float) / 1000.0
        alloc_cs = float(TRAPZ(ready * 1.0, ts))
        actual_cs = float(TRAPZ(cpu_cores, ts))
        span_s = float(ts[-1] - ts[0])
    else:
        alloc_cs = actual_cs = span_s = 0.0

    # Scaling action counts from transitions in desired_replicas
    des = cm_pos["desired_replicas"].astype(int).to_numpy()
    diffs = np.diff(des) if len(des) >= 2 else np.array([], dtype=int)
    scale_ups = int((diffs > 0).sum())
    scale_downs = int((diffs < 0).sum())

    # Trailing 3-request p95 for readable sparse latency curves
    wm_sorted = wm_nw.sort_values(done_col if done_col else off_col).copy()
    wm_sorted["x_s"] = (wm_sorted[done_col] if done_col else wm_sorted[off_col]).astype(float)
    wm_sorted["lat_s"] = wm_sorted[lat_col].astype(float)
    wm_sorted["roll_p95"] = wm_sorted["lat_s"].rolling(window=3, min_periods=1).quantile(0.95)

    per_pod = rep.get("per_pod_counts") or (
        wm_nw["pod_name"].value_counts().to_dict() if "pod_name" in wm_nw.columns else {}
    )
    sp = rep.get("score_py_summary") or {}
    complete_vids = rep.get("complete_videos")
    if complete_vids is None:
        complete_vids = rep.get("videos_complete", 0)

    return {
        "rep": rep,
        "wm": wm_sorted,
        "cm": cm_win,
        "t0": t0,
        "t1": t1,
        "run_dur_s": t1 - t0,
        "span_s": span_s,
        "n_total": n_total,
        "n_ok": n_ok,
        "n_fail": n_fail,
        "slo_pct": slo_pct,
        "p50": float(np.percentile(ok_lats, 50)) if len(ok_lats) else float("nan"),
        "p95": float(np.percentile(ok_lats, 95)) if len(ok_lats) else float("nan"),
        "p99": float(np.percentile(ok_lats, 99)) if len(ok_lats) else float("nan"),
        "max": float(np.max(ok_lats)) if len(ok_lats) else float("nan"),
        "alloc_cs": alloc_cs,
        "actual_cs": actual_cs,
        "scale_ups": scale_ups,
        "scale_downs": scale_downs,
        "per_pod": per_pod,
        "complete_vids": complete_vids,
        "score": sp.get("score"),
        "edge_j": sp.get("edge_jaccard"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hpa-run", required=True)
    ap.add_argument("--hpa-cluster", required=True)
    ap.add_argument("--static-run", required=True)
    ap.add_argument("--static-cluster", required=True)
    ap.add_argument("--trace", default="/mnt/data/pipeline_outputs/traces/ramp_trace.csv")
    ap.add_argument("--t0", type=float, default=0.01535)
    ap.add_argument("--slo", type=float, default=156.0)
    ap.add_argument("--out-dir", default="/mnt/data/pipeline_outputs/t4_comparison")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hpa = load_run(Path(args.hpa_run), Path(args.hpa_cluster), args.slo)
    stc = load_run(Path(args.static_run), Path(args.static_cluster), args.slo)
    tr = pd.read_csv(args.trace)

    # Summary table
    summary_rows = []
    for label, d in (("HPA (1-6, 60%)", hpa), ("Static (4 rep)", stc)):
        summary_rows.append(
            {
                "mode": label,
                "requests": d["n_total"],
                "failed_or_timeout": d["n_fail"],
                "slo_attainment_pct": round(d["slo_pct"], 2),
                "p50_s": round(d["p50"], 2),
                "p95_s": round(d["p95"], 2),
                "p99_s": round(d["p99"], 2),
                "max_s": round(d["max"], 2),
                "allocated_core_s": round(d["alloc_cs"], 1),
                "actual_cpu_core_s": round(d["actual_cs"], 1),
                "sample_span_s": round(d["span_s"], 1),
                "scale_up_events": d["scale_ups"],
                "scale_down_events": d["scale_downs"],
                "scaling_actions_total": d["scale_ups"] + d["scale_downs"],
                "complete_videos": d["complete_vids"],
                "score": d["score"],
                "edge_jaccard": d["edge_j"],
                "unique_pods_hit": len(d["per_pod"]),
            }
        )

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "t4_summary.csv", index=False)
    print("\n================ T4 COMPARISON SUMMARY ================")
    print(df_sum.to_string(index=False))
    print("\nHPA per-pod counts   :", hpa["per_pod"])
    print("Static per-pod counts:", stc["per_pod"])

    # 4-panel stacked figure
    fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    x_max = max(650.0, hpa["cm"]["t_rel_s"].max(), stc["cm"]["t_rel_s"].max())

    # Panel 1: Offered load
    ax = axes[0]
    ts = np.linspace(0, 600, 601)
    r0, r1 = 0.2 * args.t0, 4.0 * args.t0
    rates = np.where(ts <= 300, r0 + (r1 - r0) * (ts / 300.0), r1 - (r1 - r0) * ((ts - 300.0) / 300.0))
    ax.plot(ts, rates, color="black", lw=2, label="Offered rate (wps)")
    ax.axhline(1.0 / 39.737, color="tab:red", ls="--", lw=1.2, label="1-pod ceiling (0.0252 wps)")
    ax.axhline(2.0 / 39.737, color="tab:orange", ls=":", lw=1.2, label="2-pod ceiling (0.0503 wps)")
    ax.scatter(tr["scheduled_offset_s"], np.zeros(len(tr)) + 0.002, marker="|", s=90, color="tab:blue", label=f"Arrivals (n={len(tr)})")
    ax.set_ylabel("Load (wps)")
    ax.set_title("T4 Autoscaling Comparison: HPA (min=1, max=6, CPU=60%) vs. Static (4 replicas)")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(alpha=0.3)

    # Panel 2: Replicas
    ax = axes[1]
    ax.step(hpa["cm"]["t_rel_s"], hpa["cm"]["desired_replicas"], where="post", color="tab:blue", ls="--", lw=1.5, label="HPA desired")
    ax.step(hpa["cm"]["t_rel_s"], hpa["cm"]["ready_replicas"], where="post", color="tab:blue", lw=2.2, label="HPA ready")
    ax.step(stc["cm"]["t_rel_s"], stc["cm"]["ready_replicas"], where="post", color="tab:green", lw=2.0, label="Static ready")
    ax.set_ylabel("Replicas")
    ax.set_ylim(0, 6.8)
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    ax.grid(alpha=0.3)

    # Panel 3: Latency vs SLO
    ax = axes[2]
    ax.plot(hpa["wm"]["x_s"], hpa["wm"]["roll_p95"], color="tab:blue", lw=2.0, label="HPA trailing-3 p95")
    ax.scatter(hpa["wm"]["x_s"], hpa["wm"]["lat_s"], color="tab:blue", alpha=0.45, s=26, label="HPA request lat")
    ax.plot(stc["wm"]["x_s"], stc["wm"]["roll_p95"], color="tab:green", lw=2.0, label="Static trailing-3 p95")
    ax.scatter(stc["wm"]["x_s"], stc["wm"]["lat_s"], color="tab:green", alpha=0.45, s=26, label="Static request lat")
    ax.axhline(args.slo, color="tab:red", ls="--", lw=1.5, label=f"SLO ({args.slo:.0f}s)")
    ax.set_ylabel("Latency (s)")
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    ax.grid(alpha=0.3)

    # Panel 4: CPU utilization % per ready pod
    ax = axes[3]
    hpa_pct = 100.0 * (hpa["cm"]["total_cpu_m"] / 1000.0) / np.maximum(hpa["cm"]["ready_replicas"], 1)
    stc_pct = 100.0 * (stc["cm"]["total_cpu_m"] / 1000.0) / np.maximum(stc["cm"]["ready_replicas"], 1)
    ax.plot(hpa["cm"]["t_rel_s"], hpa_pct, color="tab:blue", lw=2.0, label="HPA avg CPU % / ready pod")
    ax.plot(stc["cm"]["t_rel_s"], stc_pct, color="tab:green", lw=2.0, label="Static avg CPU % / ready pod")
    ax.axhline(60.0, color="tab:red", ls="--", lw=1.3, label="HPA target (60%)")
    ax.set_ylabel("CPU % / Pod")
    ax.set_xlabel("Elapsed Time Since Run Start (s)")
    ax.set_xlim(0, x_max)
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig_path = out_dir / "t4_comparison.png"
    fig.savefig(fig_path, dpi=150)
    print(f"\nSaved: {out_dir / 't4_summary.csv'} and {fig_path}")


if __name__ == "__main__":
    main()