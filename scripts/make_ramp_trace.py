#!/usr/bin/env python3
"""Generate one deterministic 600s triangle ramp trace for T4 HPA vs Static."""
import argparse
import csv
import json
import math
import os
from pathlib import Path


def inv_ramp_up(u: float, r0: float, r1: float, half_t: float) -> float:
    m = (r1 - r0) / half_t
    if abs(m) < 1e-15:
        return u / r0
    return (-r0 + math.sqrt(max(0.0, r0 * r0 + 2.0 * m * u))) / m


def ramp_rate(t: float, r0: float, r1: float, duration: float) -> float:
    half = duration / 2.0
    if t <= half:
        return r0 + (r1 - r0) * (t / half)
    return r1 - (r1 - r0) * ((t - half) / half)


def build_offsets(r0: float, r1: float, duration: float, mode: str, seed: int) -> list[float]:
    half = duration / 2.0
    area_half = 0.5 * (r0 + r1) * half
    area_total = 2.0 * area_half

    if mode == "deterministic":
        n = max(1, round(area_total))
        u_vals = [(k + 0.5) * (area_total / n) for k in range(n)]
    else:
        import numpy as np
        rng = np.random.default_rng(seed)
        n = rng.poisson(area_total)
        u_vals = sorted(rng.uniform(0.0, area_total, size=n).tolist())

    offsets: list[float] = []
    for u in u_vals:
        if u <= area_half:
            t = inv_ramp_up(u, r0, r1, half)
        else:
            t = duration - inv_ramp_up(area_total - u, r0, r1, half)
        offsets.append(round(t, 3))
    return offsets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t0", type=float, default=0.01535, help="Single-pod capacity T0 (wps)")
    ap.add_argument("--low-mult", type=float, default=0.2, help="Start/end multiplier on T0")
    ap.add_argument("--high-mult", type=float, default=4.0, help="Peak multiplier on T0")
    ap.add_argument("--duration-s", type=float, default=600.0)
    ap.add_argument("--window-size", type=int, default=1)
    ap.add_argument("--mode", choices=["deterministic", "nhpp"], default="deterministic")
    ap.add_argument("--seed", type=int, default=8001)
    ap.add_argument(
        "--c1-report",
        default="/mnt/data/pipeline_outputs/poisson_20261218_033437/eval/run_report.json",
    )
    ap.add_argument("--video-id", default="", help="Override video_id (defaults to first in C1 report)")
    ap.add_argument("--data-root", default="/mnt/data/biohub_working/split_dataset/test")
    ap.add_argument("--out", default="/mnt/data/pipeline_outputs/traces/ramp_trace.csv")
    args = ap.parse_args()

    r0 = args.low_mult * args.t0
    r1 = args.high_mult * args.t0
    offsets = build_offsets(r0, r1, args.duration_s, args.mode, args.seed)

    if args.video_id:
        video_id = args.video_id
    else:
        rep = json.load(open(args.c1_report))
        vids = rep.get("selected_videos") or []
        if not vids:
            raise SystemExit(f"No selected_videos found in {args.c1_report}; pass --video-id explicitly.")
        video_id = str(vids[0])

    # Optional Zarr frame-count safety check
    total_frames = None
    zpath = Path(args.data_root) / f"{video_id}.zarr"
    try:
        import zarr
        if zpath.exists():
            total_frames = int(zarr.open(str(zpath), mode="r")["0"].shape[0])
    except Exception:
        pass

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = args.window_size

    rows = []
    for idx, t_off in enumerate(offsets):
        t_start = idx * w
        t_end = t_start + w - 1
        if total_frames is not None:
            if t_start >= total_frames:
                # Wrap cleanly only if request count exceeds video length
                t_start = t_start % total_frames
            t_end = min(total_frames - 1, t_start + w - 1)
        rows.append(
            {
                "video_id": video_id,
                "window_id": idx,
                "t_start": t_start,
                "t_end": t_end,
                "scheduled_offset_s": t_off,
                "is_warmup": False,
            }
        )

    tmp = out_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["video_id", "window_id", "t_start", "t_end", "scheduled_offset_s", "is_warmup"],
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, out_path)

    print(f"Wrote {len(rows)} requests -> {out_path}")
    print(f"Video: {video_id} (total_frames={total_frames}) | mode={args.mode}")
    print(f"Rate: {r0:.5f} -> {r1:.5f} -> {r0:.5f} wps over {args.duration_s:.0f}s")
    print(f"First={offsets[0]:.1f}s | Mid={offsets[len(offsets)//2]:.1f}s | Last={offsets[-1]:.1f}s")
    if len(rows) <= 30:
        print("\nidx  offset_s   rate_wps   gap_s   t_start..t_end")
        prev = 0.0
        for r in rows:
            t = r["scheduled_offset_s"]
            print(
                f"{r['window_id']:3d}  {t:8.2f}   {ramp_rate(t, r0, r1, args.duration_s):.5f}   "
                f"{t - prev:5.1f}   {r['t_start']}..{r['t_end']}"
            )
            prev = t


if __name__ == "__main__":
    main()