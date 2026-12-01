#!/usr/bin/env python3
"""
Sample the cubic room from several radar positions / viewing directions and
plot every range profile against its known ground truth.

For each pose in multiview.POSES it simulates the room twice (with the
reflector and without it) and writes, into --out (default multiview_out/):

    range_profiles_multiview.png   one panel per pose, ground truth marked
    iq_<pose>.npy                  complex IQ with the reflector,
                                   shape (channels=1, pulses=64, samples=200)
    poses.json                     per pose: radar position, viewing direction,
                                   reflector position, expected reflector/wall
                                   range, measured peaks, IQ file, radar settings

    python plot_multiview.py                       # all poses (~6 simulations)
    python plot_multiview.py --poses front,opposite

Needs radarsimpy, so run it on the Windows machine, in this folder.
"""
import argparse
import json
import os
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import multiview as mv
from radar_sim import RADAR_PARAMS, build_cubic_room, peak_near

WITH_COLOR, WITHOUT_COLOR, TRUTH_COLOR = "#1f6feb", "#8a8f98", "#d1242f"


def plot_poses(results, poses, out_png, xmax=10.0):
    """results[pose.name] = {"with": sim result, "without": sim result}"""
    fig, axes = plt.subplots(
        len(poses), 1, figsize=(10, 3.6 * len(poses)), sharex=True, sharey=True
    )
    axes = np.atleast_1d(axes)

    for ax, pose in zip(axes, poses):
        exp = mv.expected_ranges(pose)
        w, wo = results[pose.name]["with"], results[pose.name]["without"]

        for res, color, ls, lw, label in [
            (w, WITH_COLOR, "-", 2, "with reflector"),
            (wo, WITHOUT_COLOR, "--", 2, "reflector removed"),
        ]:
            order = np.argsort(res["range_axis"])
            ax.plot(res["range_axis"][order], res["profile_db"][order],
                    color=color, ls=ls, lw=lw, label=label)

        for rng, label in [(exp["reflector_range"], "reflector"),
                           (exp["wall_range"], "wall")]:
            ax.axvline(rng, color=TRUTH_COLOR, lw=1.2, ls=":")
            ax.annotate(f"{label} {rng:.2f} m", xy=(rng, 1.0),
                        xycoords=("data", "axes fraction"),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", color=TRUTH_COLOR, fontsize=9)
            pk = peak_near(w, rng)
            if pk:
                ax.plot(pk[0], pk[1], "o", color=WITH_COLOR, ms=7)

        x, y, _ = pose.position
        ax.set_title(f"{pose.name}: radar at ({x:g}, {y:g}) m, "
                     f"looking {pose.yaw_deg:g}°", loc="left",
                     fontsize=10, pad=26)
        ax.set_ylabel("Amplitude (dB)")
        ax.set_xlim(0, xmax)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Range (m)")
    fig.suptitle("Cubic room from several views: simulated range profile "
                 "vs ground truth", y=0.995)
    fig.tight_layout()
    try:
        fig.savefig(out_png, dpi=150)
    except OSError:  # Windows won't overwrite an image that is open in Photos
        base, ext = os.path.splitext(out_png)
        out_png = f"{base}_{time.strftime('%H%M%S')}{ext}"
        print("Could not overwrite the existing PNG (is it open?)")
        fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def summarize(results, poses):
    """Print true vs measured ranges; return the same numbers for poses.json."""
    rows = {}
    print(f"\n{'pose':14} {'what':10} {'true (m)':>9} {'measured (m)':>13} {'error (m)':>10}")
    for pose in poses:
        exp = mv.expected_ranges(pose)
        w = results[pose.name]["with"]
        rows[pose.name] = {}
        for what, key in [("reflector", "reflector_range"), ("wall", "wall_range")]:
            true = exp[key]
            pk = peak_near(w, true)
            if pk:
                print(f"{pose.name:14} {what:10} {true:9.2f} {pk[0]:13.2f} {pk[0]-true:+10.2f}")
                rows[pose.name][what] = {"true_m": true, "measured_m": pk[0]}
            else:
                print(f"{pose.name:14} {what:10} {true:9.2f} {'NO PEAK':>13}")
                rows[pose.name][what] = {"true_m": true, "measured_m": None}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", default="all",
                    help="comma-separated pose names, default: all")
    ap.add_argument("--out", default="multiview_out")
    args = ap.parse_args()

    names = [p.name for p in mv.POSES]
    wanted = names if args.poses == "all" else args.poses.split(",")
    unknown = [n for n in wanted if n not in names]
    if unknown:
        raise SystemExit(f"unknown pose(s) {unknown}; choose from {names}")
    poses = [p for p in mv.POSES if p.name in wanted]

    os.makedirs(args.out, exist_ok=True)
    world = build_cubic_room()
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for pose in poses:
            results[pose.name] = {}
            for with_r in (True, False):
                tag = "with" if with_r else "without"
                print(f"Simulating {pose.name}: {tag} reflector ...", flush=True)
                results[pose.name][tag] = mv.simulate_pose(world, pose, with_r, tmp)

    png = plot_poses(results, poses, os.path.join(args.out, "range_profiles_multiview.png"))
    rows = summarize(results, poses)

    meta = {
        "note": "Radar frame: radar at origin looking along +X, z up. "
                "World frame: cube inner faces x[-1,5] y[-3,3] z[-3,3] metres. "
                "IQ shape = (channels, pulses, samples_per_pulse).",
        "radar": RADAR_PARAMS,
        "reflector_world": list(mv.REFLECTOR_WORLD),
        "poses": [],
    }
    for pose in poses:
        iq_file = f"iq_{pose.name}.npy"
        np.save(os.path.join(args.out, iq_file), results[pose.name]["with"]["baseband"])
        exp = mv.expected_ranges(pose)
        meta["poses"].append({
            "name": pose.name,
            "position_world": list(pose.position),
            "yaw_deg": pose.yaw_deg,
            "direction_world": [round(float(v), 9) for v in pose.direction],
            "iq_file": iq_file,
            "iq_includes_reflector": True,
            "expected": exp,
            "measured": rows[pose.name],
        })
    with open(os.path.join(args.out, "poses.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nWrote {png}, poses.json and {len(poses)} iq_*.npy files in {args.out}/")


if __name__ == "__main__":
    main()
