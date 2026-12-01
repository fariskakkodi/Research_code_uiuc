#!/usr/bin/env python3
"""
Plot the range profiles behind test_radarsimpy_basic.py so the ground-truth
peaks can be seen, not just pass/fail.

For each scene it runs the simulation twice -- with the 2.0 m reflector and
without it -- and draws both range profiles with the true distances marked.

    python plot_ground_truth.py              # cubic room only (~3 min)
    python plot_ground_truth.py --floorplan  # also the ZInD house (~+3 min)

Output: range_profile_cube.png (and range_profile_floorplan.png)
Needs radarsimpy, so run it on the Windows machine, in the folder that holds
test_radarsimpy_basic.py.
"""
import argparse
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import test_radarsimpy_basic as t

WITH_COLOR, WITHOUT_COLOR = "#1f6feb", "#8a8f98"   # blue vs grey, also differ in line style
TRUTH_COLOR = "#d1242f"


def plot_scene(mesh_path, truths, title, out_png, xmax=10.0):
    """truths: list of (range_m, label) drawn as vertical reference lines."""
    print(f"Simulating {title}: with reflector ...")
    with_r = t.simulate(mesh_path, reflector_range=t.REFLECTOR_RANGE)
    print(f"Simulating {title}: without reflector ...")
    without = t.simulate(mesh_path, reflector_range=None)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    order = np.argsort(with_r["range_axis"])
    ax.plot(with_r["range_axis"][order], with_r["profile_db"][order],
            color=WITH_COLOR, lw=2, label="with 2.0 m reflector")
    order = np.argsort(without["range_axis"])
    ax.plot(without["range_axis"][order], without["profile_db"][order],
            color=WITHOUT_COLOR, lw=2, ls="--", label="reflector removed")

    ymin, ymax = ax.get_ylim()
    for rng, label in truths:
        ax.axvline(rng, color=TRUTH_COLOR, lw=1.2, ls=":")
        ax.text(rng + 0.08, ymax - 0.04 * (ymax - ymin),
                f"{label}\n{rng:.2f} m", color=TRUTH_COLOR,
                va="top", ha="left", fontsize=9)

    for rng, _ in truths:
        pk = t.peak_near(with_r, rng)
        if pk:
            ax.plot(pk[0], pk[1], "o", color=WITH_COLOR, ms=7)
            print(f"  true {rng:.2f} m -> measured peak {pk[0]:.2f} m "
                  f"({pk[0] - rng:+.2f} m error)")
        else:
            print(f"  true {rng:.2f} m -> NO peak found")

    ax.set_xlim(0, xmax)
    ax.set_xlabel("Range (m)")
    ax.set_ylabel("Amplitude (dB)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floorplan", action="store_true",
                    help="also plot the ZInD floor plan")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        cube = os.path.join(tmp, "cubic_room.stl")
        t.build_cubic_room().export(cube)
        plot_scene(
            cube,
            [(t.REFLECTOR_RANGE, "reflector"), (t.FRONT_WALL_X, "front wall")],
            "Cubic room: simulated range profile vs ground truth",
            "range_profile_cube.png",
        )

        if args.floorplan:
            import trimesh
            import zind_to_mesh, place_radar, json
            with open(os.path.join(t.HERE, "zind_data.json")) as f:
                mesh, _ = zind_to_mesh.build_house_mesh(json.load(f))
            raw, framed = os.path.join(tmp, "house.stl"), os.path.join(tmp, "house_f.stl")
            mesh.export(raw)
            place_radar.place(raw, framed, t.RADAR_XYZ, t.LOOK_XY)
            wall = t.first_hit_distance(trimesh.load(framed))
            plot_scene(
                framed,
                [(t.REFLECTOR_RANGE, "reflector"), (wall, "first wall")],
                "ZInD floor plan: simulated range profile vs ground truth",
                "range_profile_floorplan.png",
            )


if __name__ == "__main__":
    main()
