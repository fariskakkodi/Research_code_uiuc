#!/usr/bin/env python3
"""
Pre-transform house.stl so a chosen radar position/boresight becomes the
world origin facing +X -- which is the frame RadarSimPy examples assume
(radar at (0,0,0), boresight along +X; targets are placed around it).

Doing this transform ourselves avoids depending on exactly how
RadarSimPy's per-target "location"/"rotation" fields compose (order,
degrees vs radians) -- we hand it a mesh that's already in the right
frame, with target location=(0,0,0), rotation=(0,0,0).

Usage:
    python3 place_radar.py house.stl house_radar_frame.stl \
        --radar-x -1.92 --radar-y -0.85 --radar-z 1.2 \
        --look-x -3.89 --look-y -4.41
"""
import argparse
import numpy as np
import trimesh


def place(mesh_path, out_path, radar_xyz, look_xy):
    mesh = trimesh.load(mesh_path)

    rx, ry, rz = radar_xyz
    lx, ly = look_xy
    boresight = np.degrees(np.arctan2(ly - ry, lx - rx))

    # 1) translate so radar position -> origin
    mesh.apply_translation([-rx, -ry, -rz])
    # 2) rotate about Z so the boresight direction -> +X
    rot = trimesh.transformations.rotation_matrix(
        -np.radians(boresight), [0, 0, 1]
    )
    mesh.apply_transform(rot)

    mesh.export(out_path)
    print(f"Radar boresight (world frame): {boresight:.1f} deg")
    print(f"Wrote {out_path}")
    print(f"Bounding box in radar frame (m): {mesh.bounds.tolist()}")
    return mesh


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh_in")
    ap.add_argument("mesh_out")
    ap.add_argument("--radar-x", type=float, required=True)
    ap.add_argument("--radar-y", type=float, required=True)
    ap.add_argument("--radar-z", type=float, default=1.2)
    ap.add_argument("--look-x", type=float, required=True)
    ap.add_argument("--look-y", type=float, required=True)
    args = ap.parse_args()
    place(
        args.mesh_in,
        args.mesh_out,
        (args.radar_x, args.radar_y, args.radar_z),
        (args.look_x, args.look_y),
    )
