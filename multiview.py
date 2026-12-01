#!/usr/bin/env python3
"""
Multi-view sampling of the cubic test room.

The simulator always puts the radar at the origin looking along +X (see
place_radar.py). To "move" the radar we instead move the WORLD: translate the
scene so the radar position becomes the origin, then rotate it about z so the
viewing direction becomes +X. A point target goes through the same transform.

World frame of the test room (metres, z up):
    cube inner faces  x in [-1, 5],  y in [-3, 3],  z in [-3, 3]
    point reflector   at (2, 0, 0), the middle of the room

Each Pose is a radar position plus a viewing direction (yaw, degrees,
counter-clockwise from +X seen from above). Ground truth for every pose:
    * reflector range = distance from the radar to the reflector
    * wall range      = distance along the viewing direction to the wall
                        behind the reflector
Both are computed analytically here and cross-checked by ray casting in the
tests, so the simulated range profile can be compared against them.

Add or change poses by editing POSES.
"""
from dataclasses import dataclass

import numpy as np
import trimesh

from radar_sim import (BACK_WALL_X, CUBE_SIDE, first_hit_distance, simulate)

# Point reflector in WORLD coordinates (centre of the cube)
REFLECTOR_WORLD = (2.0, 0.0, 0.0)


@dataclass(frozen=True)
class Pose:
    name: str
    position: tuple   # radar position in world coordinates (x, y, z), metres
    yaw_deg: float    # viewing direction, degrees counter-clockwise from +X

    @property
    def direction(self):
        a = np.radians(self.yaw_deg)
        return np.array([np.cos(a), np.sin(a), 0.0])


POSES = [
    # the reading we already had: radar looks along +X, reflector 2.0 m ahead
    Pose("front", (0.0, 0.0, 0.0), 0.0),
    # perpendicular view from the -Y side, looking along +Y: the reflector is
    # closer (1.5 m) and the wall behind it is the +Y wall
    Pose("side_plus_y", (2.0, -1.5, 0.0), 90.0),
    # view from the far side, looking back along -X: reflector 2.5 m ahead,
    # the wall behind it is the old "back" wall
    Pose("opposite", (4.5, 0.0, 0.0), 180.0),
]


# ---------------------------------------------------------------------
# Frame transforms (same recipe as place_radar.py)
# ---------------------------------------------------------------------
def rot_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def to_radar_frame(points, pose):
    """World point(s) -> coordinates in the pose's radar frame."""
    p = np.atleast_2d(np.asarray(points, dtype=float))
    return (rot_z(-pose.yaw_deg) @ (p - np.array(pose.position)).T).T


def mesh_in_radar_frame(mesh, pose):
    """Copy of `mesh` moved so the radar is at the origin looking along +X:
    translate by -position, then rotate by -yaw about z (as place_radar.py)."""
    m = mesh.copy()
    m.apply_translation(-np.array(pose.position))
    m.apply_transform(
        trimesh.transformations.rotation_matrix(
            -np.radians(pose.yaw_deg), [0, 0, 1]
        )
    )
    return m


# ---------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------
def inside_cube(point, side=CUBE_SIDE, back_wall_x=BACK_WALL_X):
    lo = np.array([back_wall_x, -side / 2, -side / 2])
    hi = lo + side
    p = np.asarray(point, dtype=float)
    return bool(np.all(p > lo) and np.all(p < hi))


def analytic_wall_distance(pose, side=CUBE_SIDE, back_wall_x=BACK_WALL_X):
    """Distance from the radar along its viewing direction to the first cube
    wall (ray vs. the inside of an axis-aligned box)."""
    lo = np.array([back_wall_x, -side / 2, -side / 2])
    hi = lo + side
    p, d = np.array(pose.position, dtype=float), pose.direction
    t = np.inf
    for i in range(3):
        if abs(d[i]) < 1e-12:
            continue
        face = hi[i] if d[i] > 0 else lo[i]
        t = min(t, (face - p[i]) / d[i])
    return float(t)


def expected_ranges(pose, reflector_world=REFLECTOR_WORLD):
    """Ground truth for one pose: reflector range, how far the reflector is
    off the viewing direction (degrees), and the wall range."""
    r = to_radar_frame(reflector_world, pose)[0]
    return {
        "reflector_range": float(np.linalg.norm(r)),
        "reflector_bearing_deg": float(np.degrees(np.arctan2(r[1], r[0]))),
        "wall_range": analytic_wall_distance(pose),
    }


def raycast_wall_distance(world_mesh, pose):
    """Same wall distance, measured by casting a ray through the mesh after it
    has been moved into the radar frame (checks the transform itself)."""
    return first_hit_distance(mesh_in_radar_frame(world_mesh, pose))


# ---------------------------------------------------------------------
# Simulation of one pose
# ---------------------------------------------------------------------
def simulate_pose(world_mesh, pose, with_reflector, workdir,
                  reflector_world=REFLECTOR_WORLD):
    """Simulate the room as seen from `pose`. `workdir` is where the
    transformed mesh is written (RadarSimPy loads it from a file)."""
    import os
    path = os.path.join(str(workdir), f"cube_{pose.name}.stl")
    mesh_in_radar_frame(world_mesh, pose).export(path)
    xyz = None
    if with_reflector:
        xyz = tuple(np.round(to_radar_frame(reflector_world, pose)[0], 9))
    return simulate(path, reflector_xyz=xyz)
