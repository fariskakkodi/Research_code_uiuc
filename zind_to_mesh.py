#!/usr/bin/env python3
"""
Convert a ZInD (Zillow Indoor Dataset) redraw JSON floorplan into a 3D mesh
(STL) suitable for use as a ray-tracing target in RadarSimPy.

Approach
--------
1. Read room polygons (in ZInD "redraw" coordinate units) and convert to
   meters using scale_meters_per_coordinate.
2. Collect every room-boundary edge across all rooms and de-duplicate edges
   shared between adjacent rooms (snap-and-merge on rounded endpoints), so
   each physical wall is built once, not once per room.
3. For each unique wall edge, find door/window segments (from any room's
   door/window list) that lie along it, and split the wall into sub-boxes:
   - a door opening skips material from floor to DOOR_HEIGHT
   - a window opening skips material from WINDOW_SILL to WINDOW_HEAD
   No boolean mesh subtraction is used -- openings are produced by simply
   not emitting wall material over that interval, which is exact for
   axis/edge-aligned straight walls like these.
4. Add a floor slab and ceiling slab per room.
5. Merge everything into one mesh and export as binary STL.

This is a first-pass geometric model: good enough to check scale and
layout, and to use as a RadarSimPy ray-tracing target. It is NOT a
validated/watertight CAD model -- wall segments are independent boxes, so
there can be tiny overlaps/gaps at corners; that's harmless for ray tracing
but would need repair before e.g. 3D printing.
"""

import json
import sys
import numpy as np
import trimesh

# ---- Tunable parameters -----------------------------------------------
WALL_THICKNESS = 0.10      # meters
FLOOR_THICKNESS = 0.08     # meters
CEILING_THICKNESS = 0.08   # meters
DOOR_HEIGHT = 2.0          # meters, floor to top of door opening
WINDOW_SILL = 0.9          # meters, floor to bottom of window opening
WINDOW_HEAD = 2.1          # meters, floor to top of window opening
SNAP_DECIMALS = 2          # cm-level snapping to merge shared wall edges
OPENING_MATCH_TOL = 0.05   # meters, how close an opening must be to its OWN room's wall edge


def load_zind(path):
    with open(path) as f:
        return json.load(f)


def to_meters(pt, scale):
    return (pt[0] * scale, pt[1] * scale)


def snap(pt, decimals=SNAP_DECIMALS):
    return (round(pt[0], decimals), round(pt[1], decimals))


def edge_key(p1, p2):
    """Undirected, snapped key so the same wall from either room matches."""
    a, b = snap(p1), snap(p2)
    return frozenset([a, b])


def point_seg_project(p, a, b):
    """Project point p onto segment a-b. Returns (t, perp_distance)."""
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    seg_len2 = dx * dx + dy * dy
    if seg_len2 < 1e-12:
        return 0.0, np.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / seg_len2
    proj_x, proj_y = ax + t * dx, ay + t * dy
    dist = np.hypot(px - proj_x, py - proj_y)
    return t, dist


def build_house_mesh(data, floor_key="floor_01"):
    """
    Important geometric fact about ZInD "redraw" polygons: each room's
    vertex loop traces that room's OWN interior face of its walls, not a
    shared centerline. Two adjacent rooms' facing edges sit roughly one
    wall-thickness apart (~0.11 m in this file), not on top of each other.
    So walls are built per-room, on that room's own edges, using that same
    room's own door/window list (which is defined relative to its own
    edges). Two rooms sharing a physical wall each contribute one skin;
    together the two skins approximate the wall assembly. This is simpler
    and more accurate than trying to "merge" the two edges into one.
    """
    scale = data["scale_meters_per_coordinate"][floor_key]
    rooms = data["redraw"][floor_key]

    room_polys = {}  # room_id -> list[(x,y)] closed loop (meters)
    room_doors = {}
    room_windows = {}

    for room_id, room in rooms.items():
        verts = [to_meters(v, scale) for v in room["vertices"]]
        if len(verts) > 1 and np.allclose(verts[0], verts[-1], atol=1e-6):
            verts = verts[:-1]
        room_polys[room_id] = verts
        room_doors[room_id] = [
            tuple(to_meters(p, scale) for p in seg) for seg in room.get("doors", [])
        ]
        room_windows[room_id] = [
            tuple(to_meters(p, scale) for p in seg) for seg in room.get("windows", [])
        ]

    # global ceiling height: average across all panos in the merger block
    ceiling_height = estimate_ceiling_height(data, floor_key, default=2.4)

    meshes = []

    # --- build walls per room, splitting out that room's own door/window openings ---
    n_door_cuts = 0
    n_window_cuts = 0
    for room_id, verts in room_polys.items():
        n = len(verts)
        doors = room_doors[room_id]
        windows = room_windows[room_id]
        for i in range(n):
            p1, p2 = verts[i], verts[(i + 1) % n]
            segs, dc, wc = build_wall_segment(p1, p2, ceiling_height, doors, windows)
            meshes.extend(segs)
            n_door_cuts += dc
            n_window_cuts += wc

    print(f"Door openings cut: {n_door_cuts}  Window openings cut: {n_window_cuts}")

    # --- floor + ceiling slabs per room ---
    for room_id, verts in room_polys.items():
        meshes.append(extrude_polygon(verts, -FLOOR_THICKNESS, 0.0))
        meshes.append(
            extrude_polygon(verts, ceiling_height, ceiling_height + CEILING_THICKNESS)
        )

    combined = trimesh.util.concatenate(meshes)
    return combined, ceiling_height


def estimate_ceiling_height(data, floor_key, default=2.4):
    merger = data.get("merger", {}).get(floor_key, {})
    scale_m = data["scale_meters_per_coordinate"][floor_key]
    heights = []
    for complete_room in merger.values():
        for partial_room in complete_room.values():
            for pano in partial_room.values():
                ch = pano.get("ceiling_height")
                fp_scale = pano.get("floor_plan_transformation", {}).get("scale")
                if ch and fp_scale:
                    heights.append(ch * fp_scale * scale_m)
    if not heights:
        return default
    return float(np.mean(heights))


def build_wall_segment(p1, p2, ceiling_height, doors, windows):
    """Return (list of box meshes, n_door_cuts, n_window_cuts) for one wall
    edge, with door/window gaps."""
    p1 = np.array(p1)
    p2 = np.array(p2)
    length = np.linalg.norm(p2 - p1)
    if length < 1e-6:
        return [], 0, 0
    direction = (p2 - p1) / length

    # find openings whose endpoints both project close to this edge
    intervals = []  # (t_start, t_end, kind)
    n_door_cuts = 0
    n_window_cuts = 0
    for seg in doors:
        t_range = opening_t_range(seg, p1, p2, length)
        if t_range:
            intervals.append((*t_range, "door"))
            n_door_cuts += 1
    for seg in windows:
        t_range = opening_t_range(seg, p1, p2, length)
        if t_range:
            intervals.append((*t_range, "window"))
            n_window_cuts += 1

    # build the list of (z_bottom, z_top) "columns" along the wall by
    # slicing at every opening's t-boundaries
    boundaries = {0.0, 1.0}
    for t0, t1, _ in intervals:
        boundaries.add(max(0.0, t0))
        boundaries.add(min(1.0, t1))
    boundaries = sorted(boundaries)

    meshes = []
    for i in range(len(boundaries) - 1):
        t0, t1 = boundaries[i], boundaries[i + 1]
        tmid = (t0 + t1) / 2.0
        # does tmid fall inside a door or window interval?
        z_bottom, z_top = 0.0, ceiling_height
        for ta, tb, kind in intervals:
            if ta - 1e-6 <= tmid <= tb + 1e-6:
                if kind == "door":
                    z_bottom = DOOR_HEIGHT  # only lintel above the door remains
                elif kind == "window":
                    # two pieces: below sill, above head -- handle as two boxes
                    seg_a = wall_box(p1, direction, length, t0, t1, 0.0, WINDOW_SILL)
                    seg_b = wall_box(
                        p1, direction, length, t0, t1, WINDOW_HEAD, ceiling_height
                    )
                    meshes.append(seg_a)
                    meshes.append(seg_b)
                    z_bottom = None  # signal: already handled
                break
        if z_bottom is None:
            continue
        if z_top - z_bottom > 1e-3:
            meshes.append(wall_box(p1, direction, length, t0, t1, z_bottom, z_top))
    return meshes, n_door_cuts, n_window_cuts


def opening_t_range(seg, p1, p2, edge_length):
    """If both endpoints of `seg` lie close to line p1-p2, return their
    (t_start, t_end) parametric range along that edge, else None."""
    ta, da = point_seg_project(seg[0], p1, p2)
    tb, db = point_seg_project(seg[1], p1, p2)
    if da > OPENING_MATCH_TOL or db > OPENING_MATCH_TOL:
        return None
    # must overlap the edge itself, not just its infinite line
    if max(ta, tb) < -0.05 or min(ta, tb) > 1.05:
        return None
    return (min(ta, tb), max(ta, tb))


def wall_box(p1, direction, length, t0, t1, z0, z1):
    """Axis-aligned-in-its-own-frame box along direction, from t0*length to
    t1*length, thickness WALL_THICKNESS, height z0..z1."""
    seg_len = (t1 - t0) * length
    perp = np.array([-direction[1], direction[0]])  # 2D perpendicular
    box = trimesh.creation.box(extents=[seg_len, WALL_THICKNESS, z1 - z0])
    # box is centered at origin; translate to correct center
    center_xy = p1 + direction * ((t0 + t1) / 2.0 * length)
    center = np.array([center_xy[0], center_xy[1], (z0 + z1) / 2.0])
    # rotate box so its local X axis aligns with `direction`
    angle = np.arctan2(direction[1], direction[0])
    rot = trimesh.transformations.rotation_matrix(angle, [0, 0, 1])
    box.apply_transform(rot)
    box.apply_translation(center)
    return box


def extrude_polygon(verts_2d, z0, z1):
    from shapely.geometry import Polygon
    poly = Polygon(verts_2d)
    mesh = trimesh.creation.extrude_polygon(poly, height=(z1 - z0))
    mesh.apply_translation([0, 0, z0])
    return mesh


def main():
    in_path = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/zind_data.json"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "/home/claude/house.stl"

    data = load_zind(in_path)
    mesh, ceiling_height = build_house_mesh(data)

    bounds = mesh.bounds
    size = bounds[1] - bounds[0]
    print(f"Ceiling height used: {ceiling_height:.3f} m")
    print(f"Bounding box (m): X={size[0]:.2f} Y={size[1]:.2f} Z={size[2]:.2f}")
    print(f"Triangles: {len(mesh.faces)}  Vertices: {len(mesh.vertices)}")
    print(f"Watertight: {mesh.is_watertight}")

    mesh.export(out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
