#!/usr/bin/env python3
"""
Ground-truth tests for the RadarSimPy pipeline used in run_radarsimpy_house.py.

Idea: put things in the scene whose distance from the radar we know exactly
from the geometry, simulate, and check that the range profile shows peaks at
those distances. If it does, the radar config, axis convention and range-FFT
scaling are right.

Scene 1 -- cubic room (radar frame: radar at origin, boresight +X)
    * 6 m cube; back wall 1 m behind the radar, FRONT WALL 5.0 m ahead
    * a point reflector at 2.0 m, i.e. between the radar and the front wall
    * expected range-profile peaks:  2.0 m (reflector)  and  5.0 m (wall)
    * removing the reflector must remove the 2.0 m peak but keep the 5.0 m one

Scene 2 -- the real ZInD floor plan (house_radar_frame.stl, built from
zind_data.json exactly as place_radar.py does: radar in the living room,
aimed at the kitchen)
    * the first wall on the boresight is found by ray casting (~5.4 m)
    * the same kind of point reflector is added at 2.0 m, in free space
    * expected: a peak at 2.0 m that disappears when the reflector is removed

Scene 3 -- the cubic room seen from several radar positions and viewing
directions (see multiview.py): each view has its own reflector range and its
own wall range, all known from the geometry.

Test layers
    * geometry tests need only trimesh and run anywhere
    * simulation tests need the proprietary Windows-only `radarsimpy`
      package and are skipped where it can't be imported

Run:  python -m pytest test_radarsimpy_basic.py -v
      python -m pytest test_radarsimpy_basic.py -v -k multiview   # views only
"""

import json
import os
import sys

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("rtree")  # trimesh ray casting, used for the ground truth

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from radar_sim import (  # noqa: E402
    BACK_WALL_X, CUBE_SIDE, FRONT_WALL_X, HAVE_RADARSIMPY, LOOK_XY,
    RADAR_XYZ, RANGE_TOL_BINS, REFLECTOR_RANGE, REFLECTOR_RCS_DBSM,
    build_cubic_room, first_hit_distance, level_near, peak_near, simulate,
)

requires_radarsimpy = pytest.mark.skipif(
    not HAVE_RADARSIMPY, reason="radarsimpy (Windows-only binary) not importable"
)


@pytest.fixture(scope="module")
def cube_mesh_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("radar_test") / "cubic_room.stl"
    build_cubic_room().export(path)
    return str(path)


@pytest.fixture(scope="module")
def house_mesh_path(tmp_path_factory):
    """Rebuild the floor plan from zind_data.json and move it into the
    radar frame -- the same two steps as zind_to_mesh.py + place_radar.py."""
    pytest.importorskip("shapely")  # zind_to_mesh extrudes room polygons
    zind_json = os.path.join(HERE, "zind_data.json")
    if not os.path.exists(zind_json):
        pytest.skip("zind_data.json not found next to the tests")

    import sys
    sys.path.insert(0, HERE)
    import zind_to_mesh
    import place_radar

    with open(zind_json) as f:
        data = json.load(f)
    mesh, _ = zind_to_mesh.build_house_mesh(data)

    tmp = tmp_path_factory.mktemp("radar_test_house")
    raw, framed = str(tmp / "house.stl"), str(tmp / "house_radar_frame.stl")
    mesh.export(raw)
    place_radar.place(raw, framed, RADAR_XYZ, LOOK_XY)
    return framed


# =====================================================================
# 1. Geometry tests (no radarsimpy needed): is the ground truth right?
# =====================================================================
def test_cube_is_cubic_and_closed():
    mesh = build_cubic_room()
    inner_lo = np.array([BACK_WALL_X, -CUBE_SIDE / 2, -CUBE_SIDE / 2])
    inner_hi = np.array([FRONT_WALL_X, CUBE_SIDE / 2, CUBE_SIDE / 2])
    assert np.allclose(inner_hi - inner_lo, CUBE_SIDE)
    # six rays from the radar must each hit a wall at the expected distance
    pytest.importorskip("rtree")
    for direction, expected in [
        ((1, 0, 0), FRONT_WALL_X), ((-1, 0, 0), -BACK_WALL_X),
        ((0, 1, 0), CUBE_SIDE / 2), ((0, -1, 0), CUBE_SIDE / 2),
        ((0, 0, 1), CUBE_SIDE / 2), ((0, 0, -1), CUBE_SIDE / 2),
    ]:
        assert first_hit_distance(mesh, direction=direction) == pytest.approx(
            expected, abs=1e-6
        )


def test_cube_reflector_sits_between_radar_and_front_wall():
    wall = first_hit_distance(build_cubic_room())
    assert wall == pytest.approx(FRONT_WALL_X, abs=1e-6)
    assert 0 < REFLECTOR_RANGE < wall
    # peaks must be far enough apart to be resolved: res = c / (2 * 400 MHz)
    resolution = 3e8 / (2 * 400e6)
    assert (wall - REFLECTOR_RANGE) > 2 * resolution


def test_floorplan_reflector_is_in_free_space(house_mesh_path):
    house = trimesh.load(house_mesh_path)
    free = first_hit_distance(house)
    # radar is inside the living room, wall on the boresight a few metres out
    assert free > REFLECTOR_RANGE + 1.0, (
        f"first wall is only {free:.2f} m away; the {REFLECTOR_RANGE} m "
        f"reflector would sit inside or too close to it"
    )


# =====================================================================
# 2. Simulation tests, cubic room
# =====================================================================
@requires_radarsimpy
def test_cube_reflector_and_front_wall_peaks(cube_mesh_path):
    """Two separate peaks: reflector at 2.0 m and front wall at 5.0 m."""
    result = simulate(cube_mesh_path, reflector_range=REFLECTOR_RANGE)

    refl = peak_near(result, REFLECTOR_RANGE)
    wall = peak_near(result, FRONT_WALL_X)
    assert refl is not None, f"no peak near the {REFLECTOR_RANGE} m reflector"
    assert wall is not None, f"no peak near the {FRONT_WALL_X} m front wall"
    assert refl[0] < wall[0]
    assert (wall[0] - refl[0]) == pytest.approx(
        FRONT_WALL_X - REFLECTOR_RANGE, abs=RANGE_TOL_BINS * 0.375
    )


@requires_radarsimpy
def test_cube_removing_reflector_removes_its_peak(cube_mesh_path):
    """Control experiment: same room, no reflector. The 2.0 m peak must drop
    (it was caused by the reflector) while the 5.0 m wall peak stays."""
    with_r = simulate(cube_mesh_path, reflector_range=REFLECTOR_RANGE)
    without = simulate(cube_mesh_path, reflector_range=None)

    drop = level_near(with_r, REFLECTOR_RANGE) - level_near(without, REFLECTOR_RANGE)
    assert drop > 6, f"reflector raised the 2.0 m level by only {drop:.1f} dB"

    wall_change = abs(level_near(with_r, FRONT_WALL_X) - level_near(without, FRONT_WALL_X))
    assert wall_change < 6, "front-wall return should not depend on the reflector"


@requires_radarsimpy
def test_baseband_is_complex_iq(cube_mesh_path):
    """sim_radar returns genuine complex I/Q (what the IQ export relies on)."""
    baseband = simulate(cube_mesh_path, REFLECTOR_RANGE)["baseband"]
    assert np.iscomplexobj(baseband)
    assert np.any(baseband.imag != 0)
    assert baseband.shape == (1, 64, 200)  # channels, pulses, samples


# =====================================================================
# 3. Simulation tests, the real floor plan
# =====================================================================
@requires_radarsimpy
def test_floorplan_reflector_peak(house_mesh_path):
    """Same 2.0 m reflector placed in the living room: its peak must appear
    at 2.0 m and vanish when the reflector is removed."""
    with_r = simulate(house_mesh_path, reflector_range=REFLECTOR_RANGE)
    without = simulate(house_mesh_path, reflector_range=None)

    refl = peak_near(with_r, REFLECTOR_RANGE)
    assert refl is not None, f"no peak near the {REFLECTOR_RANGE} m reflector"

    drop = level_near(with_r, REFLECTOR_RANGE) - level_near(without, REFLECTOR_RANGE)
    assert drop > 6, f"reflector raised the 2.0 m level by only {drop:.1f} dB"


@requires_radarsimpy
def test_floorplan_first_wall_peak(house_mesh_path):
    """The wall found by ray casting along the boresight should show up too."""
    wall_range = first_hit_distance(trimesh.load(house_mesh_path))
    result = simulate(house_mesh_path, reflector_range=REFLECTOR_RANGE)
    assert peak_near(result, wall_range) is not None, (
        f"no peak near the first wall at {wall_range:.2f} m"
    )


# =====================================================================
# 4. Multi-view: the same cubic room from different positions/directions
# =====================================================================
from multiview import (  # noqa: E402
    POSES, REFLECTOR_WORLD, expected_ranges, inside_cube, mesh_in_radar_frame,
    raycast_wall_distance, simulate_pose, to_radar_frame,
)

POSE_IDS = [p.name for p in POSES]
RESOLUTION_M = 3e8 / (2 * 400e6)   # range resolution of the 400 MHz chirp


@pytest.mark.parametrize("pose", POSES, ids=POSE_IDS)
def test_multiview_pose_is_inside_room(pose):
    assert inside_cube(pose.position), f"{pose.name}: radar is not inside the cube"
    assert inside_cube(REFLECTOR_WORLD)


@pytest.mark.parametrize("pose", POSES, ids=POSE_IDS)
def test_multiview_reflector_and_wall_geometry(pose):
    """Analytic ground truth vs. ray casting through the moved mesh, and the
    reflector really sits between the radar and the wall, ahead of the radar."""
    exp = expected_ranges(pose)
    wall_cast = raycast_wall_distance(build_cubic_room(), pose)

    assert wall_cast == pytest.approx(exp["wall_range"], abs=1e-6)
    # the reflector is on the viewing direction, inside the radar's field of view
    assert abs(exp["reflector_bearing_deg"]) < 1e-6
    # reflector in front of the wall, far enough apart to be two separate peaks
    assert exp["reflector_range"] < exp["wall_range"]
    assert (exp["wall_range"] - exp["reflector_range"]) > 2 * RESOLUTION_M


def test_multiview_poses_differ():
    """The views must actually be different: distinct viewing directions and
    distinct reflector ranges (otherwise the extra readings add nothing)."""
    ranges = [expected_ranges(p)["reflector_range"] for p in POSES]
    yaws = [p.yaw_deg % 360 for p in POSES]
    assert len(set(round(y, 6) for y in yaws)) == len(POSES)
    for i in range(len(ranges)):
        for j in range(i + 1, len(ranges)):
            assert abs(ranges[i] - ranges[j]) > RESOLUTION_M, (
                f"{POSES[i].name} and {POSES[j].name} have nearly the same "
                f"reflector range ({ranges[i]:.2f} m vs {ranges[j]:.2f} m)"
            )


def test_multiview_transform_matches_place_radar(tmp_path):
    """Moving the world with multiview.mesh_in_radar_frame must give the same
    mesh as place_radar.py (the script used for the ZInD house)."""
    import place_radar
    world = build_cubic_room()
    raw = str(tmp_path / "raw.stl")
    world.export(raw)
    pose = POSES[1]
    out = str(tmp_path / "framed.stl")
    placed = place_radar.place(
        raw, out, pose.position,
        (pose.position[0] + pose.direction[0], pose.position[1] + pose.direction[1]),
    )
    mine = mesh_in_radar_frame(world, pose)
    assert np.allclose(placed.bounds, mine.bounds, atol=1e-6)


@pytest.fixture(scope="module")
def pose_sim(tmp_path_factory):
    """Run each (pose, with/without reflector) simulation at most once."""
    world = build_cubic_room()
    workdir = tmp_path_factory.mktemp("multiview")
    cache = {}

    def get(pose, with_reflector):
        key = (pose.name, with_reflector)
        if key not in cache:
            cache[key] = simulate_pose(world, pose, with_reflector, workdir)
        return cache[key]

    return get


@requires_radarsimpy
@pytest.mark.parametrize("pose", POSES, ids=POSE_IDS)
def test_multiview_reflector_peak(pose, pose_sim):
    """From every pose the reflector shows up at ITS distance from that pose."""
    exp = expected_ranges(pose)
    refl = peak_near(pose_sim(pose, True), exp["reflector_range"])
    assert refl is not None, (
        f"{pose.name}: no peak near the reflector at {exp['reflector_range']:.2f} m"
    )


@requires_radarsimpy
@pytest.mark.parametrize("pose", POSES, ids=POSE_IDS)
def test_multiview_reflector_peak_vanishes_without_it(pose, pose_sim):
    """Control: same view, reflector removed -> that peak drops by > 6 dB."""
    exp = expected_ranges(pose)
    with_r, without = pose_sim(pose, True), pose_sim(pose, False)
    drop = level_near(with_r, exp["reflector_range"]) - level_near(
        without, exp["reflector_range"]
    )
    assert drop > 6, (
        f"{pose.name}: reflector raised the {exp['reflector_range']:.2f} m "
        f"level by only {drop:.1f} dB"
    )


@requires_radarsimpy
@pytest.mark.parametrize("pose", POSES, ids=POSE_IDS)
def test_multiview_wall_behind_reflector(pose, pose_sim):
    """The wall behind the reflector appears at its own distance. This is the
    weaker of the checks: the wall echo is only a small bump in the profile."""
    exp = expected_ranges(pose)
    wall = peak_near(pose_sim(pose, True), exp["wall_range"])
    assert wall is not None, (
        f"{pose.name}: no peak near the wall at {exp['wall_range']:.2f} m"
    )


@requires_radarsimpy
def test_multiview_complex_iq_per_pose(pose_sim):
    for pose in POSES:
        bb = pose_sim(pose, True)["baseband"]
        assert np.iscomplexobj(bb) and np.any(bb.imag != 0)
        assert bb.shape == (1, 64, 200)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
