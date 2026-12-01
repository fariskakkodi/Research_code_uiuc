#!/usr/bin/env python3
"""
Shared helpers for the RadarSimPy simulations: the cubic-room test scene, the
radar configuration, one simulation call, and range-profile peak finding.

Everything that does not need RadarSimPy (the room mesh, ray casting) works
anywhere. `simulate()` needs the proprietary, Windows-only `radarsimpy`
package; HAVE_RADARSIMPY says whether it could be imported.

Frame convention (same as place_radar.py): the radar sits at the origin and
looks along +X; z is up.
"""
import numpy as np
import trimesh
from scipy import signal
from scipy.signal import find_peaks

try:
    from radarsimpy import Radar, Transmitter, Receiver, sim_radar
    import radarsimpy.processing as proc
    HAVE_RADARSIMPY = True
except Exception:  # not installed / wrong OS
    HAVE_RADARSIMPY = False

# ---------------------------------------------------------------------
# Ground truth for the cubic room (metres, radar frame of the "front" pose)
# ---------------------------------------------------------------------
CUBE_SIDE = 6.0
BACK_WALL_X = -1.0                      # 1 m behind the radar
FRONT_WALL_X = BACK_WALL_X + CUBE_SIDE  # 5.0 m ahead of the radar
REFLECTOR_RANGE = 2.0                   # between radar and front wall
REFLECTOR_RCS_DBSM = 20                 # large, so it clearly stands out
RANGE_TOL_BINS = 1.0                    # allowed error, in range bins (0.375 m)

# Radar pose used for the ZInD floor plan (living room, aimed at the kitchen)
RADAR_XYZ = (-1.92, -0.85, 1.2)
LOOK_XY = (-3.89, -4.41)


# ---------------------------------------------------------------------
# Mesh builders
# ---------------------------------------------------------------------
def _box_at(center, extents):
    box = trimesh.creation.box(extents=extents)
    box.apply_translation(center)
    return box


def build_cubic_room(side=CUBE_SIDE, back_wall_x=BACK_WALL_X, thickness=0.1):
    """Closed cube made of six slabs (same style as zind_to_mesh.py).

    The INNER faces sit at x in [back_wall_x, back_wall_x + side] and
    y, z in [-side/2, +side/2], so the radar at the origin is mid-height and
    mid-width, side/2 m from the side walls, floor and ceiling.
    """
    s, t = side, thickness
    cx = back_wall_x + s / 2
    h = s / 2
    slabs = [
        _box_at([cx, 0, -h - t / 2], [s + 2 * t, s + 2 * t, t]),   # floor
        _box_at([cx, 0, h + t / 2], [s + 2 * t, s + 2 * t, t]),    # ceiling
        _box_at([cx, h + t / 2, 0], [s + 2 * t, t, s]),            # +Y wall
        _box_at([cx, -h - t / 2, 0], [s + 2 * t, t, s]),           # -Y wall
        _box_at([back_wall_x - t / 2, 0, 0], [t, s, s]),           # back wall
        _box_at([back_wall_x + s + t / 2, 0, 0], [t, s, s]),       # front wall
    ]
    return trimesh.util.concatenate(slabs)


def first_hit_distance(mesh, origin=(0, 0, 0), direction=(1, 0, 0)):
    """Distance from `origin` to the first surface along `direction`
    (needs the `rtree` package for trimesh's ray casting)."""
    hits, _, _ = mesh.ray.intersects_location(
        [origin], [direction], multiple_hits=True
    )
    assert len(hits) > 0, "ray along the boresight never hit the mesh"
    d = np.linalg.norm(hits - np.array(origin), axis=1)
    return float(d.min())


# ---------------------------------------------------------------------
# Simulation (same radar config as run_radarsimpy_house.py)
# ---------------------------------------------------------------------
# Single source of truth for the radar settings (also written to poses.json by
# plot_multiview.py so downstream code, e.g. SAR, knows the waveform).
RADAR_PARAMS = {
    "f_start_hz": 6.0e9,        # down-chirp: 6.0 GHz -> 5.6 GHz (400 MHz)
    "f_stop_hz": 5.6e9,
    "chirp_s": 20e-6,
    "prp_s": 40e-6,             # pulse repetition period
    "pulses": 64,
    "tx_power_dbm": 10,
    "fs_hz": 10e6,              # ADC sample rate -> 200 samples per chirp
    "noise_figure_db": 10,
    "rf_gain_db": 20,
    "load_resistor_ohm": 500,
    "baseband_gain_db": 30,
}


def _make_radar():
    p = RADAR_PARAMS
    tx = Transmitter(
        f=[p["f_start_hz"], p["f_stop_hz"]], t=[0, p["chirp_s"]],
        tx_power=p["tx_power_dbm"], prp=p["prp_s"], pulses=p["pulses"],
    )
    rx = Receiver(
        fs=p["fs_hz"], noise_figure=p["noise_figure_db"], rf_gain=p["rf_gain_db"],
        load_resistor=p["load_resistor_ohm"], baseband_gain=p["baseband_gain_db"],
    )
    return Radar(transmitter=tx, receiver=rx)


def simulate(mesh_path, reflector_range=None, rcs=REFLECTOR_RCS_DBSM,
             reflector_xyz=None):
    """Simulate `mesh_path` (already in the radar frame) with an optional
    point reflector: `reflector_xyz` = (x, y, z) in the radar frame, or
    `reflector_range` m straight ahead on +X at radar height.
    Returns the raw complex baseband, the range axis and the range profile
    in dB."""
    radar = _make_radar()

    targets = [{
        "model": mesh_path, "unit": "m",
        "location": (0, 0, 0), "speed": (0, 0, 0), "rotation": (0, 0, 0),
        "environment": True,
    }]
    if reflector_xyz is None and reflector_range is not None:
        reflector_xyz = (reflector_range, 0.0, 0.0)
    if reflector_xyz is not None:
        targets.append({
            "location": tuple(float(v) for v in reflector_xyz),
            "speed": (0, 0, 0),
            "rcs": rcs,
        })

    data = sim_radar(radar, targets, density=0.3)
    baseband = data["baseband"] + data["noise"]

    n = radar.sample_prop["samples_per_pulse"]
    rng_fft = proc.range_fft(baseband, rwin=signal.windows.chebwin(n, at=60))
    avg = np.mean(np.abs(rng_fft), axis=(0, 1))

    wf = radar.radar_prop["transmitter"].waveform_prop
    max_range = (
        3e8 * radar.radar_prop["receiver"].bb_prop["fs"]
        * wf["pulse_length"] / wf["bandwidth"] / 2
    )
    # range_fft is a plain FFT of a down-chirp: range m lands in bin (N - m),
    # bin 0 is range 0. A bare np.flip would read one bin (0.375 m) too low,
    # so roll by one to put bin k at ((N - k) mod N) * resolution.
    range_axis = np.roll(np.flip(np.linspace(0, max_range, n, endpoint=False)), 1)
    return {
        "baseband": baseband,
        "range_axis": range_axis,
        "profile_db": 20 * np.log10(avg + 1e-12),
    }


# ---------------------------------------------------------------------
# Range-profile peak finding
# ---------------------------------------------------------------------
def bin_size(range_axis):
    """Range-bin spacing in metres. Median of the steps, because the axis
    jumps once where range 0 wraps around to the longest range."""
    return float(np.median(np.abs(np.diff(range_axis))))


def peak_near(result, expected_range, min_prominence_db=6.0):
    """Highest local peak within RANGE_TOL_BINS bins of `expected_range`.
    Returns (range_m, level_db) or None."""
    axis, prof = result["range_axis"], result["profile_db"]
    res = bin_size(axis)
    idx, _ = find_peaks(prof, prominence=min_prominence_db)
    near = [i for i in idx if abs(axis[i] - expected_range) <= RANGE_TOL_BINS * res]
    if not near:
        return None
    best = max(near, key=lambda i: prof[i])
    return float(axis[best]), float(prof[best])


def level_near(result, expected_range):
    """Max profile level (dB) within RANGE_TOL_BINS bins of `expected_range`."""
    axis, prof = result["range_axis"], result["profile_db"]
    res = bin_size(axis)
    mask = np.abs(axis - expected_range) <= RANGE_TOL_BINS * res
    return float(prof[mask].max())
