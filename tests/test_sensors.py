"""tests/test_sensors.py — P2 acceptance tests for sensors.py.

All fixtures are built directly from numpy + core + sensors' own scenario
types; no sibling modules are imported.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from core import MattressGeometry, Posture, PressureMap
from sensors import (BodyPose, SimulatedSensorReader, SimulatedSleeper,
                     SleepScenario, default_demo_scenario)


# ---------------------------------------------------------------------------
# helpers (geometry math rebuilt from core, independent of sensors internals)
# ---------------------------------------------------------------------------

def _sensor_xy(geo: MattressGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Sensor-centre coordinate vectors (cm); matches geometry.sensor_center_xy_cm."""
    xs = (np.arange(geo.sensor_rows) + 0.5) * geo.sensor_row_pitch_cm
    ys = (np.arange(geo.sensor_cols) + 0.5) * geo.sensor_col_pitch_cm
    return xs, ys


def _peak_near(pmap: PressureMap, xy: tuple[float, float],
               radius_cm: float) -> float:
    """Max grid value among sensors within ``radius_cm`` of (x, y)."""
    xs, ys = _sensor_xy(pmap.geometry)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    mask = (X - xy[0]) ** 2 + (Y - xy[1]) ** 2 <= radius_cm ** 2
    assert mask.any(), "radius too small to contain any sensor"
    return float(pmap.grid[mask].max())


def _argmax_xy(pmap: PressureMap) -> tuple[float, float]:
    """(x, y) in cm of the highest-pressure sensor."""
    i, j = np.unravel_index(int(np.argmax(pmap.grid)), pmap.grid.shape)
    xs, ys = _sensor_xy(pmap.geometry)
    return (float(xs[i]), float(ys[j]))


# ---------------------------------------------------------------------------
# scenario structure + pose_at
# ---------------------------------------------------------------------------

def test_default_scenario_structure():
    sc = default_demo_scenario()
    assert [p.t for p in sc.poses] == [0.0, 35.0, 130.0, 190.0, 260.0]
    assert [p.posture for p in sc.poses] == [
        Posture.LEFT_SIDE, Posture.RIGHT_SIDE, Posture.SUPINE,
        Posture.LEFT_SIDE, Posture.LEFT_SIDE,
    ]
    assert [p.label for p in sc.poses] == [
        "settle_left", "flip_right", "roll_supine", "back_left", "night_end",
    ]
    assert sc.move_duration_s == 6.0


def test_pose_at_static_segments():
    sc = default_demo_scenario()
    p0 = sc.pose_at(0.0)                       # first pose active from t=0
    assert (p0.posture, p0.label) == (Posture.LEFT_SIDE, "settle_left")
    assert p0.shoulder_xy_cm == (28.0, 32.0)
    p1 = sc.pose_at(50.0)
    assert (p1.posture, p1.label) == (Posture.RIGHT_SIDE, "flip_right")
    assert p1.shoulder_xy_cm == (28.0, 108.0)
    p2 = sc.pose_at(150.0)
    assert (p2.posture, p2.label) == (Posture.SUPINE, "roll_supine")
    assert (p2.head_xy_cm, p2.hip_xy_cm) == ((15.0, 70.0), (95.0, 70.0))


def test_pose_at_transition_midpoint():
    sc = default_demo_scenario()
    mid = sc.pose_at(35.0)                      # exact midpoint of the window
    assert mid.posture is Posture.RIGHT_SIDE    # s == 0.5 -> new posture
    assert mid.label == "moving"
    assert mid.shoulder_xy_cm == pytest.approx((28.0, 70.0))
    assert mid.head_xy_cm == pytest.approx((15.0, 70.0))
    assert mid.hip_xy_cm == pytest.approx((95.0, 70.0))
    # early half of the window: old posture still rules, keypoints lerping
    early = sc.pose_at(33.0)
    assert early.posture is Posture.LEFT_SIDE
    assert early.label == "moving"
    assert 32.0 < early.shoulder_xy_cm[1] < 70.0
    # continuity at the window edges
    assert sc.pose_at(32.0).label == "moving"
    assert sc.pose_at(32.0).shoulder_xy_cm == pytest.approx((28.0, 32.0))
    assert sc.pose_at(31.9).label == "settle_left"


def test_pose_at_keypoints_blend_monotonically():
    sc = default_demo_scenario()
    ys = [sc.pose_at(t).shoulder_xy_cm[1]
          for t in (32.0, 33.5, 35.0, 36.5, 38.0)]
    assert ys[0] == pytest.approx(32.0)
    assert ys[-1] == pytest.approx(108.0)
    assert all(a < b for a, b in zip(ys, ys[1:]))


def test_scenario_holds_last_pose_past_end():
    sc = default_demo_scenario()
    last = sc.poses[-1]
    end = sc.pose_at(300.0)
    assert end.t == 300.0
    assert end.posture is last.posture
    assert end.label == last.label
    assert end.shoulder_xy_cm == last.shoulder_xy_cm
    assert end.head_xy_cm == last.head_xy_cm
    assert end.hip_xy_cm == last.hip_xy_cm
    # the 260 s boundary still blurs into a "moving" window [257, 263]
    assert sc.pose_at(262.0).label == "moving"
    assert sc.pose_at(265.0).label == "night_end"


def test_scenario_defaults_and_single_pose_hold():
    pose = BodyPose(0.0, Posture.SUPINE, (30.0, 70.0), (15.0, 70.0),
                    (95.0, 70.0), "only")
    sc = SleepScenario([pose])
    assert sc.move_duration_s == 6.0
    assert sc.pose_at(123.4).posture is Posture.SUPINE
    assert sc.pose_at(123.4).label == "only"


def test_scenario_rejects_empty_pose_list():
    with pytest.raises(ValueError):
        SleepScenario([])


def test_body_pose_is_frozen():
    pose = BodyPose(0.0, Posture.LEFT_SIDE, (28.0, 32.0), (15.0, 30.0),
                    (95.0, 34.0), "settle_left")
    with pytest.raises(FrozenInstanceError):
        pose.t = 1.0


# ---------------------------------------------------------------------------
# pressure-map synthesis acceptance
# ---------------------------------------------------------------------------

def test_side_shoulder_peak_in_range():
    """Pinned: max pressure within 10 cm of shoulder_xy lands in [70, 100]."""
    sc = default_demo_scenario()
    sleeper = SimulatedSleeper(sc)              # default noise 1.5, seed 7
    for t in (20.0, 60.0):
        pose = sc.pose_at(t)
        pmap = sleeper.pressure_map(t)
        peak = _peak_near(pmap, pose.shoulder_xy_cm, radius_cm=10.0)
        assert 70.0 <= peak <= 100.0
    assert sc.pose_at(20.0).shoulder_xy_cm[1] < 50.0   # LEFT hugs left edge
    assert sc.pose_at(60.0).shoulder_xy_cm[1] > 90.0   # RIGHT hugs right edge


def test_shoulder_is_dominant_peak():
    """Side maps show the shoulder (acromion point load) as the global peak."""
    sleeper = SimulatedSleeper(default_demo_scenario())
    pmap = sleeper.pressure_map(20.0)
    x, y = _argmax_xy(pmap)
    assert np.hypot(x - 28.0, y - 32.0) < 12.0


def test_supine_left_right_symmetry():
    """Pinned: |sum(left half) - sum(right half)| / total < 0.18 for supine."""
    sc = default_demo_scenario()
    for noise, bound in ((0.0, 0.02), (1.5, 0.18)):
        sleeper = SimulatedSleeper(sc, noise_mmhg=noise, seed=11)
        g = sleeper.pressure_map(150.0).grid
        left, right = g[:, :12], g[:, 12:]
        asym = abs(float(left.sum()) - float(right.sum())) / float(g.sum())
        assert asym < bound


def test_empty_bed_below_body_threshold():
    """Pinned: EMPTY posture grid max < 8 mmHg (the body threshold)."""
    empty_sc = SleepScenario([BodyPose(0.0, Posture.EMPTY, (28.0, 70.0),
                                       (15.0, 70.0), (95.0, 70.0), "empty")])
    sleeper = SimulatedSleeper(empty_sc, noise_mmhg=1.5, seed=7)
    for t in (0.0, 5.0, 10.0):
        pmap = sleeper.pressure_map(t)
        assert pmap.peak_mmhg < 8.0
        assert pmap.loaded_fraction(8.0) == 0.0


def test_transition_map_blobs_displaced():
    """Pinned: mid-window frames show blobs displaced between both positions."""
    sc = default_demo_scenario()
    sleeper = SimulatedSleeper(sc, noise_mmhg=0.0, seed=7)
    before = sleeper.pressure_map(20.0)         # settled on the left
    mid = sleeper.pressure_map(35.0)            # mid-flip left -> right

    # the dominant blob sits at the lerped midpoint, not at either end
    x, y = _argmax_xy(mid)
    assert np.hypot(x - 28.0, y - 70.0) < 10.0
    assert np.hypot(x - 28.0, y - 32.0) > 20.0
    assert np.hypot(x - 28.0, y - 108.0) > 20.0

    # all three tracked keypoints are mid-flight and still loaded
    assert _peak_near(mid, (28.0, 70.0), radius_cm=8.0) > 60.0    # shoulder
    assert _peak_near(mid, (15.0, 70.0), radius_cm=8.0) > 30.0    # head
    assert _peak_near(mid, (95.0, 70.0), radius_cm=10.0) > 50.0  # pelvis

    # the old left-edge shoulder spot has lost its load mid-flip
    settled_old = _peak_near(before, (28.0, 32.0), radius_cm=4.0)
    mid_old = _peak_near(mid, (28.0, 32.0), radius_cm=4.0)
    assert mid_old < 0.5 * settled_old


def test_dropout_zeroes_roughly_expected_fraction():
    """Pinned: dropout_prob ~ 0.05 zeroes roughly that fraction (loose bounds)."""
    sc = default_demo_scenario()
    clean = SimulatedSleeper(sc, noise_mmhg=1.5, dropout_prob=0.0, seed=7)
    drop = SimulatedSleeper(sc, noise_mmhg=1.5, dropout_prob=0.05, seed=7)
    loaded = 0
    zeroed = 0
    for t in (20.0, 21.0, 22.0):
        body = clean.pressure_map(t).grid > 12.0          # under-body sensors
        loaded += int(body.sum())
        zeroed += int((drop.pressure_map(t).grid == 0.0)[body].sum())
    frac = zeroed / loaded
    assert 0.01 <= frac <= 0.12

    # a heavy dropout rate gives an unambiguous signal
    heavy = SimulatedSleeper(sc, noise_mmhg=1.5, dropout_prob=0.5, seed=7)
    body = clean.pressure_map(25.0).grid > 12.0
    frac50 = float((heavy.pressure_map(25.0).grid == 0.0)[body].mean())
    assert 0.35 <= frac50 <= 0.65


def test_noise_and_dropout_keep_grid_finite_and_nonnegative():
    sc = default_demo_scenario()
    sleeper = SimulatedSleeper(sc, noise_mmhg=25.0, dropout_prob=0.3, seed=3)
    for t in (20.0, 35.0, 60.0, 150.0, 300.0):
        pmap = sleeper.pressure_map(t)
        assert pmap.is_valid()
        assert pmap.grid.shape == (32, 24)
        assert np.isfinite(pmap.grid).all()
        assert (pmap.grid >= 0.0).all()


def test_prone_and_unknown_render_safely():
    prone_sc = SleepScenario([BodyPose(0.0, Posture.PRONE, (30.0, 70.0),
                                      (15.0, 70.0), (95.0, 70.0), "prone")])
    prone = SimulatedSleeper(prone_sc, noise_mmhg=1.5, seed=7)
    pmap = prone.pressure_map(0.0)
    assert pmap.is_valid()
    assert pmap.peak_mmhg > 30.0               # chest band (50 mmHg) is loaded

    unknown_sc = SleepScenario([BodyPose(0.0, Posture.UNKNOWN, (28.0, 32.0),
                                         (15.0, 30.0), (95.0, 34.0), "unknown")])
    unknown = SimulatedSleeper(unknown_sc, noise_mmhg=1.5, seed=7)
    umap = unknown.pressure_map(0.0)
    assert umap.is_valid()
    assert umap.peak_mmhg < 8.0                # noise only: never looks like a body


# ---------------------------------------------------------------------------
# reader + shape invariants
# ---------------------------------------------------------------------------

def test_read_delegates_to_pressure_map():
    sleeper = SimulatedSleeper(default_demo_scenario(), noise_mmhg=0.0)
    sentinel = PressureMap(grid=np.zeros((32, 24)), t=42.0,
                           geometry=MattressGeometry())
    sleeper.pressure_map = lambda t: sentinel   # type: ignore[method-assign]
    reader = SimulatedSensorReader(sleeper)
    assert reader.read(42.0) is sentinel
    assert reader.read(0.0) is sentinel


def test_reader_returns_valid_maps():
    reader = SimulatedSensorReader(SimulatedSleeper(default_demo_scenario()))
    for t in (0.0, 35.0, 150.0):
        pmap = reader.read(t)
        assert isinstance(pmap, PressureMap)
        assert pmap.t == t
        assert pmap.is_valid()


def test_all_maps_correct_shape_including_custom_geometry():
    sc = default_demo_scenario()
    sleeper = SimulatedSleeper(sc)
    for t in (0.0, 10.0, 33.0, 35.0, 50.0, 129.0, 150.0, 189.0,
              200.0, 259.0, 262.0, 300.0):
        pmap = sleeper.pressure_map(t)
        assert pmap.grid.shape == (32, 24)
        assert pmap.t == t
        assert pmap.is_valid()

    geo = MattressGeometry(sensor_rows=16, sensor_cols=12)
    small = SimulatedSleeper(sc, geometry=geo)
    pmap = small.pressure_map(20.0)
    assert pmap.grid.shape == (16, 12)
    assert pmap.geometry is geo
    assert pmap.is_valid()