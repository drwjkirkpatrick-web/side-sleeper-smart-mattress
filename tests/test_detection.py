"""tests/test_detection.py — P3 landmark detection acceptance tests.

Every pressure map is built DIRECTLY with numpy via a local anisotropic
gaussian-blob helper.  No sibling module (sensors, tracker, planner, ...)
is imported — only the frozen core contract and detection itself.

Fixture geometry (why sx=2.5, sy=6.0): the synthetic head and shoulder
prints sit ~13 cm apart along the mattress axis, so each blob is narrow
along x (sx) to keep neighboring prints from merging through their
tails, and wide along y (sy) so each print still covers enough sensors
to survive the min_blob_sensors filter.
"""
from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from core import MattressConfig, MattressGeometry, Posture, PressureMap
from detection import Blob, detect_landmarks, find_blobs

GEOM = MattressGeometry()
CFG = MattressConfig()
ROWS, COLS = GEOM.sensor_rows, GEOM.sensor_cols
X = (np.arange(ROWS) + 0.5) * GEOM.sensor_row_pitch_cm   # sensor x, cm
Y = (np.arange(COLS) + 0.5) * GEOM.sensor_col_pitch_cm   # sensor y, cm


# --- local map builders (numpy only) -----------------------------------------

def stamp(grid, cx, cy, peak, sx=2.5, sy=6.0):
    """Add an anisotropic gaussian pressure blob (mmHg) onto ``grid``."""
    grid += peak * np.exp(-(((X[:, None] - cx) ** 2) / (2.0 * sx * sx)
                            + ((Y[None, :] - cy) ** 2) / (2.0 * sy * sy)))
    return grid


def pmap_of(grid, t=10.0):
    return PressureMap(grid=grid, t=t, geometry=GEOM)


def zeros():
    return np.zeros((ROWS, COLS))


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def left_side_map():
    """Pinned acceptance fixture: head (15,30) 45, shoulder (28,32) 85,
    pelvis (95,34) 65 mmHg — a left-side sleeper hugging the left edge."""
    g = zeros()
    stamp(g, 15.0, 30.0, 45.0)
    stamp(g, 28.0, 32.0, 85.0)
    stamp(g, 95.0, 34.0, 65.0)
    return pmap_of(g)


# --- posture + landmark acceptance --------------------------------------------

def test_left_side_synthetic():
    lm = detect_landmarks(left_side_map(), CFG)
    assert lm.t == 10.0
    assert lm.posture is Posture.LEFT_SIDE
    assert lm.shoulder_xy_cm is not None
    assert dist(lm.shoulder_xy_cm, (28.0, 32.0)) <= 5.0
    assert lm.shoulder_confidence > 0.6
    assert lm.head_xy_cm is not None
    assert dist(lm.head_xy_cm, (15.0, 30.0)) <= 5.0
    assert lm.hip_xy_cm is not None
    assert 62.0 < lm.hip_xy_cm[0] <= 132.0
    assert dist(lm.hip_xy_cm, (95.0, 34.0)) <= 6.0
    assert lm.blob_count == 3
    assert 0.0 < lm.loaded_fraction < 1.0


def test_mirrored_right_side():
    g = zeros()
    stamp(g, 15.0, 110.0, 45.0)   # head near the RIGHT edge
    stamp(g, 28.0, 108.0, 85.0)   # down-side shoulder
    stamp(g, 95.0, 106.0, 65.0)   # pelvis
    lm = detect_landmarks(pmap_of(g), CFG)
    assert lm.posture is Posture.RIGHT_SIDE
    assert lm.shoulder_xy_cm is not None
    assert dist(lm.shoulder_xy_cm, (28.0, 108.0)) <= 5.0
    assert lm.shoulder_confidence > 0.6
    assert lm.head_xy_cm is not None
    assert dist(lm.head_xy_cm, (15.0, 110.0)) <= 5.0


def test_symmetric_supine_has_no_shoulder():
    g = zeros()
    stamp(g, 15.0, 70.0, 45.0)   # head centered on the midline
    stamp(g, 40.0, 70.0, 70.0)   # torso print
    stamp(g, 95.0, 70.0, 65.0)   # pelvis
    lm = detect_landmarks(pmap_of(g), CFG)
    assert lm.posture is Posture.SUPINE
    assert lm.shoulder_xy_cm is None
    assert lm.shoulder_peak_mmhg == 0.0
    assert lm.shoulder_confidence == 0.0
    # Rule 8: head/hip are still reported for non-side postures.
    assert lm.head_xy_cm is not None
    assert dist(lm.head_xy_cm, (15.0, 70.0)) <= 5.0
    assert lm.hip_xy_cm is not None
    assert lm.blob_count == 3


def test_all_zeros_is_empty():
    lm = detect_landmarks(pmap_of(zeros()), CFG)
    assert lm.posture is Posture.EMPTY
    assert lm.shoulder_confidence == 1.0   # confidently nobody
    assert lm.shoulder_xy_cm is None
    assert lm.shoulder_peak_mmhg == 0.0
    assert lm.head_xy_cm is None
    assert lm.hip_xy_cm is None
    assert lm.blob_count == 0
    assert lm.loaded_fraction == 0.0


def test_low_noise_under_threshold_is_empty():
    rng = np.random.default_rng(42)
    g = rng.uniform(0.0, 7.5, size=(ROWS, COLS))   # everything < 8 mmHg
    lm = detect_landmarks(pmap_of(g), CFG)
    assert lm.posture is Posture.EMPTY
    assert lm.blob_count == 0
    assert lm.shoulder_xy_cm is None
    assert lm.shoulder_confidence == 1.0


def test_single_hip_blob_is_unknown_not_a_guess():
    g = zeros()
    stamp(g, 95.0, 34.0, 65.0)   # lateral pelvis print only
    lm = detect_landmarks(pmap_of(g), CFG)
    assert lm.posture is Posture.UNKNOWN   # side mass split, no shoulder blob
    assert lm.shoulder_xy_cm is None
    assert lm.shoulder_peak_mmhg == 0.0
    assert lm.shoulder_confidence == 0.0
    assert lm.hip_xy_cm is not None
    assert lm.blob_count == 1


def test_merged_head_shoulder_reports_no_head():
    g = zeros()
    stamp(g, 22.0, 30.0, 45.0)   # head close enough to the shoulder that
    stamp(g, 30.0, 32.0, 85.0)   # the two prints flood-fill as ONE blob
    stamp(g, 95.0, 34.0, 65.0)
    lm = detect_landmarks(pmap_of(g), CFG)
    assert lm.posture is Posture.LEFT_SIDE
    assert lm.head_xy_cm is None           # no independent head fix exists
    assert lm.shoulder_xy_cm is not None   # merged print acts as shoulder
    assert lm.shoulder_confidence > 0.6
    assert lm.blob_count == 2              # merged head+shoulder + pelvis


# --- blob extraction (8-connectivity, filtering) ------------------------------

def test_touching_blobs_are_one_8connected_blob():
    g = zeros()
    g[10:13, 10:13] = 50.0   # 3x3 bump A
    g[13:16, 13:16] = 50.0   # 3x3 bump B, touching A only at the corner
    blobs = find_blobs(pmap_of(g), CFG)
    assert len(blobs) == 1
    assert blobs[0].area_sensors == 18
    assert (12, 12) in blobs[0].cells
    assert (13, 13) in blobs[0].cells


def test_one_cell_diagonal_gap_keeps_two_blobs():
    g = zeros()
    g[10:13, 10:13] = 50.0
    g[14:17, 14:17] = 50.0   # nearest cells (12,12) and (14,14): one apart
    blobs = find_blobs(pmap_of(g), CFG)
    assert len(blobs) == 2
    assert [b.area_sensors for b in blobs] == [9, 9]


def test_speckles_below_min_blob_sensors_are_filtered():
    g = zeros()
    g[5, 5] = 50.0           # isolated single sensors
    g[20, 3] = 50.0
    g[28, 17] = 50.0
    g[8, 8] = 50.0           # a 2-sensor domino: still < min_blob_sensors
    g[8, 9] = 50.0
    assert find_blobs(pmap_of(g), CFG) == []
    # And the frame never actuates: side-like mass split, no blobs.
    lm = detect_landmarks(pmap_of(g), CFG)
    assert lm.posture is Posture.UNKNOWN
    assert lm.blob_count == 0
    assert lm.shoulder_xy_cm is None


def test_isolated_speckle_map_is_empty():
    g = zeros()
    g[5, 5] = 50.0
    g[20, 3] = 50.0
    g[28, 17] = 50.0           # total mass 150 < 20 * 8 -> EMPTY
    lm = detect_landmarks(pmap_of(g), CFG)
    assert lm.posture is Posture.EMPTY
    assert lm.blob_count == 0
    assert lm.loaded_fraction == pytest.approx(3.0 / (ROWS * COLS))
    assert lm.shoulder_xy_cm is None


def test_sparse_blob_low_total_is_empty_but_reports_blobs():
    g = zeros()
    g[15, 4:7] = 9.0           # one minimal 3-sensor blob, total 27 << 160
    lm = detect_landmarks(pmap_of(g), CFG)
    assert lm.posture is Posture.EMPTY
    assert lm.blob_count == 1
    assert lm.loaded_fraction == pytest.approx(3.0 / (ROWS * COLS))
    assert lm.hip_xy_cm is not None           # rule 8: hip still reported
    assert lm.shoulder_xy_cm is None
    assert lm.shoulder_confidence == 0.0


# --- invalid frames never raise, never actuate ---------------------------------

def test_nan_grid_is_unknown_without_raising():
    lm = detect_landmarks(pmap_of(np.full((ROWS, COLS), np.nan), t=3.5), CFG)
    assert lm.t == 3.5
    assert lm.posture is Posture.UNKNOWN
    assert lm.shoulder_xy_cm is None
    assert lm.shoulder_peak_mmhg == 0.0
    assert lm.shoulder_confidence == 0.0
    assert lm.head_xy_cm is None
    assert lm.hip_xy_cm is None
    assert lm.blob_count == 0
    assert lm.loaded_fraction == 0.0


def test_single_nan_sensor_poisons_the_frame():
    g = zeros()
    stamp(g, 28.0, 32.0, 85.0)
    g[0, 0] = np.nan
    lm = detect_landmarks(pmap_of(g), CFG)
    assert lm.posture is Posture.UNKNOWN
    assert lm.shoulder_xy_cm is None


def test_inf_sensor_is_unknown():
    g = zeros()
    stamp(g, 28.0, 32.0, 85.0)
    g[3, 3] = np.inf
    lm = detect_landmarks(pmap_of(g), CFG)
    assert lm.posture is Posture.UNKNOWN
    assert lm.blob_count == 0


# --- reported peak + dataclass contract ----------------------------------------

def test_reported_shoulder_peak_is_blob_neighborhood_max():
    pmap = left_side_map()
    lm = detect_landmarks(pmap, CFG)
    assert lm.shoulder_xy_cm is not None
    # Max over sensors within 12 cm of the detected shoulder centroid.
    nbhd = (((X[:, None] - lm.shoulder_xy_cm[0]) ** 2
             + (Y[None, :] - lm.shoulder_xy_cm[1]) ** 2) <= 12.0 ** 2)
    assert lm.shoulder_peak_mmhg == pytest.approx(float(pmap.grid[nbhd].max()))
    # The acromion makes the shoulder the dominant peak of the frame.
    assert lm.shoulder_peak_mmhg == pytest.approx(float(pmap.grid.max()))


def test_blob_dataclass_contract():
    pmap = left_side_map()
    blobs = find_blobs(pmap, CFG)
    assert len(blobs) == 3
    shoulder = max(blobs, key=lambda b: b.peak_mmhg)
    assert isinstance(shoulder, Blob)
    with pytest.raises(FrozenInstanceError):
        shoulder.peak_mmhg = 1.0
    assert all(0 <= i < ROWS and 0 <= j < COLS for (i, j) in shoulder.cells)
    assert shoulder.area_sensors == len(shoulder.cells) >= 3
    assert shoulder.peak_mmhg == pytest.approx(
        max(float(pmap.grid[i, j]) for (i, j) in shoulder.cells))
    xmin, ymin, xmax, ymax = shoulder.bbox_cm
    cx, cy = shoulder.center_xy_cm
    assert xmin <= cx <= xmax
    assert ymin <= cy <= ymax