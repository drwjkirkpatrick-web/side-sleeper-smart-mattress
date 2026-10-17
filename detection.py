"""detection.py — body-landmark detection from one pressure-map frame (P3).

Threshold one PressureMap, flood-fill the 8-connected loaded regions
(from scratch — no scipy), score each blob, classify the blobs
anatomically along the mattress axis, and read the posture off the
lateral mass balance.  The resulting Landmarks drive everything
downstream (tracker, crater planner), so the detector is deliberately
conservative: it would rather report UNKNOWN than let the mattress
actuate on a guess.

Clinical rationale
------------------
* Lying on one's side, the acromion of the down-side shoulder carries
  the point load, so the highest-peak blob in the shoulder band marks
  the shoulder the crater should unload.
* The head prints smaller and lighter than the shoulder, so among blobs
  near the head end the SMALLEST one is the head.
* If head and shoulder merge into ONE blob there is no independent head
  fix: the merged blob is treated as the shoulder and head_xy_cm is
  left None — the planner's head guard then falls back to its static
  head zone (head/pillow cells are never lowered anyway).
* Side-lying mass hugs one lateral edge of the bed; supine mass balances
  across the midline.  LEFT_SIDE = lying ON the left shoulder (load
  near the LEFT edge, low y); RIGHT_SIDE is the mirror.
* Ambiguity always degrades conservatively: NaN sensors, fragments, or
  a side-like mass split with no shoulder blob become EMPTY/UNKNOWN
  with zero shoulder confidence — the bed never actuates on a guess.

Units and conventions (see core.py): mmHg, cm, s; grid row 0 = head end;
x grows toward the feet, y grows from the left edge.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from core import (SIDE_POSTURES, Landmarks, MattressConfig, MattressGeometry,
                  Posture, PressureMap)

# --- anatomical bands along the mattress axis (cm from the head end) --------
# Pinned by the P3 contract; x = 0 is the head end.
_HEAD_X_MAX_CM = 32.0          # head prints: centroid this close to head end
_SHOULDER_X_MIN_CM = 18.0      # shoulder band: x in [18, 62]
_SHOULDER_X_MAX_CM = 62.0
_PELVIS_X_MAX_CM = 132.0       # pelvis band: x in (62, 132]; beyond = legs

# Posture thresholds pinned by the P3 contract.
_SIDE_IMBALANCE = 0.18         # |mass_left - mass_right| / total >= -> side
_EMPTY_TOTAL_FACTOR = 20.0     # total mass < factor * body_threshold -> EMPTY

# 8-connected (row, col) neighborhood for the flood fill.
_NEIGHBORS8 = ((-1, -1), (-1, 0), (-1, 1),
               (0, -1),           (0, 1),
               (1, -1),  (1, 0),  (1, 1))


@dataclass(frozen=True)
class Blob:
    """One 8-connected region of loaded sensors (a body print).

    center_xy_cm : centroid in cm — unweighted mean of the member sensor
                   centers (x from the head end, y from the left edge).
    peak_mmhg    : highest sensor reading inside the blob.
    area_sensors : how many sensors the blob covers.
    cells        : member (row, col) indices, in flood-fill order.
    bbox_cm      : (x_min, y_min, x_max, y_max) of the member sensor
                   centers, in cm.
    """

    center_xy_cm: tuple[float, float]
    peak_mmhg: float
    area_sensors: int
    cells: tuple[tuple[int, int], ...]
    bbox_cm: tuple[float, float, float, float]


def _coerce_grid(pmap: PressureMap) -> Optional[np.ndarray]:
    """Return pmap.grid as a 2-D float ndarray, or None if unreadable.

    Never raises: an unreadable or non-2-D grid is treated like a NaN
    frame — the caller degrades to UNKNOWN landmarks and the safety
    layer fail-safes to uniform base support.
    """
    try:
        grid = np.asarray(pmap.grid, dtype=float)
    except (TypeError, ValueError):
        return None
    if grid.ndim != 2:
        return None
    return grid


def _blob_from_cells(cells: list[tuple[int, int]], grid: np.ndarray,
                     geometry: MattressGeometry) -> Blob:
    """Aggregate member-sensor stats for one blob (centroid, peak, bbox)."""
    centers = [geometry.sensor_center_xy_cm(i, j) for (i, j) in cells]
    xs = [c[0] for c in centers]
    ys = [c[1] for c in centers]
    peak = max(float(grid[i, j]) for (i, j) in cells)
    return Blob(center_xy_cm=(sum(xs) / len(xs), sum(ys) / len(ys)),
                peak_mmhg=peak,
                area_sensors=len(cells),
                cells=tuple(cells),
                bbox_cm=(min(xs), min(ys), max(xs), max(ys)))


def find_blobs(pmap: PressureMap, cfg: MattressConfig) -> list[Blob]:
    """All 8-connected loaded regions with >= cfg.min_blob_sensors sensors.

    A sensor is loaded when it reads >= cfg.body_threshold_mmhg.  The
    labeling is a from-scratch BFS flood fill over a visited array (no
    scipy).  NaN readings never compare as loaded, so a partially broken
    frame simply loses those sensors instead of raising.
    """
    grid = _coerce_grid(pmap)
    if grid is None:
        return []
    rows, cols = grid.shape
    loaded = grid >= cfg.body_threshold_mmhg
    visited = np.zeros((rows, cols), dtype=bool)
    blobs: list[Blob] = []
    for i0 in range(rows):
        for j0 in range(cols):
            if visited[i0, j0] or not loaded[i0, j0]:
                continue
            # BFS over the not-yet-visited part of this connected region.
            cells: list[tuple[int, int]] = []
            queue = deque(((i0, j0),))
            visited[i0, j0] = True
            while queue:
                i, j = queue.popleft()
                cells.append((i, j))
                for di, dj in _NEIGHBORS8:
                    ni, nj = i + di, j + dj
                    if (0 <= ni < rows and 0 <= nj < cols
                            and loaded[ni, nj] and not visited[ni, nj]):
                        visited[ni, nj] = True
                        queue.append((ni, nj))
            if len(cells) >= cfg.min_blob_sensors:
                blobs.append(_blob_from_cells(cells, grid, pmap.geometry))
    return blobs


def _pick_head(blobs: list[Blob]) -> Optional[Blob]:
    """Smallest-area blob with centroid x < 32 cm (the head band).

    The head prints lighter — and so smaller — than the shoulder, so
    area is the discriminator.  Ties break toward the head end.
    """
    candidates = [b for b in blobs if b.center_xy_cm[0] < _HEAD_X_MAX_CM]
    if not candidates:
        return None
    return min(candidates, key=lambda b: (b.area_sensors, b.center_xy_cm[0]))


def _pick_shoulder(blobs: list[Blob]) -> Optional[Blob]:
    """Highest-peak blob with centroid x in [18, 62] cm.

    The down-side acromion carries the point load, so peak pressure —
    not area — identifies the shoulder to unload.  Ties break toward the
    larger print (more mass = more likely the real shoulder).
    """
    candidates = [b for b in blobs
                  if _SHOULDER_X_MIN_CM <= b.center_xy_cm[0] <= _SHOULDER_X_MAX_CM]
    if not candidates:
        return None
    return max(candidates, key=lambda b: (b.peak_mmhg, b.area_sensors))


def _pick_pelvis(blobs: list[Blob]) -> Optional[Blob]:
    """Highest-peak blob with centroid x in (62, 132] cm; legs are ignored."""
    candidates = [b for b in blobs
                  if _SHOULDER_X_MAX_CM < b.center_xy_cm[0] <= _PELVIS_X_MAX_CM]
    if not candidates:
        return None
    return max(candidates, key=lambda b: (b.peak_mmhg, b.area_sensors))


def _unknown_landmarks(t: float) -> Landmarks:
    """The pinned all-zero UNKNOWN frame (used by the non-finite guard)."""
    return Landmarks(t=t, posture=Posture.UNKNOWN, shoulder_xy_cm=None,
                     shoulder_peak_mmhg=0.0, shoulder_confidence=0.0,
                     head_xy_cm=None, hip_xy_cm=None, blob_count=0,
                     loaded_fraction=0.0)


def _classify_posture(grid: np.ndarray, total: float, cfg: MattressConfig,
                      geometry: MattressGeometry,
                      shoulder_blob: Optional[Blob]) -> Posture:
    """Posture from the lateral mass balance of the whole grid.

    EMPTY when the frame carries less than 20 body-thresholds of total
    pressure (sparse fragments / residual noise); LEFT/RIGHT_SIDE when
    at least 18% of the mass sits on one side of the midline; SUPINE
    when left and right balance.  A side-like split with no anatomical
    shoulder blob degrades to UNKNOWN — the system must never actuate
    on a guess.
    """
    if total <= 0.0 or total < _EMPTY_TOTAL_FACTOR * cfg.body_threshold_mmhg:
        # total <= 0 is a never-raise hardening for a zero-size divisor;
        # any valid map with a loaded sensor has total > 0 anyway.
        return Posture.EMPTY
    col_y = (np.arange(grid.shape[1], dtype=float) + 0.5) * geometry.sensor_col_pitch_cm
    left_cols = col_y < geometry.width_cm / 2.0
    mass_left = float(grid[:, left_cols].sum())
    mass_right = total - mass_left
    if abs(mass_left - mass_right) / total >= _SIDE_IMBALANCE:
        # LEFT_SIDE = lying ON the left shoulder: load hugs the LEFT edge.
        posture = (Posture.LEFT_SIDE if mass_left > mass_right
                   else Posture.RIGHT_SIDE)
        if shoulder_blob is None:
            return Posture.UNKNOWN
        return posture
    return Posture.SUPINE


def detect_landmarks(pmap: PressureMap, cfg: MattressConfig) -> Landmarks:
    """Detect posture and body landmarks in a single pressure map.

    Never raises: unreadable, non-finite, or empty frames come back as
    UNKNOWN/EMPTY Landmarks with zero shoulder confidence, so a broken
    sensor frame can never reach the actuation path as a guess.
    """
    # (1) Guard: any non-finite reading (or an unreadable / non-2-D grid)
    # invalidates the whole frame -> UNKNOWN, everything zeroed.
    grid = _coerce_grid(pmap)
    if grid is None or not bool(np.isfinite(grid).all()):
        return _unknown_landmarks(pmap.t)

    # (2) Nothing above the body threshold -> confidently EMPTY.
    loaded = grid >= cfg.body_threshold_mmhg
    if not bool(loaded.any()):
        return Landmarks(t=pmap.t, posture=Posture.EMPTY,
                         shoulder_xy_cm=None, shoulder_peak_mmhg=0.0,
                         shoulder_confidence=1.0, head_xy_cm=None,
                         hip_xy_cm=None, blob_count=0,
                         loaded_fraction=float(loaded.mean()))

    # (3)-(4) 8-connected blobs (flood fill) with per-blob stats.
    blobs = find_blobs(pmap, cfg)

    # (5) Anatomical classification along the mattress axis (x = 0 at the
    # head end).  Blobs past x = 132 are legs and are ignored.
    shoulder_blob = _pick_shoulder(blobs)
    pelvis_blob = _pick_pelvis(blobs)
    head_blob = _pick_head(blobs)
    head_xy: Optional[tuple[float, float]] = (
        head_blob.center_xy_cm if head_blob is not None else None)
    if shoulder_blob is not None and head_blob is shoulder_blob:
        # Head and shoulder printed as ONE blob: no independent head fix
        # exists.  Keep the merged print as the shoulder (it contains
        # the acromion peak) and report no head — the planner's head
        # guard then falls back to its static head zone.
        head_xy = None
    hip_xy: Optional[tuple[float, float]] = (
        pelvis_blob.center_xy_cm if pelvis_blob is not None else None)

    # (6) Posture from the lateral mass balance.
    posture = _classify_posture(grid, float(grid.sum()), cfg,
                                pmap.geometry, shoulder_blob)

    # (7)-(8) Shoulder fields only for a confident side posture; every
    # other posture reports None / 0.0 so nothing downstream actuates.
    shoulder_xy: Optional[tuple[float, float]] = None
    shoulder_peak = 0.0
    confidence = 0.0
    if posture in SIDE_POSTURES and shoulder_blob is not None:
        shoulder_xy = shoulder_blob.center_xy_cm
        shoulder_peak = shoulder_blob.peak_mmhg
        # Pinned blend of contact area and acromion peak load; a clean
        # side print (peak ~85 mmHg, 6+ sensors) lands well above 0.6.
        confidence = min(1.0, max(0.0,
                                  0.25 * shoulder_blob.area_sensors / 6.0
                                  + 0.75 * shoulder_blob.peak_mmhg / 95.0))

    # (9) Assemble the frame.
    return Landmarks(t=pmap.t, posture=posture, shoulder_xy_cm=shoulder_xy,
                     shoulder_peak_mmhg=shoulder_peak,
                     shoulder_confidence=confidence, head_xy_cm=head_xy,
                     hip_xy_cm=hip_xy, blob_count=len(blobs),
                     loaded_fraction=float(loaded.mean()))