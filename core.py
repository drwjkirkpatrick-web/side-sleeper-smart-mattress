"""core.py — shared domain model for the side-sleeper smart-mattress program.

A mattress for side sleepers: a dense grid of pressure sensors locates the
down-side shoulder, and a coarser grid of independently inflatable cells
slowly lowers support under that shoulder (a "crater") so it can sink in.
Letting the shoulder drop brings the neck closer to neutral on the SAME
pillow — less over-contraction of the down-side scalenes and upper
trapezius, less narrowing of the costoclavicular space of the thoracic
outlet, and more room inside the glenohumeral joint.  Every cell change is
slew-rate-limited and gated on stillness so the sleeper is never woken by
their own bed.

Project-wide conventions
------------------------
pressure : mmHg  (interface-pressure proxy between body and mattress)
length   : cm
time     : seconds
row 0    : HEAD end of the mattress; row indices grow toward the feet
(x, y)   : x = cm from the head end (along the length),
           y = cm from the LEFT edge (across the width)
(r, c)   : air-cell row (head->feet), column (left->right)

Posture semantics: LEFT_SIDE = lying ON the left shoulder, so the torso
mass hugs the LEFT edge of the bed (low y); RIGHT_SIDE is the mirror.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

# --- cell height model (fixed-load approximation) ----------------------------
CELL_HEIGHT_MIN_CM = 6.0   # cell fully deflated
CELL_HEIGHT_MAX_CM = 14.0  # cell fully inflated


class Posture(Enum):
    """Body posture as detected from the pressure map."""

    EMPTY = "empty"          # nobody in bed
    LEFT_SIDE = "left_side"    # lying on the LEFT (down-side) shoulder
    RIGHT_SIDE = "right_side"  # lying on the RIGHT (down-side) shoulder
    SUPINE = "supine"
    PRONE = "prone"          # reserved for future hardware; v1 detector never emits it
    UNKNOWN = "unknown"      # ambiguous -> the system must NOT actuate


SIDE_POSTURES = (Posture.LEFT_SIDE, Posture.RIGHT_SIDE)


@dataclass(frozen=True)
class MattressGeometry:
    """Physical layout: a dense sensor grid plus a coarser grid of air cells."""

    length_cm: float = 190.0
    width_cm: float = 140.0
    sensor_rows: int = 32
    sensor_cols: int = 24
    cell_rows: int = 10
    cell_cols: int = 8

    @property
    def sensor_row_pitch_cm(self) -> float:
        return self.length_cm / self.sensor_rows

    @property
    def sensor_col_pitch_cm(self) -> float:
        return self.width_cm / self.sensor_cols

    @property
    def cell_row_pitch_cm(self) -> float:
        return self.length_cm / self.cell_rows

    @property
    def cell_col_pitch_cm(self) -> float:
        return self.width_cm / self.cell_cols

    def sensor_center_xy_cm(self, i: int, j: int) -> tuple[float, float]:
        return ((i + 0.5) * self.sensor_row_pitch_cm,
                (j + 0.5) * self.sensor_col_pitch_cm)

    def cell_center_xy_cm(self, r: int, c: int) -> tuple[float, float]:
        return ((r + 0.5) * self.cell_row_pitch_cm,
                (c + 0.5) * self.cell_col_pitch_cm)

    def cell_of_xy_cm(self, x: float, y: float) -> tuple[int, int]:
        r = int(x / self.cell_row_pitch_cm)
        c = int(y / self.cell_col_pitch_cm)
        return (min(max(r, 0), self.cell_rows - 1),
                min(max(c, 0), self.cell_cols - 1))

    def clamp_xy_cm(self, x: float, y: float) -> tuple[float, float]:
        return (min(max(x, 0.0), self.length_cm),
                min(max(y, 0.0), self.width_cm))

    def all_cells(self) -> list[tuple[int, int]]:
        return [(r, c) for r in range(self.cell_rows)
                for c in range(self.cell_cols)]

    def dist_cm(self, a: tuple[float, float], b: tuple[float, float]) -> float:
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))


@dataclass(frozen=True)
class PressureMap:
    """One frame from the sensor grid.  grid[i, j] = mmHg at sensor (i, j);
    row 0 is the head end.  x grows toward the feet, y grows left->right."""

    grid: np.ndarray
    t: float
    geometry: MattressGeometry = field(default_factory=MattressGeometry)

    @property
    def peak_mmhg(self) -> float:
        return float(self.grid.max())

    def loaded_fraction(self, threshold_mmhg: float) -> float:
        return float((self.grid >= threshold_mmhg).mean())

    def is_valid(self) -> bool:
        g = self.grid
        if not isinstance(g, np.ndarray):
            return False
        if g.shape != (self.geometry.sensor_rows, self.geometry.sensor_cols):
            return False
        return bool(np.isfinite(g).all() and (g >= 0).all())


@dataclass(frozen=True)
class Landmarks:
    """What the detector saw in one frame."""

    t: float
    posture: Posture
    shoulder_xy_cm: Optional[tuple[float, float]] = None  # (x, y) cm, down-side shoulder
    shoulder_peak_mmhg: float = 0.0
    shoulder_confidence: float = 0.0                       # 0..1
    head_xy_cm: Optional[tuple[float, float]] = None
    hip_xy_cm: Optional[tuple[float, float]] = None
    blob_count: int = 0
    loaded_fraction: float = 0.0


@dataclass(frozen=True)
class MoveState:
    """What the tracker believes about movement right now."""

    t: float
    moving: bool
    still_for_s: float          # seconds since movement ended (0 while moving)
    posture_stable: bool       # same posture for >= cfg.stable_posture_s
    settled: bool              # side posture + still + past the stillness gate
    shoulder_xy_cm: Optional[tuple[float, float]] = None  # EMA-smoothed position


@dataclass(frozen=True)
class CellTarget:
    """One air cell's commanded target and why."""

    r: int
    c: int
    target_mmhg: float
    reason: str  # "shoulder_unload" | "taper" | "head_guard" | "base"


@dataclass(frozen=True)
class CraterPlan:
    """The isolation plan: which cells drop for the shoulder crater."""

    t: float
    shoulder_xy_cm: tuple[float, float]
    inner: frozenset[tuple[int, int]]                  # full unload cells
    taper: dict[tuple[int, int], float]                # taper cells -> target mmHg
    head_guard: frozenset[tuple[int, int]]             # never-lowered head cells
    unload_target_mmhg: float
    base_mmhg: float


@dataclass(frozen=True)
class SafetyVerdict:
    """The safety supervisor's ruling for one tick."""

    ok: bool                     # False = fault condition present
    fail_safe: bool              # True -> engine must apply uniform base this tick
    reasons: tuple[str, ...] = ()
    clamped: tuple[tuple[int, int], ...] = ()  # cells whose targets were clamped
    manual_override: bool = False


@dataclass(frozen=True)
class EngineFrame:
    """Everything one control tick produced, for logging and the CLI."""

    t: float
    dt: float
    posture: Posture
    moving: bool
    settled: bool
    fail_safe: bool
    safety_ok: bool
    safety_reasons: tuple[str, ...]
    shoulder_xy_cm: Optional[tuple[float, float]]
    shoulder_peak_mmhg: float       # measured peak under the shoulder region
    support_inner_mmhg: float       # current avg pressure in the crater inner cells
    crater_delta_mmhg: float        # base - support_inner (how far unloaded)
    shoulder_relief_cm: float       # estimated physical sink of the shoulder
    targets: dict[tuple[int, int], float]
    pressures: dict[tuple[int, int], float]


@dataclass(frozen=True)
class MattressConfig:
    """All tunables with clinical defaults.

    * unload target 26 mmHg sits below the ~32 mmHg interface-pressure
      reference associated with capillary perfusion: tissue over the acromion
      stays perfused while the joint gets room to sink.
    * max rate 0.45 mmHg/s means a full 19 mmHg transition takes >= 40 s —
      slow enough to stay below an adult's arousal threshold.
    * stillness gate 6 s: never move a cell under someone who is still
      settling; also freeze everything while they are moving.
    * head-guard radius: head/pillow cells are never lowered.  Dropping the
      shoulder reduces the neck's lateral-flexion demand for the EXISTING
      pillow; moving head support mid-sleep would undo that.
    """

    geometry: MattressGeometry = field(default_factory=MattressGeometry)

    # support pressures (mmHg)
    base_mmhg: float = 45.0
    unload_target_mmhg: float = 26.0
    floor_mmhg: float = 10.0
    ceiling_mmhg: float = 70.0

    # crater geometry (cm)
    inner_radius_cm: float = 9.0
    taper_radius_cm: float = 22.0
    head_guard_radius_cm: float = 14.0

    # actuation dynamics (sub-arousal by design)
    max_rate_mmhg_s: float = 0.45
    min_full_adjust_s: float = 40.0
    hard_step_mmhg: float = 3.0     # absolute per-tick cap, belt-and-suspenders
    deadband_mmhg: float = 2.0      # ignore target changes <= this once settled
    ema_alpha: float = 0.35          # target smoothing per tick

    # tracker
    stillness_gate_s: float = 6.0
    moving_window_s: float = 3.0
    moving_xy_threshold_cm: float = 4.0
    stable_posture_s: float = 4.0
    shoulder_ema_alpha: float = 0.5

    # detection
    body_threshold_mmhg: float = 8.0
    min_blob_sensors: int = 3

    # safety
    sensor_timeout_s: float = 5.0
    unknown_grace_s: float = 20.0
    engine_dt_s: float = 0.5


def pressure_to_height_cm(pressure_mmhg: float, cfg: MattressConfig) -> float:
    """Linear fixed-load cell model: pressure setpoint -> cell height (cm).

    Approximation for reporting how far the shoulder has physically sunk as
    its cells unload; real hardware would calibrate this curve.
    """
    span = cfg.ceiling_mmhg - cfg.floor_mmhg
    frac = min(max((pressure_mmhg - cfg.floor_mmhg) / span, 0.0), 1.0)
    return CELL_HEIGHT_MIN_CM + (CELL_HEIGHT_MAX_CM - CELL_HEIGHT_MIN_CM) * frac


def base_targets(cfg: MattressConfig) -> dict[tuple[int, int], CellTarget]:
    """A full-grid target map with every cell at base support."""
    return {(r, c): CellTarget(r, c, cfg.base_mmhg, "base")
            for (r, c) in cfg.geometry.all_cells()}


def uniform_pressures(cfg: MattressConfig,
                      value_mmhg: float) -> dict[tuple[int, int], float]:
    """A full-grid pressure state with every cell at one value."""
    return {(r, c): value_mmhg for (r, c) in cfg.geometry.all_cells()}