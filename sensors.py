"""sensors.py — sensor layer + sleeper simulator (Prompt 2).

`SimulatedSensorReader.read(t) -> PressureMap` is the only reader interface
the rest of the program consumes; replacing that one class with a hardware
driver is the single change needed to move to a real bed.

The simulator synthesizes interface-pressure maps (mmHg) on the sensor grid
for every posture:

* Side lying presses the acromion into the mattress as a point load — the
  dominant cephalad peak (~85 mmHg).  That is exactly the landmark the
  crater must find and unload: dropping support there keeps tissue over
  the acromion perfused (below the ~32 mmHg capillary reference) and gives
  the glenohumeral joint room to sink.
* SUPINE is left/right symmetric by construction (balanced scapulae,
  pelvis, thigh band, heels), so a balanced load mass is a truthful supine
  signature for the detector.
* Posture transitions blend the three tracked keypoints (head, shoulder,
  hip) across the move window with a smoothstep and add movement
  turbulence, so the downstream tracker sees realistic mid-move frames it
  must treat as "do not actuate on a moving sleeper".
* Every frame carries per-sensor Gaussian noise and optional stuck-at-zero
  dropouts, forcing the detector and safety layers to be robust to the
  kind of garbage real FSR/velostat arrays produce.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from core import MattressGeometry, Posture, PressureMap

__all__ = [
    "BodyPose",
    "SleepScenario",
    "SimulatedSleeper",
    "SimulatedSensorReader",
    "default_demo_scenario",
]


# ---------------------------------------------------------------------------
# small math helpers
# ---------------------------------------------------------------------------

def _smoothstep(u: float) -> float:
    """C1-continuous ease-in/ease-out on [0, 1]; clamps outside it."""
    u = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
    return u * u * (3.0 - 2.0 * u)


def _lerp_xy(a: tuple[float, float], b: tuple[float, float],
             s: float) -> tuple[float, float]:
    """Component-wise linear blend of two (x, y) points."""
    return (a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s)


# ---------------------------------------------------------------------------
# pressure-bump tables
# ---------------------------------------------------------------------------

class _Bump(NamedTuple):
    """One Gaussian pressure blob.

    ``part`` names the body part.  The three tracked parts (head /
    shoulder / pelvis) are repositioned from the current pose's keypoint
    fields — during a move those keypoints are the lerped ones — while
    every other part stays at its posture's table position.
    """

    part: str        # "head" | "shoulder" | "pelvis" | "arm" | "thigh" | "scapula" | "chest" | "heel"
    x_cm: float
    y_cm: float
    peak_mmhg: float
    sigma_cm: float


# which pose field drives each tracked body part
_TRACKED_PART_FIELDS = {
    "head": "head_xy_cm",
    "shoulder": "shoulder_xy_cm",
    "pelvis": "hip_xy_cm",
}

# (x, y) = cm from head end / cm from LEFT edge; row 0 = head end.
_BUMP_TABLES: dict[Posture, tuple[_Bump, ...]] = {
    # Lying ON the left shoulder: torso mass hugs the LEFT edge (low y).
    Posture.LEFT_SIDE: (
        _Bump("head", 15.0, 30.0, 45.0, 5.0),
        _Bump("shoulder", 28.0, 32.0, 85.0, 6.5),   # acromion point load
        _Bump("arm", 38.0, 26.0, 30.0, 5.0),
        _Bump("pelvis", 95.0, 34.0, 65.0, 9.0),
        _Bump("thigh", 120.0, 38.0, 35.0, 7.0),
        _Bump("thigh", 135.0, 38.0, 40.0, 7.0),
        _Bump("thigh", 150.0, 39.0, 30.0, 7.0),
    ),
    # Exact mirror of LEFT_SIDE across the midline (y -> 140 - y).
    Posture.RIGHT_SIDE: (
        _Bump("head", 15.0, 110.0, 45.0, 5.0),
        _Bump("shoulder", 28.0, 108.0, 85.0, 6.5),
        _Bump("arm", 38.0, 114.0, 30.0, 5.0),
        _Bump("pelvis", 95.0, 106.0, 65.0, 9.0),
        _Bump("thigh", 120.0, 102.0, 35.0, 7.0),
        _Bump("thigh", 135.0, 102.0, 40.0, 7.0),
        _Bump("thigh", 150.0, 101.0, 30.0, 7.0),
    ),
    # Balanced along the midline: symmetric scapulae, pelvis, thighs, heels.
    Posture.SUPINE: (
        _Bump("head", 15.0, 70.0, 45.0, 5.0),
        _Bump("scapula", 30.0, 55.0, 40.0, 5.0),
        _Bump("scapula", 30.0, 85.0, 40.0, 5.0),
        _Bump("pelvis", 95.0, 70.0, 60.0, 9.0),
        _Bump("thigh", 115.0, 70.0, 35.0, 7.0),
        _Bump("thigh", 135.0, 70.0, 35.0, 7.0),
        _Bump("thigh", 155.0, 70.0, 30.0, 7.0),
        _Bump("heel", 178.0, 70.0, 25.0, 4.0),
    ),
    # Like SUPINE but a chest band replaces the scapulae (rarely exercised).
    Posture.PRONE: (
        _Bump("head", 15.0, 70.0, 45.0, 5.0),
        _Bump("chest", 30.0, 70.0, 50.0, 6.0),
        _Bump("pelvis", 95.0, 70.0, 60.0, 9.0),
        _Bump("thigh", 115.0, 70.0, 35.0, 7.0),
        _Bump("thigh", 135.0, 70.0, 35.0, 7.0),
        _Bump("thigh", 155.0, 70.0, 30.0, 7.0),
        _Bump("heel", 178.0, 70.0, 25.0, 4.0),
    ),
    Posture.EMPTY: (),    # nobody in bed: floor noise only
    Posture.UNKNOWN: (),  # ambiguous: never synthesize a body
}


# ---------------------------------------------------------------------------
# scenario model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BodyPose:
    """Where the body is at one scheduled instant of the scripted night.

    ``shoulder_xy_cm`` is the DOWN-SIDE shoulder — the landmark the whole
    program exists to unload.  ``t`` is the scheduled start time (s).
    """

    t: float
    posture: Posture
    shoulder_xy_cm: tuple[float, float]
    head_xy_cm: tuple[float, float]
    hip_xy_cm: tuple[float, float]
    label: str


class SleepScenario:
    """A scripted night: scheduled poses with blended transitions.

    The first pose is active from t = 0.  Around every boundary
    ``T = poses[k+1].t`` there is a transition window
    ``[T - move_duration_s/2, T + move_duration_s/2]``; inside it the three
    tracked keypoints smoothstep-lerp from pose k to pose k+1 and the
    label is ``"moving"``.  Past the last pose, it is held forever.
    """

    def __init__(self, poses: list[BodyPose], move_duration_s: float = 6.0) -> None:
        if not poses:
            raise ValueError("SleepScenario needs at least one pose")
        self.poses = list(poses)
        self.move_duration_s = float(move_duration_s)

    def pose_at(self, t: float) -> BodyPose:
        """Body configuration at time ``t`` (seconds)."""
        poses = self.poses
        d = self.move_duration_s

        # Transition window around each boundary (first match wins).
        for k in range(len(poses) - 1):
            T = poses[k + 1].t
            lo = T - d / 2.0
            hi = T + d / 2.0
            if lo <= t <= hi:
                a, b = poses[k], poses[k + 1]
                # d == 0 degenerates to an instantaneous switch at t == T.
                s = _smoothstep((t - lo) / d) if d > 0.0 else 1.0
                return BodyPose(
                    t=t,
                    posture=b.posture if s >= 0.5 else a.posture,
                    shoulder_xy_cm=_lerp_xy(a.shoulder_xy_cm, b.shoulder_xy_cm, s),
                    head_xy_cm=_lerp_xy(a.head_xy_cm, b.head_xy_cm, s),
                    hip_xy_cm=_lerp_xy(a.hip_xy_cm, b.hip_xy_cm, s),
                    label="moving",
                )

        # Outside every window: the latest pose scheduled at or before t
        # (the first pose covers t < poses[0].t too).
        idx = 0
        for k, p in enumerate(poses):
            if p.t <= t:
                idx = k
        p = poses[idx]
        return BodyPose(
            t=t,
            posture=p.posture,
            shoulder_xy_cm=p.shoulder_xy_cm,
            head_xy_cm=p.head_xy_cm,
            hip_xy_cm=p.hip_xy_cm,
            label=p.label,
        )


# ---------------------------------------------------------------------------
# sleeper synthesis
# ---------------------------------------------------------------------------

class SimulatedSleeper:
    """Synthesizes sensor frames for a :class:`SleepScenario`.

    Each frame is floor noise everywhere, plus Gaussian body bumps sampled
    at the sensor centres, plus (mid-move) turbulence, plus per-sensor
    noise and dropouts — then clipped at 0 so every map is finite and
    non-negative, the invariants downstream code relies on.

    ``seed`` makes whole runs reproducible: two sleepers built with the
    same seed and called with the same times produce identical frames.
    """

    def __init__(self,
                 scenario: SleepScenario,
                 geometry: MattressGeometry | None = None,
                 noise_mmhg: float = 1.5,
                 dropout_prob: float = 0.0,
                 seed: int = 7) -> None:
        if noise_mmhg < 0.0:
            raise ValueError("noise_mmhg must be >= 0")
        if not 0.0 <= dropout_prob <= 1.0:
            raise ValueError("dropout_prob must be in [0, 1]")
        self.scenario = scenario
        self.geometry = geometry if geometry is not None else MattressGeometry()
        self.noise_mmhg = float(noise_mmhg)
        self.dropout_prob = float(dropout_prob)
        self._rng = np.random.default_rng(seed)
        # Sensor-centre coordinates (cm), identical to
        # geometry.sensor_center_xy_cm(i, j) for every (i, j).
        xs = (np.arange(self.geometry.sensor_rows) + 0.5) \
            * self.geometry.sensor_row_pitch_cm
        ys = (np.arange(self.geometry.sensor_cols) + 0.5) \
            * self.geometry.sensor_col_pitch_cm
        self._X, self._Y = np.meshgrid(xs, ys, indexing="ij")

    def pressure_map(self, t: float) -> PressureMap:
        """Synthesize one sensor frame at time ``t`` (seconds)."""
        geo = self.geometry
        pose = self.scenario.pose_at(t)
        shape = (geo.sensor_rows, geo.sensor_cols)

        # 1. floor noise everywhere (empty-bed baseline is never exactly 0)
        grid = self._rng.uniform(0.0, 0.8, size=shape)

        # 2. body bumps for the active posture.  Tracked parts (head /
        #    shoulder / pelvis) render at the pose's keypoint positions —
        #    lerped mid-move — with the table's peak/sigma; all other
        #    parts render at the posture's table positions.
        for bump in _BUMP_TABLES.get(pose.posture, ()):
            cx, cy = bump.x_cm, bump.y_cm
            field = _TRACKED_PART_FIELDS.get(bump.part)
            if field is not None:
                cx, cy = getattr(pose, field)
            d2 = (self._X - cx) ** 2 + (self._Y - cy) ** 2
            grid += bump.peak_mmhg * np.exp(-d2 / (2.0 * bump.sigma_cm ** 2))

        # 3. movement turbulence while inside a transition window
        if pose.label == "moving":
            grid += self._rng.uniform(-3.0, 3.0, size=shape)

        # 4. per-sensor additive noise, then clip at 0
        if self.noise_mmhg > 0.0:
            grid += self._rng.normal(0.0, self.noise_mmhg, size=shape)
        np.clip(grid, 0.0, None, out=grid)

        # 5. independent stuck-at-zero dropouts (dead/faulty sensor lines)
        if self.dropout_prob > 0.0:
            grid[self._rng.random(size=shape) < self.dropout_prob] = 0.0

        return PressureMap(grid=grid, t=float(t), geometry=geo)


class SimulatedSensorReader:
    """Reader front-end: the drop-in point for real hardware.

    The rest of the program only ever calls :meth:`read`; a hardware
    driver with the same signature replaces this class unchanged.
    """

    def __init__(self, sleeper: SimulatedSleeper) -> None:
        self.sleeper = sleeper

    def read(self, t: float) -> PressureMap:
        """One frame from the (simulated) sensor grid at time ``t``."""
        return self.sleeper.pressure_map(t)


# ---------------------------------------------------------------------------
# the scripted demo night
# ---------------------------------------------------------------------------

def default_demo_scenario() -> SleepScenario:
    """The scripted night: settle left -> flip right -> supine -> back left.

    Keypoints match the LEFT/RIGHT/SUPINE bump tables, so settled frames
    render exactly the canonical posture signatures.
    """
    poses = [
        BodyPose(t=0.0, posture=Posture.LEFT_SIDE,
                 shoulder_xy_cm=(28.0, 32.0), head_xy_cm=(15.0, 30.0),
                 hip_xy_cm=(95.0, 34.0), label="settle_left"),
        BodyPose(t=35.0, posture=Posture.RIGHT_SIDE,
                 shoulder_xy_cm=(28.0, 108.0), head_xy_cm=(15.0, 110.0),
                 hip_xy_cm=(95.0, 106.0), label="flip_right"),
        BodyPose(t=130.0, posture=Posture.SUPINE,
                 shoulder_xy_cm=(30.0, 70.0), head_xy_cm=(15.0, 70.0),
                 hip_xy_cm=(95.0, 70.0), label="roll_supine"),
        BodyPose(t=190.0, posture=Posture.LEFT_SIDE,
                 shoulder_xy_cm=(28.0, 32.0), head_xy_cm=(15.0, 30.0),
                 hip_xy_cm=(95.0, 34.0), label="back_left"),
        BodyPose(t=260.0, posture=Posture.LEFT_SIDE,
                 shoulder_xy_cm=(28.0, 32.0), head_xy_cm=(15.0, 30.0),
                 hip_xy_cm=(95.0, 34.0), label="night_end"),
    ]
    return SleepScenario(poses, move_duration_s=6.0)