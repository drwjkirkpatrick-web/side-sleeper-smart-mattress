"""engine.py — the control loop (P8).

One tick wires the whole pipeline together:

    sensor read -> landmark detection -> movement tracking ->
    crater planning (only when settled on a side) -> safety review ->
    slew-limited ramp (or fail-safe) -> EngineFrame

The engine is deliberately boring: every interesting decision lives in a
sibling module with its own tests.  The engine owns ordering, timing, the
fail-safe override, and one immutable EngineFrame per tick so the CLI can
render a night and the tests can audit it.

Clinical intent (why this loop looks the way it does):
  * support only moves under a STILL body that has been on its side for
    >= the stillness gate — the bed must never be the thing that wakes
    the sleeper;
  * the slow ramp is bypassed ONLY on the fail-safe path — safety beats
    sleep preservation.
"""
from __future__ import annotations

from typing import Callable, Optional

from controller import SlowController
from core import (EngineFrame, Landmarks, MattressConfig, MoveState,
                  Posture, PressureMap, base_targets, pressure_to_height_cm,
                  uniform_pressures)
from detection import detect_landmarks
from safety import SafetySupervisor
from sensors import (SimulatedSensorReader, SimulatedSleeper,
                     default_demo_scenario)
from tracker import SleepTracker
from zones import plan_shoulder_crater, plan_targets


class MattressEngine:
    """Orchestrates the smart mattress across the night.

    Parameters are injectable for tests and for swapping in real hardware:
    a reader that yields ``PressureMap`` frames and a detector callable
    ``detect(pmap, cfg) -> Landmarks`` are the only seams.
    """

    def __init__(self,
                 cfg: Optional[MattressConfig] = None,
                 reader: Optional[object] = None,
                 detector: Optional[Callable[[PressureMap, MattressConfig],
                                             Landmarks]] = None,
                 tracker: Optional[SleepTracker] = None,
                 supervisor: Optional[SafetySupervisor] = None,
                 controller: Optional[SlowController] = None) -> None:
        self.cfg = cfg if cfg is not None else MattressConfig()
        self.reader = (reader if reader is not None
                       else SimulatedSensorReader(
                           SimulatedSleeper(default_demo_scenario())))
        self.detector = detector if detector is not None else detect_landmarks
        self.tracker = tracker if tracker is not None else SleepTracker(self.cfg)
        self.supervisor = (supervisor if supervisor is not None
                           else SafetySupervisor(self.cfg))
        self.controller = (controller if controller is not None
                           else SlowController(self.cfg))

        self._t: float = 0.0
        self._last_map_t: float = 0.0     # updated on ANY returned frame
        self._unknown_since: Optional[float] = None
        self.last_map: Optional[PressureMap] = None  # for the CLI heatmap
        self._frames: list[EngineFrame] = []

    # ------------------------------------------------------------------ #
    @property
    def frames(self) -> list[EngineFrame]:
        """Every frame produced so far, in tick order."""
        return list(self._frames)

    def step(self, t: float, dt: Optional[float] = None) -> EngineFrame:
        """Advance the pipeline one tick at wall-clock time ``t``."""
        dt = self.cfg.engine_dt_s if dt is None else dt

        # 1) sensors ---------------------------------------------------- #
        try:
            pmap = self.reader.read(t)  # type: ignore[attr-defined]
        except Exception:
            pmap = None
        if pmap is not None:
            self.last_map = pmap
            self._last_map_t = pmap.t
        map_valid = pmap is not None and pmap.is_valid()

        # 2) detection + tracking ---------------------------------------- #
        landmarks: Optional[Landmarks] = None
        if map_valid and pmap is not None:
            landmarks = self.detector(pmap, self.cfg)
        if landmarks is not None:
            posture = landmarks.posture
            move_state = self.tracker.update(landmarks)
        else:
            posture = Posture.UNKNOWN
            # blind tick: conservative — treat the sleeper as moving
            move_state = MoveState(t=t, moving=True, still_for_s=0.0,
                                   posture_stable=False, settled=False,
                                   shoulder_xy_cm=None)

        # how long the posture has been continuously UNKNOWN (0 otherwise)
        if posture == Posture.UNKNOWN:
            if self._unknown_since is None:
                self._unknown_since = t
            unknown_for_s = t - self._unknown_since
        else:
            self._unknown_since = None
            unknown_for_s = 0.0

        # 3) planning ---------------------------------------------------- #
        plan = None
        if move_state.settled and move_state.shoulder_xy_cm is not None:
            head_xy = landmarks.head_xy_cm if landmarks is not None else None
            plan = plan_shoulder_crater(move_state.shoulder_xy_cm,
                                        head_xy, self.cfg)
            targets = {cell: ct.target_mmhg
                       for cell, ct in
                       plan_targets(plan, self.cfg.geometry).items()}
        else:
            targets = {cell: ct.target_mmhg
                       for cell, ct in base_targets(self.cfg).items()}

        # 4) safety review (sees the RAW targets + last applied pressures) - #
        verdict = self.supervisor.review(
            t=t,
            last_map_t=self._last_map_t,
            map_valid=map_valid,
            posture=posture,
            unknown_for_s=unknown_for_s,
            targets=targets,
            pressures=self.controller.current,
        )

        # 5) actuation ---------------------------------------------------- #
        if verdict.fail_safe:
            # fail-safe bypasses the slow ramp: uniform base NOW
            applied = uniform_pressures(self.cfg, self.cfg.base_mmhg)
            # re-sync the controller so later ramps start from reality
            # (fail_safe_pressures() is a pure accessor per P6)
            self.controller = SlowController(self.cfg, initial=applied)
        else:
            effective = dict(targets)
            for cell in verdict.clamped:
                bound = (self.cfg.floor_mmhg if targets[cell] < self.cfg.floor_mmhg
                         else self.cfg.ceiling_mmhg)
                effective[cell] = bound
            applied = self.controller.tick(effective, move_state, dt)

        # 6) metrics ------------------------------------------------------ #
        inner_cells = sorted(plan.inner) if plan is not None else []
        if inner_cells:
            support_inner = sum(applied[c] for c in inner_cells) / len(inner_cells)
        else:
            support_inner = self.cfg.base_mmhg
        crater_delta = self.cfg.base_mmhg - support_inner
        relief_cm = (pressure_to_height_cm(self.cfg.base_mmhg, self.cfg)
                     - pressure_to_height_cm(support_inner, self.cfg))

        shoulder_peak = 0.0
        if (map_valid and pmap is not None and landmarks is not None
                and landmarks.shoulder_xy_cm is not None):
            shoulder_peak = self._peak_near(pmap, landmarks.shoulder_xy_cm)

        frame = EngineFrame(
            t=t, dt=dt,
            posture=posture,
            moving=move_state.moving,
            settled=move_state.settled,
            fail_safe=verdict.fail_safe,
            safety_ok=verdict.ok,
            safety_reasons=verdict.reasons,
            shoulder_xy_cm=move_state.shoulder_xy_cm,
            shoulder_peak_mmhg=shoulder_peak,
            support_inner_mmhg=support_inner,
            crater_delta_mmhg=crater_delta,
            shoulder_relief_cm=relief_cm,
            targets=dict(targets),
            pressures=dict(applied),
        )
        self._frames.append(frame)
        return frame

    def run(self,
            duration_s: float,
            dt: Optional[float] = None,
            on_frame: Optional[Callable[[EngineFrame], None]] = None,
            ) -> list[EngineFrame]:
        """Tick for ``duration_s`` from the engine's internal clock."""
        dt = self.cfg.engine_dt_s if dt is None else dt
        steps = max(1, int(round(duration_s / dt)))
        out: list[EngineFrame] = []
        for _ in range(steps):
            self._t += dt
            frame = self.step(self._t, dt)
            out.append(frame)
            if on_frame is not None:
                on_frame(frame)
        return out

    # ------------------------------------------------------------------ #
    def _peak_near(self, pmap: PressureMap,
                   xy: tuple[float, float]) -> float:
        """Peak interface pressure within the inner radius of a point."""
        g = pmap.geometry
        radius = self.cfg.inner_radius_cm
        peak = 0.0
        for i in range(g.sensor_rows):
            for j in range(g.sensor_cols):
                if g.dist_cm(g.sensor_center_xy_cm(i, j), xy) <= radius:
                    v = float(pmap.grid[i, j])
                    if v > peak:
                        peak = v
        return peak


if __name__ == "__main__":  # pragma: no cover — smoke entry
    eng = MattressEngine()
    frames = eng.run(60.0, on_frame=lambda f: None)
    f = frames[-1]
    print(f"t={f.t:.1f}s posture={f.posture.value} settled={f.settled} "
          f"inner={f.support_inner_mmhg:.1f} mmHg relief={f.shoulder_relief_cm:.2f} cm")