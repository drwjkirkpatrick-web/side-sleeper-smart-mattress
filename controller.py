"""controller.py — the slow actuation controller (P6).

This module is the ONLY place applied cell pressures change, and it changes
them glacially on purpose.  Clinical rationale:

* Slew limit 0.45 mmHg/s: the full 45 -> 26 mmHg shoulder unload (19 mmHg)
  takes >= 40 s.  Pressure drift that slow stays below an adult's arousal
  threshold, so the mattress can re-shape itself around a side sleeper
  without ever waking them.
* Hard per-tick cap (3 mmHg): belt-and-suspenders against a runaway dt, so
  not even a bug can slam a cell under the body.
* Effective-target EMA (alpha 0.35): when the planner re-plans (shoulder
  estimate drifts, the sleeper re-settles), commanded targets can step; the
  EMA turns those steps into smooth exponentials so the applied ramp never
  jerks.
* Deadband (2 mmHg): once a cell has settled, sensor-noise-sized target
  wiggles cause zero pump churn.  It gates only NEW adjustments — a ramp
  already in flight always completes, so a started transition never stalls
  half-done under the shoulder.
* Movement freeze: while the tracker reports the sleeper moving, NOTHING
  changes — applied pressures hold and even the internal effective target
  freezes mid-flight.  This prevents the "the bed shifted under me"
  wake-up: support only ever moves under a still body.
* Range clamp [10, 70] mmHg: applied pressures can never leave the
  hardware-safe band, whatever the planner asks for.

Semantics are pinned by PROMPTS.md (P6); every tunable comes from
core.MattressConfig.  Stdlib + core only.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

from core import MattressConfig, MoveState

#: A cell is (r, c): air-cell row (head -> feet), column (left -> right).
Cell = tuple[int, int]

#: A ramp counts as "in flight" until the applied pressure is within this
#: distance (mmHg) of the effective target.  Pinned by P6.
RAMP_DONE_MMHG = 0.25


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp into the inclusive band [lo, hi].  NaN must be filtered first
    (every comparison against NaN is False, so NaN would survive)."""
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _finite(raw: Any, fallback: float) -> float:
    """Coerce a raw command value to a finite float, else `fallback`.

    NaN is the one value a min/max clamp cannot catch and it would poison
    the effective-target EMA forever, so non-finite or nonsensical commands
    degrade to the safe fallback instead of propagating.
    """
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float(fallback)
    return value if math.isfinite(value) else float(fallback)


class SlowController:
    """Drives every air cell toward planner targets, slowly enough to sleep.

    Owns the applied pressure of each cell in ``cfg.geometry``.  ``tick``
    advances the whole grid one control step under the five protections
    listed in the module docstring (clip, EMA, movement freeze, deadband,
    slew limit).  It is synchronous and hardware-free: the engine applies
    the returned grid to the pumps.
    """

    def __init__(self, cfg: MattressConfig,
                 initial: Mapping[tuple[int, int], float] | None = None) -> None:
        """Start in equilibrium: every cell at ``cfg.base_mmhg``.

        ``initial`` restores a known state (e.g. a controller rebuilt after
        fail-safe): partial mappings are fine, missing cells start at base,
        and values are clamped into [floor, ceiling] so the "applied
        pressures never leave the safe band" invariant holds from birth.
        """
        self._cfg = cfg
        self._cells: list[Cell] = cfg.geometry.all_cells()
        current: dict[Cell, float] = {}
        for cell in self._cells:
            value = float(cfg.base_mmhg)
            if initial is not None and cell in initial:
                value = _clamp(_finite(initial[cell], cfg.base_mmhg),
                               cfg.floor_mmhg, cfg.ceiling_mmhg)
            current[cell] = value
        # Effective targets start ON the applied pressures: a fresh
        # controller is in equilibrium and must not twitch on tick #1.
        self._current: dict[Cell, float] = current
        self._eff: dict[Cell, float] = dict(current)
        self._ramping: set[Cell] = set()

    # ------------------------------------------------------------------ API

    def tick(self,
             targets: Mapping[tuple[int, int], float],
             move_state: MoveState,
             dt: float) -> dict[tuple[int, int], float]:
        """Advance every cell one control step; return the FULL applied grid.

        Per cell (P6 semantics, in order):

        1. ``target = clip(targets.get(cell, base), floor, ceiling)`` —
           absent cells target base support, insane targets clamp.
        2. Effective-target EMA: ``eff += alpha * (target - eff)`` —
           anti-jerk smoothing so re-plans glide instead of stepping.
        3. While the sleeper moves: HOLD everything.  Applied pressures do
           not change and the EMA does not advance, so a ramp freezes
           mid-flight and resumes later.  This is the "the bed shifted
           under me" wake-up guard: support only moves under a still body.
        4. Deadband: a cell that is not mid-ramp ignores new targets within
           ``deadband_mmhg`` of its current pressure.  Only NEW adjustments
           are gated — an in-flight ramp always completes.
        5. Else slew toward ``eff``:
           ``step = sign(eff - cur) * min(rate*dt, hard_step, |eff - cur|)``.
           The cell stays "mid-ramp" until it is within 0.25 mmHg of eff.
        6. Applied pressures always stay inside [floor, ceiling].
        """
        # 3. Movement freeze — checked FIRST: nothing at all may change
        #    under a moving sleeper (this also freezes step 2's EMA).
        if move_state.moving:
            return dict(self._current)

        if targets is None:
            # Defensive: a missing plan degrades to all-base targets, the
            # safe (full support) direction — mirrors the fail-safe state.
            targets = {}

        cfg = self._cfg
        # Insane dt (NaN / non-numeric) degrades to a zero-length step so the
        # slew limiter can never run backwards; negative dt is clamped too.
        step_dt = _finite(dt, 0.0)
        if step_dt < 0.0:
            step_dt = 0.0
        rate_step = cfg.max_rate_mmhg_s * step_dt

        ramping = self._ramping
        for cell in self._cells:
            cur = self._current[cell]

            # 1. Commanded target, clipped into the safe band.
            target = _clamp(_finite(targets.get(cell, cfg.base_mmhg),
                                    cfg.base_mmhg),
                            cfg.floor_mmhg, cfg.ceiling_mmhg)

            # 2. Effective-target EMA (alpha 0.35): re-plans glide.
            eff_prev = self._eff[cell]
            eff = eff_prev + cfg.ema_alpha * (target - eff_prev)
            self._eff[cell] = eff

            # 4. Deadband gates only NEW adjustments (inclusive at the band
            #    edge).  A cell in `ramping` skips this gate entirely.
            if cell not in ramping and abs(target - cur) <= cfg.deadband_mmhg:
                continue  # hold this cell exactly where it is

            # 5. Slew toward the effective target, capped three ways:
            #    rate*dt, the hard per-tick ceiling, and |eff - cur| so the
            #    step can never overshoot the (already smoothed) target.
            delta = eff - cur
            if delta == 0.0:
                ramping.discard(cell)
                continue
            step = math.copysign(min(rate_step, cfg.hard_step_mmhg,
                                     abs(delta)), delta)
            new = _clamp(cur + step, cfg.floor_mmhg, cfg.ceiling_mmhg)
            self._current[cell] = new
            if abs(eff - new) <= RAMP_DONE_MMHG:
                ramping.discard(cell)   # ramp complete: deadband re-arms
            else:
                ramping.add(cell)       # mid-flight: always finishes

        # 6. Guaranteed by construction: targets and eff are clamped, so the
        #    applied grid never leaves [floor, ceiling].
        return dict(self._current)

    @property
    def current(self) -> dict[tuple[int, int], float]:
        """A copy of the last applied pressures (the pre-tick state before
        the first tick)."""
        return dict(self._current)

    def fail_safe_pressures(self) -> dict[tuple[int, int], float]:
        """Uniform base-support grid for the engine's fail-safe path.

        Every cell at ``cfg.base_mmhg``.  Pinned as a pure accessor: it does
        NOT mutate controller state.  The engine applies this grid outright,
        deliberately bypassing the slow ramp, because safety beats sleep
        preservation (that bypass is P7's call, made at the engine level).
        If the engine does push this grid to hardware it must re-sync the
        controller afterwards — e.g. rebuild ``SlowController(cfg,
        initial=fail_safe_pressures())`` — or ``current`` will be stale.
        """
        base = float(self._cfg.base_mmhg)
        return {cell: base for cell in self._cells}