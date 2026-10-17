"""tracker.py — P4: movement & stillness tracking for the side-sleeper mattress.

The tracker folds the detector's per-frame :class:`~core.Landmarks` into one
verdict per tick: is the sleeper still enough that the bed may safely reshape
itself under them?

Clinical rationale
------------------
Every pressure change under a sleeper is a potential micro-arousal, so the
mattress only starts lowering the shoulder cells after the sleeper has been
still for the full stillness gate (default 6 s) AND has held one posture for
>= 4 s, and it freezes the moment movement is detected.  Movement is judged
across a short sliding window (default 3 s), not frame-to-frame, so slow
postural adjustments — rolling over, shrugging, sliding down the bed — are
caught even when each single-frame delta looks negligible; actuating under a
moving sleeper would both wake them and chase a shoulder that is no longer
there.

MOVING this tick if ANY of:
  * posture now differs from the posture at the window's oldest entry
    (a roll, or the detector flipping its read);
  * the shoulder centroid displaced more than ``moving_xy_threshold_cm``
    between the window's oldest entry and now (slow drifts add up across
    the window);
  * detection confidence dropped more than ``CONFIDENCE_DROP`` below the
    window's maximum confidence — the detector lost the shoulder, so the
    tracker must not trust a stale position.
"""
from __future__ import annotations

import math
from collections import deque

from core import (
    SIDE_POSTURES,
    Landmarks,
    MattressConfig,
    MoveState,
    Posture,
)

#: How far shoulder-detection confidence may fall below the window's maximum
#: before the tick counts as MOVING.  Pinned by the P4 contract as a literal
#: (there is no MattressConfig field for it).
CONFIDENCE_DROP: float = 0.4

#: One history entry: (t, posture, shoulder_xy_cm, confidence).
_Entry = tuple[float, Posture, tuple[float, float] | None, float]


class SleepTracker:
    """Sliding-window movement detector + stillness accumulator (P4).

    Feed :meth:`update` one :class:`Landmarks` per control tick (any rate;
    timings are in seconds, not ticks) and read the returned
    :class:`MoveState`.  ``settled`` is the single bit the rest of the
    pipeline waits on before planning the shoulder crater.
    """

    def __init__(self, cfg: MattressConfig) -> None:
        self.cfg = cfg
        #: Time-ordered window of (t, posture, shoulder_xy, confidence).
        self._history: deque[_Entry] = deque()
        self._last_posture: Posture = Posture.UNKNOWN
        self._last_posture_change_t: float | None = None
        self._last_moving_t: float | None = None
        self._ema_xy: tuple[float, float] | None = None
        # Conservative pre-first-update state: nothing moving, nothing
        # settled, no position known — the bed must not actuate on it.
        self._last_move_state: MoveState = MoveState(
            t=0.0, moving=False, still_for_s=0.0,
            posture_stable=False, settled=False, shoulder_xy_cm=None)

    # ------------------------------------------------------------------ API

    def update(self, lm: Landmarks) -> MoveState:
        """Fold one detector frame into the tracker and return the verdict."""
        now = lm.t

        # -- posture-change bookkeeping ------------------------------------
        # A new down-side shoulder is a different joint: reset the smoothed
        # position whenever the posture changes, and re-anchor the
        # posture-stability clock.
        posture_changed = lm.posture is not self._last_posture
        if posture_changed:
            self._ema_xy = None
        if posture_changed or self._last_posture_change_t is None:
            # First observation also anchors the clock: "unchanged posture"
            # can only be measured from when we started watching.
            self._last_posture_change_t = now
        self._last_posture = lm.posture

        # -- sliding window -------------------------------------------------
        # Append first, then prune, so the window spans [now-window, now]
        # and its oldest entry is the movement reference for this tick.
        self._history.append(
            (now, lm.posture, lm.shoulder_xy_cm, lm.shoulder_confidence))
        horizon = now - self.cfg.moving_window_s
        while self._history and self._history[0][0] < horizon:
            self._history.popleft()

        _t0, oldest_posture, oldest_xy, _c0 = self._history[0]

        # -- movement criteria (ANY one fires) ------------------------------
        moving = oldest_posture is not lm.posture

        if (not moving and oldest_xy is not None
                and lm.shoulder_xy_cm is not None):
            # Displacement across the window.  Undefined (a None endpoint)
            # cannot exceed the threshold; the posture/confidence criteria
            # still apply and carry the burden in that case.
            disp = math.hypot(lm.shoulder_xy_cm[0] - oldest_xy[0],
                              lm.shoulder_xy_cm[1] - oldest_xy[1])
            if disp > self.cfg.moving_xy_threshold_cm:
                moving = True

        if not moving:
            window_max_conf = max(e[3] for e in self._history)
            if window_max_conf - lm.shoulder_confidence > CONFIDENCE_DROP:
                moving = True

        # -- stillness accumulation ------------------------------------------
        # While moving, still-time is zero by definition.  If no movement has
        # ever been observed, anchor "movement ended" at the first tick: we
        # have no evidence the sleeper moved before we started watching, and
        # settled must stay unreachable until a full gate has been observed.
        if moving:
            self._last_moving_t = now
            still_for_s = 0.0
        else:
            if self._last_moving_t is None:
                self._last_moving_t = now
            still_for_s = max(0.0, now - self._last_moving_t)

        posture_stable = (
            (now - self._last_posture_change_t) >= self.cfg.stable_posture_s)

        # -- smoothed stable shoulder -----------------------------------------
        # EMA over raw positions, only while on a side AND not moving:
        # frame-to-frame centroid noise would otherwise jitter the crater
        # target, and samples taken during movement describe where the
        # shoulder was passing through, not where it will rest.
        if (lm.posture in SIDE_POSTURES and not moving
                and lm.shoulder_xy_cm is not None):
            self._ema_xy = self._ema_step(self._ema_xy, lm.shoulder_xy_cm)

        # -- the verdict ------------------------------------------------------
        # NEVER settled for supine/prone/empty/unknown: the crater only makes
        # sense under a down-side shoulder, and acting without one risks
        # deflating cells under the head or an empty bed.
        settled = (lm.posture in SIDE_POSTURES
                   and not moving
                   and still_for_s >= self.cfg.stillness_gate_s
                   and lm.shoulder_xy_cm is not None)

        self._last_move_state = MoveState(
            t=now,
            moving=moving,
            still_for_s=still_for_s,
            posture_stable=posture_stable,
            settled=settled,
            shoulder_xy_cm=self._ema_xy,
        )
        return self._last_move_state

    @property
    def last_move_state(self) -> MoveState:
        """Verdict returned by the most recent :meth:`update`.

        Before the first update this is a conservative default (nothing
        moving, nothing settled, no position) so consumers can never read
        their way into actuating.
        """
        return self._last_move_state

    @property
    def stable_shoulder_xy_cm(self) -> tuple[float, float] | None:
        """EMA-smoothed down-side shoulder position (cm).

        ``None`` until the first stable side-posture reading (side posture,
        not moving, shoulder present); reset to ``None`` on every posture
        change.
        """
        return self._ema_xy

    @property
    def last_posture(self) -> Posture:
        """Posture from the most recent frame (``UNKNOWN`` before the first)."""
        return self._last_posture

    # --------------------------------------------------------------- internal

    def _ema_step(self, ema: tuple[float, float] | None,
                  xy: tuple[float, float]) -> tuple[float, float]:
        """One exponential-smoothing step; the first sample seeds the value."""
        x, y = float(xy[0]), float(xy[1])
        if ema is None:
            return (x, y)
        a = self.cfg.shoulder_ema_alpha
        return (ema[0] + a * (x - ema[0]),
                ema[1] + a * (y - ema[1]))