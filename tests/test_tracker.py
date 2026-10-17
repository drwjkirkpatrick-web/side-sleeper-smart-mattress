"""Tests for tracker.py (P4) — movement & stillness tracking.

Landmarks streams are built DIRECTLY from core (no sibling modules), so these
tests pin the tracker contract independently of the detector or simulator.

Timing conventions: 10 Hz streams (t = i/10), boundary assertions only at
exactly-representable instants (0.1-step doubles like 6.0, 20.0, 23.0) so
float rounding can never flip a boundary case.
"""
from __future__ import annotations

import math

import pytest

from core import Landmarks, MattressConfig, MoveState, Posture
import tracker

CFG = MattressConfig()


def side_lm(t: float,
            posture: Posture = Posture.LEFT_SIDE,
            xy: tuple[float, float] | None = (28.0, 32.0),
            conf: float = 0.9) -> Landmarks:
    """A LEFT-side frame with the down-side shoulder at a fixed spot."""
    return Landmarks(t=t, posture=posture, shoulder_xy_cm=xy,
                     shoulder_confidence=conf)


# --------------------------------------------------------------------- defaults

def test_defaults_before_first_update():
    """Before any frame the tracker reports nothing usable (no actuation)."""
    tr = tracker.SleepTracker(CFG)
    assert tr.stable_shoulder_xy_cm is None
    assert tr.last_posture is Posture.UNKNOWN
    ms = tr.last_move_state
    assert isinstance(ms, MoveState)
    assert not ms.moving and not ms.settled and not ms.posture_stable
    assert ms.shoulder_xy_cm is None


def test_last_move_state_mirrors_latest_update():
    tr = tracker.SleepTracker(CFG)
    ms1 = tr.update(side_lm(0.0))
    assert tr.last_move_state == ms1
    ms2 = tr.update(side_lm(0.1))
    assert tr.last_move_state == ms2 and ms2 != ms1
    assert tr.last_posture is Posture.LEFT_SIDE


# ------------------------------------------------------------ settle on a side

def test_stable_left_side_settles_at_six_seconds():
    """Fixed LEFT_SIDE shoulder at 10 Hz: not settled before the 6 s gate,
    settled from t = 6.0 onward, never flagged moving."""
    tr = tracker.SleepTracker(CFG)
    first_settled = None
    for i in range(101):                      # t = 0.0 .. 10.0
        t = i / 10
        ms = tr.update(side_lm(t))
        assert not ms.moving
        assert ms.still_for_s == pytest.approx(t)   # still since t = 0
        if t < 6.0:
            assert not ms.settled
        elif first_settled is None:
            first_settled = t
            assert ms.settled
        else:
            assert ms.settled                  # stays settled while still
    assert first_settled == pytest.approx(6.0)
    assert tr.last_move_state.settled


def test_flip_to_right_side_moving_then_resettles():
    """LEFT stream settles; flipping to RIGHT_SIDE at t = 20 flags moving on
    that tick (and for as long as the window still holds LEFT entries),
    then settles again ~6 s after the window has turned over."""
    tr = tracker.SleepTracker(CFG)
    first_settled_after_flip = None
    for i in range(321):                      # t = 0.0 .. 32.0
        t = i / 10
        if t < 20.0:
            ms = tr.update(side_lm(t, Posture.LEFT_SIDE, (28.0, 32.0)))
        else:
            ms = tr.update(side_lm(t, Posture.RIGHT_SIDE, (28.0, 108.0)))
        if t == 20.0:                          # the flip tick
            assert ms.moving is True
            assert ms.settled is False
            assert ms.still_for_s == 0.0
            assert tr.stable_shoulder_xy_cm is None   # EMA reset on flip
        elif t in (21.0, 22.0):
            assert ms.moving is True            # window still holds LEFT
            assert ms.settled is False
        elif t == 23.0:
            assert ms.moving is False           # window fully turned over
        if t == 26.0:
            assert ms.settled is False          # only ~3 s still so far
        if t > 20.0 and ms.settled and first_settled_after_flip is None:
            first_settled_after_flip = t
    assert first_settled_after_flip is not None
    assert 28.0 <= first_settled_after_flip <= 30.0
    stable = tr.stable_shoulder_xy_cm           # re-settled on the NEW shoulder
    assert stable is not None
    ex, ey = stable
    assert math.hypot(ex - 28.0, ey - 108.0) < 2.0
    assert tr.last_posture is Posture.RIGHT_SIDE


def test_jitter_below_threshold_never_moves():
    """±1 cm centroid jitter (max ~2.8 cm across the window) never flags
    moving and must not block settling — sensor noise can't freeze the bed."""
    tr = tracker.SleepTracker(CFG)
    for i in range(61):                        # t = 0.0 .. 6.0
        t = i / 10
        xy = (28.0 + (1.0 if i % 2 else -1.0),
              32.0 + (1.0 if i % 2 else -1.0))
        ms = tr.update(side_lm(t, Posture.LEFT_SIDE, xy))
        assert not ms.moving
        if t < 6.0:
            assert not ms.settled
    assert tr.last_move_state.settled


def test_fast_drift_is_moving_and_never_settles():
    """A ~3 cm/s shoulder drift is ~9 cm across the 3 s window: moving."""
    tr = tracker.SleepTracker(CFG)
    saw_moving = False
    for i in range(51):                        # t = 0.0 .. 5.0
        t = i / 10
        ms = tr.update(side_lm(t, Posture.LEFT_SIDE, (28.0, 32.0 + 3.0 * t)))
        assert not ms.settled                   # constantly re-detected
        saw_moving = saw_moving or ms.moving
        if t == 3.0:
            assert ms.moving is True            # 9 cm > 4 cm threshold
    assert saw_moving


# --------------------------------------------------- never settle off a side

@pytest.mark.parametrize("posture",
                         [Posture.SUPINE, Posture.EMPTY,
                          Posture.UNKNOWN, Posture.PRONE])
def test_non_side_postures_never_settle(posture):
    """Steady non-side stream: posture may become stable, never settled."""
    tr = tracker.SleepTracker(CFG)
    ms: MoveState | None = None
    for i in range(81):                        # 8 s
        t = i / 10
        ms = tr.update(Landmarks(t=t, posture=posture,
                                 shoulder_xy_cm=None,
                                 shoulder_confidence=0.8))
        assert not ms.settled
        assert not ms.moving
    assert ms is not None
    assert ms.posture_stable                    # 8 s of one posture >= 4 s
    assert tr.last_posture is posture
    assert tr.stable_shoulder_xy_cm is None


def test_empty_stream_zero_confidence_no_crash():
    """EMPTY frames with Landmarks defaults (no shoulder, conf = 0.0):
    never settled, never moving, no crash."""
    tr = tracker.SleepTracker(CFG)
    for i in range(61):
        ms = tr.update(Landmarks(t=i / 10, posture=Posture.EMPTY))
        assert not ms.settled
        assert not ms.moving
    assert tr.last_posture is Posture.EMPTY


def test_settled_requires_shoulder_position():
    """Side posture, still, posture stable — but the detector never produced
    a shoulder: still not settled (no target to unload under)."""
    tr = tracker.SleepTracker(CFG)
    ms: MoveState | None = None
    for i in range(81):                        # 8 s
        t = i / 10
        ms = tr.update(Landmarks(t=t, posture=Posture.LEFT_SIDE,
                                 shoulder_xy_cm=None,
                                 shoulder_confidence=0.9))
        assert not ms.settled
    assert ms is not None
    assert ms.posture_stable
    assert ms.still_for_s >= CFG.stillness_gate_s           # all but shoulder


# ------------------------------------------------------- movement edge cases

def test_confidence_collapse_is_moving():
    """Confidence 0.9 -> 0.1 at a FIXED position: the detector lost the
    shoulder; that counts as movement (never actuate on a lost target)."""
    tr = tracker.SleepTracker(CFG)
    for i in range(40):                        # t = 0.0 .. 3.9
        t = i / 10
        conf = 0.9 if t < 2.0 else 0.1
        ms = tr.update(side_lm(t, Posture.LEFT_SIDE, (28.0, 32.0), conf))
        if t == 2.0:
            assert ms.moving is True
            assert ms.still_for_s == 0.0
            assert ms.settled is False
        if t == 2.5:                           # 0.9 still inside the window
            assert ms.moving is True
        if t < 2.0:
            assert not ms.moving


# ------------------------------------------------------------ shoulder EMA

def test_stable_shoulder_ema_none_then_converges():
    """EMA is None until a stable side reading exists, then converges on the
    true fixed point (within 2 cm after 5 stable updates)."""
    # None before any side-posture update.
    tr = tracker.SleepTracker(CFG)
    tr.update(Landmarks(t=0.0, posture=Posture.SUPINE, shoulder_confidence=0.9))
    tr.update(Landmarks(t=0.1, posture=Posture.SUPINE, shoulder_confidence=0.9))
    assert tr.stable_shoulder_xy_cm is None

    # Convergence: seed ~2.8 cm off the true point, then feed the true point.
    tr2 = tracker.SleepTracker(CFG)
    tr2.update(side_lm(0.0, Posture.LEFT_SIDE, (30.0, 34.0)))
    assert tr2.stable_shoulder_xy_cm == (30.0, 34.0)   # seeds at first sample
    for k in range(1, 6):
        ms = tr2.update(side_lm(0.1 * k, Posture.LEFT_SIDE, (28.0, 32.0)))
        ex, ey = tr2.stable_shoulder_xy_cm
        assert math.hypot(ex - 28.0, ey - 32.0) < 2.0
        assert ms.shoulder_xy_cm == (ex, ey)    # MoveState carries the EMA


def test_ema_resets_on_posture_change():
    tr = tracker.SleepTracker(CFG)
    for i in range(70):                        # 7 s on the left -> settled
        tr.update(side_lm(i / 10))
    assert tr.stable_shoulder_xy_cm is not None
    ms = tr.update(side_lm(7.0, Posture.UNKNOWN, None, 0.5))
    assert tr.stable_shoulder_xy_cm is None     # reset on the posture change
    assert ms.moving is True                    # window's oldest is LEFT
    assert tr.last_posture is Posture.UNKNOWN


# ---------------------------------------------------------- posture stability

def test_posture_stable_requires_four_seconds():
    tr = tracker.SleepTracker(CFG)
    for i in range(45):                        # t = 0.0 .. 4.4
        t = i / 10
        ms = tr.update(side_lm(t))
        assert ms.posture_stable == (t >= 4.0)  # False at 3.9, True at 4.0