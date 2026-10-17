"""Tests for engine.py (P8) — the integration loop.

These exercise the whole pipeline through the real sibling modules over the
default simulated night: settle -> unload -> flip -> re-settle -> re-unload
-> supine release, plus the safety paths (sensor stall, manual override,
empty bed, UNKNOWN grace).
"""
from typing import Optional

import pytest

from core import Landmarks, MattressConfig, Posture
from engine import MattressEngine
from sensors import (BodyPose, SimulatedSensorReader, SimulatedSleeper,
                    SleepScenario, default_demo_scenario)

CFG = MattressConfig()
DT = 0.5


def frame_at(frames, t: float):
    idx = int(round(t / DT))
    assert idx < len(frames), f"no frame at t={t}"
    return frames[idx]


class FlakyReader:
    """Sim reader that dies after ``dies_at`` seconds (sensor stall)."""

    def __init__(self, dies_at: float) -> None:
        self._sim = SimulatedSensorReader(
            SimulatedSleeper(default_demo_scenario()))
        self._dies_at = dies_at

    def read(self, t: float):
        if t >= self._dies_at:
            raise RuntimeError("sensor bus dead")
        return self._sim.read(t)


def test_default_night_runs_clean() -> None:
    eng = MattressEngine()
    frames = eng.run(260.0, dt=DT)
    assert len(frames) == 520
    for k, f in enumerate(frames):
        assert f.t == pytest.approx((k + 1) * DT)
        assert len(f.targets) == 80 and len(f.pressures) == 80
        assert all(p >= CFG.floor_mmhg - 1e-9 for p in f.pressures.values())
        assert all(p <= CFG.ceiling_mmhg + 1e-9 for p in f.pressures.values())
    assert eng.last_map is not None and eng.last_map.is_valid()


def test_first_settle_then_unload() -> None:
    eng = MattressEngine()
    frames = eng.run(60.0, dt=DT)

    settled_ts = [f.t for f in frames if f.settled]
    assert settled_ts, "never settled on the left side"
    first_settled = settled_ts[0]
    assert 5.0 < first_settled <= 8.0  # 6 s stillness gate

    # nothing moves before the gate opens
    for f in frames:
        if f.t < first_settled:
            assert min(f.pressures.values()) == pytest.approx(CFG.base_mmhg)

    # by t=50 the crater has landed (gate ~6 s + ramp ~40 s)
    f50 = frame_at(frames, 50.0)
    assert f50.posture == Posture.LEFT_SIDE
    assert f50.settled
    assert f50.support_inner_mmhg <= 28.0
    assert f50.shoulder_relief_cm >= 2.3
    assert min(f50.pressures.values()) <= 28.0


def test_flip_retargets_right_shoulder() -> None:
    eng = MattressEngine()
    frames = eng.run(130.0, dt=DT)

    # the flip window (boundary t=60, +-3 s) produces moving frames
    assert any(f.moving for f in frames if 57.0 <= f.t <= 67.0)

    # re-settled on the right side with a fresh crater by t=115
    f115 = frame_at(frames, 115.0)
    assert f115.settled
    assert f115.posture == Posture.RIGHT_SIDE
    assert f115.shoulder_xy_cm is not None
    assert f115.shoulder_xy_cm[1] > 90.0  # right edge of the 140 cm mattress
    assert f115.support_inner_mmhg <= 28.0
    assert min(f115.pressures.values()) <= 28.0


def test_supine_releases_crater() -> None:
    eng = MattressEngine()
    frames = eng.run(200.0, dt=DT)

    # crater was open on the left at t=50
    assert min(frame_at(frames, 50.0).pressures.values()) <= 28.0

    # supine from ~t=130: no settle, crater slowly re-inflates to base
    supine = [f for f in frames if 134.0 <= f.t <= 186.0]
    assert supine
    assert all(f.posture == Posture.SUPINE for f in supine)
    assert all(not f.settled for f in supine)

    f180 = frame_at(frames, 180.0)
    assert min(f180.pressures.values()) >= 42.0  # back near uniform base


def test_sensor_stall_fails_safe() -> None:
    eng = MattressEngine(reader=FlakyReader(dies_at=100.0))
    frames = eng.run(140.0, dt=DT)

    # before the stall: normal night
    assert not frame_at(frames, 90.0).fail_safe

    # after the stall: fail-safe to uniform base within the 5 s timeout
    f110 = frame_at(frames, 110.0)
    assert f110.fail_safe
    assert not f110.safety_ok
    assert f110.safety_reasons
    assert any("sensor_timeout" in r or "invalid_sensor_frame" in r
               for r in f110.safety_reasons)
    assert all(p == pytest.approx(CFG.base_mmhg) for p in f110.pressures.values())
    # and the loop kept running without raising
    assert len(frames) == 280


def test_manual_override_fails_safe() -> None:
    eng = MattressEngine()
    eng.run(30.0, dt=DT)
    eng.supervisor.manual_override = True
    f = eng.step(30.0 + DT, DT)
    assert f.fail_safe
    assert f.safety_ok
    assert "manual_override" in f.safety_reasons
    assert all(p == pytest.approx(CFG.base_mmhg) for p in f.pressures.values())


def test_empty_bed_releases() -> None:
    scenario = SleepScenario([BodyPose(t=0.0, posture=Posture.EMPTY,
                                       shoulder_xy_cm=(0.0, 0.0),
                                       head_xy_cm=(0.0, 0.0),
                                       hip_xy_cm=(0.0, 0.0),
                                       label="empty")])
    eng = MattressEngine(reader=SimulatedSensorReader(
        SimulatedSleeper(scenario)))
    frames = eng.run(30.0, dt=DT)

    assert all(f.posture == Posture.EMPTY for f in frames)
    assert all(f.fail_safe for f in frames)
    assert all(f.safety_ok for f in frames)  # release, not a fault
    assert any("bed_empty_release" in r for f in frames
               for r in f.safety_reasons)
    assert all(p == pytest.approx(CFG.base_mmhg)
               for f in frames for p in f.pressures.values())


def test_unknown_posture_grace_then_failsafe() -> None:
    def blind_detector(pmap, cfg):
        return Landmarks(t=pmap.t, posture=Posture.UNKNOWN)

    eng = MattressEngine(detector=blind_detector)
    frames = eng.run(30.0, dt=DT)

    # inside the 20 s grace: no fail-safe, and never settled
    assert not frame_at(frames, 10.0).fail_safe
    assert all(not f.settled for f in frames)

    # past the grace: posture_lost fail-safe
    f25 = frame_at(frames, 25.0)
    assert f25.fail_safe
    assert not f25.safety_ok
    assert any("posture_lost" in r for r in f25.safety_reasons)
    assert all(p == pytest.approx(CFG.base_mmhg) for p in f25.pressures.values())


def test_safety_event_log_populates() -> None:
    eng = MattressEngine(reader=FlakyReader(dies_at=20.0))
    eng.run(40.0, dt=DT)
    events = eng.supervisor.events
    assert events
    kinds = [e.kind for e in events]
    assert "sensor_timeout" in kinds
    ts = [e.t for e in events]
    assert ts == sorted(ts)
    # onset-deduplicated: no consecutive run of identical (kind, t) spam
    assert len([k for k in kinds if k == "sensor_timeout"]) == 1