"""Tests for safety.py (P7) — the safety supervisor.

All verdict inputs are built directly from core types; NO sibling modules
are imported.  Acceptance: every injected fault type triggers exactly the
right verdict and fail-safe ruling; healthy ticks pass clean; events log
each condition ONSET exactly once (never once per tick).  The clinical
behavior under test: fail-safe BYPASSES the slow ramp and collapses every
cell to uniform base — safety beats sleep preservation.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import MattressConfig, Posture, SafetyVerdict  # noqa: E402
from safety import SafetyEvent, SafetySupervisor  # noqa: E402

CFG = MattressConfig()
BASE = CFG.base_mmhg    # 45.0 mmHg
FLOOR = CFG.floor_mmhg  # 10.0 mmHg
CEIL = CFG.ceiling_mmhg  # 70.0 mmHg


def make_sup() -> SafetySupervisor:
    """A fresh supervisor pinned to the frozen clinical defaults."""
    return SafetySupervisor(MattressConfig())


def review(
    sv: SafetySupervisor,
    t: float,
    last_map_t: float | None = None,
    map_valid: bool = True,
    posture: Posture = Posture.LEFT_SIDE,
    unknown_for_s: float = 0.0,
    targets: dict[tuple[int, int], float] | None = None,
    pressures: dict[tuple[int, int], float] | None = None,
) -> SafetyVerdict:
    """Thin wrapper so each test reads as the pinned review() call."""
    return sv.review(
        t=t,
        last_map_t=t if last_map_t is None else last_map_t,
        map_valid=map_valid,
        posture=posture,
        unknown_for_s=unknown_for_s,
        targets={(0, 0): BASE} if targets is None else targets,
        pressures={(0, 0): BASE} if pressures is None else pressures,
    )


def kinds(sv: SafetySupervisor) -> list[str]:
    return [e.kind for e in sv.events]


# 1. healthy tick -----------------------------------------------------------
def test_healthy_tick_passes_clean():
    sv = make_sup()
    v = review(sv, t=42.0)
    assert isinstance(v, SafetyVerdict)
    assert v.ok and not v.fail_safe
    assert v.reasons == ()
    assert v.clamped == ()
    assert v.manual_override is False
    assert sv.events == ()


# 2. stale sensor frame ------------------------------------------------------
def test_stale_map_fails_safe_logs_once_not_per_tick():
    sv = make_sup()
    # Exactly at the 5 s timeout is NOT stale (strict >).
    v0 = review(sv, t=100.0, last_map_t=95.0)
    assert v0.ok and not v0.fail_safe
    assert sv.events == ()
    # 6 s stale -> hard fault, fail-safe (ramp bypassed).
    v = review(sv, t=101.0, last_map_t=95.0)
    assert not v.ok and v.fail_safe
    assert v.reasons == ("sensor_timeout", "stale 6.0s")
    assert kinds(sv) == ["sensor_timeout"]
    # Still stale on the next tick: same ruling, NO duplicate event.
    v2 = review(sv, t=101.5, last_map_t=95.0)
    assert not v2.ok and v2.fail_safe
    assert v2.reasons[0] == "sensor_timeout"
    assert len(sv.events) == 1


# 3. invalid frame -----------------------------------------------------------
def test_invalid_sensor_frame_fails_safe():
    sv = make_sup()
    v = review(sv, t=7.0, map_valid=False)
    assert not v.ok and v.fail_safe
    assert v.reasons == ("invalid_sensor_frame",)
    assert kinds(sv) == ["invalid_sensor_frame"]
    assert isinstance(sv.events[0], SafetyEvent)


# 4. empty bed ---------------------------------------------------------------
def test_empty_bed_releases_to_base_without_fault():
    sv = make_sup()
    v = review(sv, t=5.0, posture=Posture.EMPTY)
    assert v.ok and v.fail_safe  # release to base, but NOT a fault
    assert v.reasons == ("bed_empty_release",)
    assert kinds(sv) == ["bed_empty_release"]
    # Ongoing condition across ticks: no duplicate event.
    v2 = review(sv, t=5.5, posture=Posture.EMPTY)
    assert v2.ok and v2.fail_safe
    assert len(sv.events) == 1


# 5. UNKNOWN posture grace ----------------------------------------------------
def test_unknown_posture_grace_then_posture_lost():
    sv = make_sup()
    # 10 s unknown: inside the 20 s grace -> keep supporting, no fail-safe.
    v = review(sv, t=10.0, posture=Posture.UNKNOWN, unknown_for_s=10.0)
    assert v.ok and not v.fail_safe
    assert sv.events == ()
    # Exactly at the grace boundary (strict >): still inside.
    v_edge = review(sv, t=10.5, posture=Posture.UNKNOWN, unknown_for_s=20.0)
    assert v_edge.ok and not v_edge.fail_safe
    # 25 s unknown: past grace -> fail-safe; the system must stop guessing.
    v2 = review(sv, t=35.0, posture=Posture.UNKNOWN, unknown_for_s=25.0)
    assert not v2.ok and v2.fail_safe
    assert v2.reasons == ("posture_lost", "unknown 25s")
    assert kinds(sv) == ["posture_lost"]


# 6. manual override ---------------------------------------------------------
def test_manual_override_wins_over_stale_map():
    sv = make_sup()
    sv.manual_override = True
    # Would be a 10 s stale fault without the override; override is checked
    # first and wins the verdict cause.
    v = review(sv, t=50.0, last_map_t=40.0)
    assert v.ok and v.fail_safe
    assert v.reasons == ("manual_override",)
    assert v.manual_override is True
    assert "manual_override" in kinds(sv)
    # Persists next tick: same ruling, exactly one override event.
    v2 = review(sv, t=50.5, last_map_t=40.0)
    assert v2.ok and v2.fail_safe
    assert v2.reasons == ("manual_override",)
    assert kinds(sv).count("manual_override") == 1


# 7. target bounds sweep -----------------------------------------------------
def test_out_of_bounds_targets_clamped_and_reported():
    sv = make_sup()
    targets = {(0, 0): 0.0, (1, 1): BASE, (2, 2): 500.0}
    v = review(sv, t=1.0, targets=targets)
    assert v.ok and not v.fail_safe  # clamping alone is not a fault
    assert v.clamped == ((0, 0), (2, 2))
    assert v.reasons == ("clamped_targets", "2 cells")
    assert kinds(sv) == ["clamped_targets"]
    # The verdict reports; clamp_targets applies the bounds.
    clamped, keys = sv.clamp_targets(targets)
    assert clamped[(0, 0)] == FLOOR  # 0.0  -> floor 10
    assert clamped[(2, 2)] == CEIL   # 500  -> ceiling 70
    assert clamped[(1, 1)] == BASE   # in-bounds cell untouched
    assert keys == ((0, 0), (2, 2))
    assert targets[(0, 0)] == 0.0  # input mapping never mutated


# 8. clamp_targets full-copy semantics ----------------------------------------
def test_clamp_targets_returns_full_copy():
    sv = make_sup()
    targets = {(r, c): BASE for r in range(3) for c in range(4)}
    targets[(1, 2)] = -5.0
    targets[(2, 0)] = 99.0
    clamped, keys = sv.clamp_targets(targets)
    assert set(clamped) == set(targets)  # every cell present
    assert clamped is not targets
    assert clamped[(1, 2)] == FLOOR and clamped[(2, 0)] == CEIL
    assert keys == ((1, 2), (2, 0))  # clamped cells listed, sorted
    for cell in set(targets) - set(keys):
        assert clamped[cell] == targets[cell]  # only OOB cells changed
    assert targets[(1, 2)] == -5.0 and targets[(2, 0)] == 99.0


# 9. event log monotonicity ----------------------------------------------------
def test_events_grow_monotonically_with_ascending_t():
    sv = make_sup()
    review(sv, t=0.0)  # healthy: no event
    assert sv.events == ()
    review(sv, t=10.0, last_map_t=3.0)  # stale onset -> first event
    snap1 = sv.events
    assert len(snap1) == 1 and snap1[0].t == 10.0
    review(sv, t=10.5, last_map_t=3.0)  # ongoing: no growth
    assert sv.events == snap1
    review(sv, t=12.0)  # recovered: still no growth
    assert sv.events == snap1
    review(sv, t=20.0, last_map_t=13.0)  # re-onset: exactly one more
    snap2 = sv.events
    assert len(snap2) == 2
    assert snap2[:1] == snap1  # append-only (earlier log is a prefix)
    ts = [e.t for e in snap2]
    assert ts == sorted(ts) and ts[0] < ts[1]  # t ascending


# 10. measured pressure out of range -------------------------------------------
def test_pressure_out_of_range_is_diagnostic_only():
    sv = make_sup()
    v = review(sv, t=2.0, pressures={(0, 0): 80.0})
    assert v.ok and not v.fail_safe  # ruling unchanged
    assert "pressure_out_of_range" in v.reasons
    assert sv.events == ()  # diagnostic reason only: no event kind for it


# 11. override event dedupe across ticks ---------------------------------------
def test_override_event_logs_once_across_ticks():
    sv = make_sup()
    sv.manual_override = True
    review(sv, t=0.0)
    review(sv, t=0.5)
    review(sv, t=1.0)
    assert kinds(sv) == ["manual_override"]
    assert all(e.kind == "manual_override" for e in sv.events)