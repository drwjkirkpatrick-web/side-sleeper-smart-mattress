"""tests/test_controller.py — P6 acceptance tests for SlowController.

Every fixture is built directly from core types (MattressConfig clinical
defaults + hand-built MoveState / target dicts); no sibling modules are
imported, so this file stays green regardless of what the other prompts are
doing in parallel.

The clinical numbers under test: base 45 -> unload 26 is a 19 mmHg
transition; at the pinned 0.45 mmHg/s slew it must take >= 40 s — slow
enough to stay below an adult's arousal threshold.  And while the sleeper
moves, nothing at all may change: the "the bed shifted under me" wake-up
is exactly the failure mode the movement freeze exists to prevent.
"""
from __future__ import annotations

import math

import pytest

from core import MattressConfig, MoveState
from controller import SlowController

CFG = MattressConfig()
ALL_CELLS = set(CFG.geometry.all_cells())
DT = CFG.engine_dt_s                     # 0.5 s control tick
RATE_STEP = CFG.max_rate_mmhg_s * DT     # 0.225 mmHg max change per tick
CAP_EPS = 1e-9                           # pinned tolerance on the slew cap


def settled_state(t: float) -> MoveState:
    """A MoveState past every gate: still, posture stable, settled."""
    return MoveState(t=t, moving=False, still_for_s=30.0,
                     posture_stable=True, settled=True)


def moving_state(t: float) -> MoveState:
    """A MoveState mid-movement: still_for_s resets to 0."""
    return MoveState(t=t, moving=True, still_for_s=0.0,
                     posture_stable=False, settled=False)


# --------------------------------------------------------------------- tests

def test_inner_unload_reaches_26_within_40_to_50_seconds():
    """Pinned acceptance: base 45 -> 26 must take 40-50 s at dt = 0.5 s."""
    ctrl = SlowController(CFG)
    inner = {(2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (3, 4)}
    targets = {cell: CFG.unload_target_mmhg for cell in inner}
    arrival: dict[tuple[int, int], float] = {}
    max_jump = 0.0
    t = 0.0
    for _ in range(120):                                   # 60 s
        before = ctrl.current
        after = ctrl.tick(targets, settled_state(t), DT)
        assert set(after) == ALL_CELLS
        for cell, pressure in after.items():
            jump = abs(pressure - before[cell])
            max_jump = max(max_jump, jump)
            assert CFG.floor_mmhg <= pressure <= CFG.ceiling_mmhg
        for cell in inner:
            if (cell not in arrival
                    and abs(after[cell] - CFG.unload_target_mmhg) <= 1.0 + 1e-6):
                arrival[cell] = t + DT  # the tick starting at t ends at t + dt
        t += DT
    # slew cap held on every tick of the ramp
    assert max_jump <= CFG.max_rate_mmhg_s * DT + CAP_EPS
    # every inner cell arrived within 1 mmHg of 26, and not before 40 s
    for cell in inner:
        assert cell in arrival, f"{cell} never got within 1 mmHg of unload target"
        assert 40.0 - 1e-9 <= arrival[cell] <= 50.0
    # untouched cells never moved at all
    for cell in ALL_CELLS - inner:
        assert ctrl.current[cell] == CFG.base_mmhg


def test_moving_state_freezes_everything_for_60_seconds():
    """While moving: zero total change — the ramp freezes mid-flight."""
    ctrl = SlowController(CFG)
    inner = {(2, 2), (2, 3), (3, 2), (3, 3)}
    targets = {cell: CFG.unload_target_mmhg for cell in inner}
    t = 0.0
    for _ in range(20):                                    # 10 s into the ramp
        ctrl.tick(targets, settled_state(t), DT)
        t += DT
    frozen = ctrl.current
    # white-box: the pinned contract freezes the EMA too, which is not
    # observable through the public API alone.
    eff_frozen = dict(ctrl._eff)
    assert any(frozen[cell] != CFG.base_mmhg for cell in inner)  # mid-flight
    for _ in range(120):                                   # 60 s of movement
        out = ctrl.tick(targets, moving_state(t), DT)
        assert set(out) == ALL_CELLS
        assert out == frozen                               # zero change
        t += DT
    assert ctrl.current == frozen
    assert ctrl._eff == eff_frozen       # effective targets never advanced


def test_deadband_gates_only_new_adjustments():
    """46.5 vs 45 holds, the exact 2.0 boundary holds, 48 moves."""
    cell = (1, 1)
    # inside the deadband -> no change, even fed repeatedly
    ctrl = SlowController(CFG)
    for _ in range(5):
        out = ctrl.tick({cell: 46.5}, settled_state(0.0), DT)
        assert out[cell] == CFG.base_mmhg
    # exact boundary |target - current| == deadband -> still holds
    ctrl = SlowController(CFG)
    out = ctrl.tick({cell: CFG.base_mmhg + CFG.deadband_mmhg},
                    settled_state(0.0), DT)
    assert out[cell] == CFG.base_mmhg
    # beyond the deadband -> ramps, bounded by the slew limit
    ctrl = SlowController(CFG)
    out = ctrl.tick({cell: 48.0}, settled_state(0.0), DT)
    assert CFG.base_mmhg < out[cell] <= CFG.base_mmhg + RATE_STEP + CAP_EPS


def test_inflight_ramp_completes_despite_deadband():
    """Deadband gates NEW adjustments only; a started ramp always finishes."""
    cell = (4, 4)
    ctrl = SlowController(CFG)
    t = 0.0
    for _ in range(20):                    # 10 s: mid-ramp down from 45
        ctrl.tick({cell: CFG.unload_target_mmhg}, settled_state(t), DT)
        t += DT
    mid = ctrl.current[cell]
    assert mid < CFG.base_mmhg             # in flight
    # new target sits INSIDE the deadband of the current pressure: a fresh
    # adjustment would be ignored, but the in-flight ramp must keep going
    new_target = mid + 0.9
    out = ctrl.tick({cell: new_target}, settled_state(t), DT)
    assert out[cell] != mid                # the ramp kept moving
    prev = out
    for _ in range(79):
        out = ctrl.tick({cell: new_target}, settled_state(t), DT)
        assert abs(out[cell] - prev[cell]) <= RATE_STEP + CAP_EPS
        prev = out
        t += DT
    final = ctrl.current[cell]
    # completed: parked within the deadband of the new target
    assert abs(final - new_target) <= CFG.deadband_mmhg
    # and stable now that the deadband has re-armed
    for _ in range(5):
        assert ctrl.tick({cell: new_target}, settled_state(t), DT)[cell] == final
        t += DT


def test_out_of_range_targets_clamp_never_crash():
    """Target 0 clamps to the floor, 500 to the ceiling; NaN degrades."""
    cell = (0, 0)
    # 0 -> clamps to floor 10; applied never leaves the safe band
    ctrl = SlowController(CFG)
    t = 0.0
    for _ in range(200):                                  # 100 s is plenty
        out = ctrl.tick({cell: 0.0}, settled_state(t), DT)
        assert CFG.floor_mmhg <= out[cell] <= CFG.ceiling_mmhg
        t += DT
    assert CFG.floor_mmhg <= ctrl.current[cell] <= CFG.floor_mmhg + 0.3
    # 500 -> clamps to ceiling 70
    ctrl = SlowController(CFG)
    t = 0.0
    for _ in range(200):
        out = ctrl.tick({cell: 500.0}, settled_state(t), DT)
        assert CFG.floor_mmhg <= out[cell] <= CFG.ceiling_mmhg
        t += DT
    assert CFG.ceiling_mmhg - 0.3 <= ctrl.current[cell] <= CFG.ceiling_mmhg
    # NaN is the one value a min/max clamp cannot catch — it must degrade
    # to base instead of poisoning the effective-target EMA forever.
    ctrl = SlowController(CFG)
    out = ctrl.tick({cell: float("nan")}, settled_state(0.0), DT)
    assert out[cell] == CFG.base_mmhg
    assert math.isfinite(ctrl._eff[cell])


def test_single_tick_spike_absorbed_by_ema():
    """A +10 target spike for one tick never jumps past the rate cap."""
    cell = (5, 5)
    ctrl = SlowController(CFG)
    base = ctrl.tick({}, settled_state(0.0), DT)          # settled at base
    assert base[cell] == CFG.base_mmhg
    spike = ctrl.tick({cell: CFG.base_mmhg + 10.0}, settled_state(DT), DT)
    assert abs(spike[cell] - CFG.base_mmhg) <= RATE_STEP + CAP_EPS
    prev = spike
    t = 2 * DT
    for _ in range(30):                    # spike withdrawn -> recovery
        out = ctrl.tick({}, settled_state(t), DT)
        assert abs(out[cell] - prev[cell]) <= RATE_STEP + CAP_EPS
        assert CFG.floor_mmhg <= out[cell] <= CFG.ceiling_mmhg
        prev = out
        t += DT


def test_initial_mapping_is_honored_before_any_tick():
    """A restored state shows up in `current` before any tick runs."""
    ctrl = SlowController(CFG, initial={(3, 3): 30.0})
    pressures = ctrl.current
    assert set(pressures) == ALL_CELLS
    assert pressures[(3, 3)] == 30.0
    assert all(pressures[cell] == CFG.base_mmhg
               for cell in ALL_CELLS - {(3, 3)})
    # out-of-band and non-finite initial values clamp/fall back safely
    ctrl = SlowController(CFG, initial={(3, 3): 500.0})
    assert ctrl.current[(3, 3)] == CFG.ceiling_mmhg
    ctrl = SlowController(CFG, initial={(3, 3): float("nan")})
    assert ctrl.current[(3, 3)] == CFG.base_mmhg


def test_fail_safe_pressures_is_uniform_base():
    ctrl = SlowController(CFG, initial={(3, 3): 30.0})
    expected = {cell: CFG.base_mmhg for cell in ALL_CELLS}
    fail_safe = ctrl.fail_safe_pressures()
    assert fail_safe == expected
    # pure accessor pinned by the contract: controller state is untouched
    assert ctrl.current[(3, 3)] == 30.0
    # and each call returns a fresh dict (no aliasing of internals)
    fail_safe[(3, 3)] = 0.0
    assert ctrl.fail_safe_pressures() == expected


def test_tick_returns_exactly_the_full_cell_grid():
    """Result keys == set(all_cells) exactly; junk in the plan is ignored."""
    ctrl = SlowController(CFG)
    junk_targets = {(2, 2): 26.0,          # real cell, ramps down
                    (99, 99): 50.0,        # off-grid key -> ignored
                    (0, 0): 26,            # int value -> fine
                    (1, 1): None}          # None value -> base fallback
    out = ctrl.tick(junk_targets, settled_state(0.0), DT)
    assert set(out) == ALL_CELLS
    assert len(out) == len(ALL_CELLS)
    assert all(isinstance(v, float) for v in out.values())
    assert all(CFG.floor_mmhg <= v <= CFG.ceiling_mmhg for v in out.values())
    assert (99, 99) not in out
    # (1, 1) degraded to base and sits inside the deadband -> held
    assert out[(1, 1)] == CFG.base_mmhg
    # the two real 26-target cells are ramping down, away from base
    assert out[(2, 2)] < CFG.base_mmhg
    assert out[(0, 0)] < CFG.base_mmhg


def test_ramp_resumes_smoothly_after_moving_hold():
    """Freeze mid-ramp, release: no jump above the cap, still converges."""
    ctrl = SlowController(CFG)
    inner = {(2, 2), (2, 3), (3, 2), (3, 3)}
    targets = {cell: CFG.unload_target_mmhg for cell in inner}
    t = 0.0
    for _ in range(20):                    # 10 s into the ramp
        ctrl.tick(targets, settled_state(t), DT)
        t += DT
    held = ctrl.current
    assert any(held[cell] < CFG.base_mmhg for cell in inner)
    for _ in range(40):                    # 20 s frozen mid-flight
        out = ctrl.tick(targets, moving_state(t), DT)
        assert out == held
        t += DT
    arrived: set[tuple[int, int]] = set()
    for _ in range(120):                   # 60 s resumed
        before = ctrl.current
        out = ctrl.tick(targets, settled_state(t), DT)
        for cell in inner:
            assert abs(out[cell] - before[cell]) <= RATE_STEP + CAP_EPS
            if abs(out[cell] - CFG.unload_target_mmhg) <= 1.0 + 1e-6:
                arrived.add(cell)
        t += DT
    assert arrived == inner                # every cell finished the ramp


def test_hard_step_caps_a_single_huge_tick():
    """dt so large the rate term explodes: the hard 3 mmHg cap rules."""
    ctrl = SlowController(CFG)
    out = ctrl.tick({(2, 2): CFG.unload_target_mmhg}, settled_state(0.0),
                    dt=100.0)
    # rate*dt = 45 > hard_step 3.0 and |eff - cur| ~ 6.65 -> step = 3.0
    assert out[(2, 2)] == pytest.approx(CFG.base_mmhg - CFG.hard_step_mmhg)
    # insane dt must never make the limiter run backwards
    ctrl = SlowController(CFG)
    out = ctrl.tick({(2, 2): CFG.unload_target_mmhg}, settled_state(0.0),
                    dt=-5.0)
    assert out[(2, 2)] == CFG.base_mmhg
    ctrl = SlowController(CFG)
    out = ctrl.tick({(2, 2): CFG.unload_target_mmhg}, settled_state(0.0),
                    dt=float("nan"))
    assert out[(2, 2)] == CFG.base_mmhg