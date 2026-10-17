"""Tests for zones.py — P5 crater planner (shoulder-cell isolation).

Fixtures are built directly from core (``MattressConfig`` /
``MattressGeometry``); no sibling modules are imported.

Default-geometry reference used throughout: 190 x 140 cm, 10 x 8 cells, so
cell centers sit at x in {9.5, 28.5, 47.5, ...} (19 cm row pitch) and
y in {8.75, 26.25, 43.75, ...} (17.5 cm column pitch).
"""
from __future__ import annotations

import math
from collections import deque

import pytest

from core import CellTarget, MattressConfig, MattressGeometry
from zones import STATIC_HEAD_GUARD_X_CM, plan_shoulder_crater, plan_targets

CFG = MattressConfig()
GEO = CFG.geometry


def _d(cell: tuple[int, int], xy: tuple[float, float]) -> float:
    """Distance in cm from a cell's center to an (x, y) point."""
    center = GEO.cell_center_xy_cm(cell[0], cell[1])
    return GEO.dist_cm(center, xy)


def test_inner_ring_within_inner_radius_default_scenario():
    shoulder, head = (28.0, 32.0), (15.0, 30.0)
    plan = plan_shoulder_crater(shoulder, head, CFG)
    assert plan.inner, "a mid-grid shoulder must yield a non-empty inner ring"
    for cell in plan.inner:
        assert _d(cell, shoulder) <= CFG.inner_radius_cm
    # (1,1) center (28.5, 26.25) lies 5.77 cm from the shoulder: crater core
    assert (1, 1) in plan.inner


def test_taper_band_monotone_cosine_default_scenario():
    shoulder, head = (28.0, 32.0), (15.0, 30.0)
    plan = plan_shoulder_crater(shoulder, head, CFG)
    assert plan.taper, "taper ring must be non-empty"
    by_d: dict[float, list[float]] = {}
    for cell, target in plan.taper.items():
        d = _d(cell, shoulder)
        assert CFG.inner_radius_cm < d <= CFG.taper_radius_cm
        u = (d - CFG.inner_radius_cm) / (CFG.taper_radius_cm - CFG.inner_radius_cm)
        expected = (CFG.base_mmhg
                    - (CFG.base_mmhg - CFG.unload_target_mmhg)
                    * 0.5 * (1.0 + math.cos(math.pi * u)))
        assert target == pytest.approx(expected)
        by_d.setdefault(d, []).append(target)
    # strictly increasing along distinct distances (equal d share a target)
    ds = sorted(by_d)
    for near, far in zip(ds, ds[1:]):
        assert min(by_d[far]) > max(by_d[near])
    assert all(CFG.floor_mmhg <= t <= CFG.ceiling_mmhg for t in plan.taper.values())


def test_head_guard_overrides_inner():
    # Head 4 cm from the shoulder: cell (1,1) is within BOTH the inner radius
    # (5.77 cm) and the head-guard radius (5.85 cm) -> guard wins, stays base.
    plan = plan_shoulder_crater((28.0, 32.0), (24.0, 30.0), CFG)
    cell = (1, 1)
    assert _d(cell, (28.0, 32.0)) <= CFG.inner_radius_cm
    assert _d(cell, (24.0, 30.0)) <= CFG.head_guard_radius_cm
    assert cell in plan.head_guard
    assert cell not in plan.inner and cell not in plan.taper
    ct = plan_targets(plan, GEO)[cell]
    assert ct.target_mmhg == CFG.base_mmhg
    assert ct.reason == "head_guard"


def test_head_guard_overrides_taper():
    # (0,1) center (9.5, 26.25): 19.37 cm from the shoulder (taper band) but
    # only 6.65 cm from the head at (15, 30) -> guarded, never tapered.
    shoulder, head = (28.0, 32.0), (15.0, 30.0)
    plan = plan_shoulder_crater(shoulder, head, CFG)
    cell = (0, 1)
    assert CFG.inner_radius_cm < _d(cell, shoulder) <= CFG.taper_radius_cm
    assert _d(cell, head) <= CFG.head_guard_radius_cm
    assert cell in plan.head_guard
    assert cell not in plan.taper
    ct = plan_targets(plan, GEO)[cell]
    assert ct.target_mmhg == CFG.base_mmhg and ct.reason == "head_guard"


def test_static_head_guard_when_head_missing():
    plan = plan_shoulder_crater((28.0, 32.0), None, CFG)
    expected = {cell for cell in GEO.all_cells()
                if GEO.cell_center_xy_cm(cell[0], cell[1])[0] <= STATIC_HEAD_GUARD_X_CM}
    assert expected  # row 0 centers sit at x = 9.5 cm
    assert plan.head_guard == expected
    targets = plan_targets(plan, GEO)
    for cell in expected:
        assert targets[cell].target_mmhg == CFG.base_mmhg
        assert targets[cell].reason == "head_guard"
    # the crater itself still forms: shoulder x = 28 cm is past the guard
    assert (1, 1) in plan.inner


def test_plan_targets_covers_every_cell_exactly_once():
    plan = plan_shoulder_crater((28.0, 32.0), (15.0, 30.0), CFG)
    targets = plan_targets(plan, GEO)
    assert set(targets) == set(GEO.all_cells())
    assert len(targets) == GEO.cell_rows * GEO.cell_cols == 80
    for cell, ct in targets.items():
        assert isinstance(ct, CellTarget)
        assert (ct.r, ct.c) == cell
        assert ct.reason in {"shoulder_unload", "taper", "head_guard", "base"}
        assert CFG.floor_mmhg <= ct.target_mmhg <= CFG.ceiling_mmhg
        if cell in plan.head_guard:
            assert ct.reason == "head_guard" and ct.target_mmhg == plan.base_mmhg
        elif cell in plan.inner:
            assert ct.reason == "shoulder_unload"
            assert ct.target_mmhg == plan.unload_target_mmhg
        elif cell in plan.taper:
            assert ct.reason == "taper" and ct.target_mmhg == plan.taper[cell]
        else:
            assert ct.reason == "base" and ct.target_mmhg == plan.base_mmhg


def test_plan_structure_disjoint_sets_grid_membership():
    plan = plan_shoulder_crater((28.0, 32.0), (15.0, 30.0), CFG)
    assert plan.t == 0.0
    assert plan.shoulder_xy_cm == (28.0, 32.0)
    assert plan.unload_target_mmhg == CFG.unload_target_mmhg
    assert plan.base_mmhg == CFG.base_mmhg
    assert isinstance(plan.inner, frozenset) and isinstance(plan.head_guard, frozenset)
    assert not (plan.inner & set(plan.taper))
    assert not (plan.inner & plan.head_guard)
    assert not (plan.taper.keys() & plan.head_guard)
    valid = set(GEO.all_cells())
    assert plan.inner <= valid
    assert plan.taper.keys() <= valid
    assert plan.head_guard <= valid


def test_shoulder_near_left_edge_clipped_to_grid():
    # Shoulder 8 cm from the left edge: only cell (1,0), center (28.5, 8.75),
    # lies within 9 cm — the crater is clipped to real grid cells.
    plan = plan_shoulder_crater((28.0, 8.0), (12.0, 8.0), CFG)
    assert plan.inner == {(1, 0)}
    valid = set(GEO.all_cells())
    assert plan.inner <= valid
    assert plan.taper.keys() <= valid
    assert plan.head_guard <= valid
    targets = plan_targets(plan, GEO)
    assert set(targets) == valid
    for ct in targets.values():
        assert CFG.floor_mmhg <= ct.target_mmhg <= CFG.ceiling_mmhg
    assert targets[(1, 0)].reason == "shoulder_unload"
    assert targets[(1, 0)].target_mmhg == CFG.unload_target_mmhg
    # the near-edge head guard is still honored: (0,0) is 2.6 cm from the head
    assert (0, 0) in plan.head_guard


def test_left_right_symmetry_of_crater():
    # Mirrored mid-bed shoulders (y and 140 - y) must mirror the crater.
    plan_l = plan_shoulder_crater((104.5, 35.0), None, CFG)
    plan_r = plan_shoulder_crater((104.5, 105.0), None, CFG)
    assert plan_l.inner and plan_r.inner
    assert len(plan_l.inner) == len(plan_r.inner)
    mirrored = {(r, GEO.cell_cols - 1 - c) for (r, c) in plan_l.inner}
    assert mirrored == plan_r.inner
    assert len(plan_l.taper) == len(plan_r.taper)
    for (r, c), target in plan_l.taper.items():
        assert plan_r.taper[(r, GEO.cell_cols - 1 - c)] == pytest.approx(target)


def test_inner_boundary_inclusive_at_nine_cm():
    head = (5.0, 61.25)  # far from every cell asserted here
    # cell (1,1) center (28.5, 26.25): a shoulder 9.0 cm below puts it at
    # exactly d == inner_radius_cm -> inner (inclusive boundary).
    exact = plan_shoulder_crater((28.5, 35.25), head, CFG)
    assert (1, 1) in exact.inner and (1, 1) not in exact.taper
    # nudge the shoulder 1 mm farther -> taper, just above the unload target
    nudged = plan_shoulder_crater((28.5, 35.251), head, CFG)
    assert (1, 1) not in nudged.inner
    assert (1, 1) in nudged.taper
    assert nudged.taper[(1, 1)] > CFG.unload_target_mmhg
    assert nudged.taper[(1, 1)] == pytest.approx(CFG.unload_target_mmhg, abs=0.01)


def test_taper_edges_match_unload_and_base():
    # 2 cm cell pitch: centers form a lattice of odd-integer cm coordinates,
    # so distances from a lattice-aligned shoulder are exact even integers.
    fine = MattressGeometry(length_cm=190.0, width_cm=140.0,
                            cell_rows=95, cell_cols=70)
    cfg = MattressConfig(geometry=fine)
    shoulder = (95.0, 69.0)  # coincides exactly with cell (47, 34)'s center
    plan = plan_shoulder_crater(shoulder, None, cfg)

    def fine_d(cell):
        return fine.dist_cm(fine.cell_center_xy_cm(cell[0], cell[1]), shoulder)

    assert plan.taper
    ds = sorted({fine_d(cell) for cell in plan.taper})
    assert ds[0] == pytest.approx(CFG.inner_radius_cm + 1.0)  # first ring: 10 cm
    assert ds[-1] == pytest.approx(CFG.taper_radius_cm)       # outer edge: 22 cm
    # inner edge of the taper ~ unload target; outer edge == base exactly
    assert min(plan.taper.values()) == pytest.approx(cfg.unload_target_mmhg, abs=0.5)
    assert max(plan.taper.values()) == pytest.approx(cfg.base_mmhg)
    # every taper target equals the pinned raised-cosine formula
    for cell, target in plan.taper.items():
        d = fine_d(cell)
        u = (d - cfg.inner_radius_cm) / (cfg.taper_radius_cm - cfg.inner_radius_cm)
        expected = (cfg.base_mmhg
                    - (cfg.base_mmhg - cfg.unload_target_mmhg)
                    * 0.5 * (1.0 + math.cos(math.pi * u)))
        assert target == pytest.approx(expected)


def test_crater_compact_and_connected():
    shoulder, head = (28.0, 32.0), (15.0, 30.0)
    plan = plan_shoulder_crater(shoulder, head, CFG)
    lowered = plan.inner | set(plan.taper)
    assert lowered
    # compact: every lowered cell lies inside the taper radius of the shoulder
    for cell in lowered:
        assert _d(cell, shoulder) <= CFG.taper_radius_cm
    # connected: BFS over 4-adjacency from an inner cell reaches all of them
    start = next(iter(plan.inner))
    seen = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for nb in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if nb in lowered and nb not in seen:
                seen.add(nb)
                queue.append(nb)
    assert seen == lowered


def test_targets_within_bounds_across_scenarios():
    scenarios = [
        ((28.0, 32.0), (15.0, 30.0)),
        ((28.0, 32.0), None),
        ((28.0, 8.0), (12.0, 8.0)),
        ((104.5, 35.0), None),
        ((28.5, 35.251), (5.0, 61.25)),
    ]
    for shoulder, head in scenarios:
        plan = plan_shoulder_crater(shoulder, head, CFG)
        targets = plan_targets(plan, GEO)
        assert len(targets) == 80
        for ct in targets.values():
            assert CFG.floor_mmhg <= ct.target_mmhg <= CFG.ceiling_mmhg