"""Tests for the shared domain core (Prompt 1)."""
import numpy as np
import pytest

from core import (
    CELL_HEIGHT_MAX_CM,
    CELL_HEIGHT_MIN_CM,
    SIDE_POSTURES,
    CellTarget,
    CraterPlan,
    EngineFrame,
    Landmarks,
    MattressConfig,
    MattressGeometry,
    MoveState,
    Posture,
    PressureMap,
    SafetyVerdict,
    base_targets,
    pressure_to_height_cm,
    uniform_pressures,
)

CFG = MattressConfig()
GEO = CFG.geometry


def test_geometry_pitches():
    assert GEO.sensor_row_pitch_cm == pytest.approx(190.0 / 32)
    assert GEO.sensor_col_pitch_cm == pytest.approx(140.0 / 24)
    assert GEO.cell_row_pitch_cm == pytest.approx(19.0)
    assert GEO.cell_col_pitch_cm == pytest.approx(17.5)


def test_cell_center_roundtrip():
    for r in range(GEO.cell_rows):
        for c in range(GEO.cell_cols):
            x, y = GEO.cell_center_xy_cm(r, c)
            assert GEO.cell_of_xy_cm(x, y) == (r, c)


def test_cell_of_xy_clamps():
    assert GEO.cell_of_xy_cm(-10.0, -10.0) == (0, 0)
    assert GEO.cell_of_xy_cm(999.0, 999.0) == (GEO.cell_rows - 1, GEO.cell_cols - 1)


def test_clamp_xy():
    assert GEO.clamp_xy_cm(-5.0, 200.0) == (0.0, 140.0)
    assert GEO.clamp_xy_cm(10.0, 70.0) == (10.0, 70.0)


def test_pressure_to_height():
    assert pressure_to_height_cm(CFG.floor_mmhg, CFG) == CELL_HEIGHT_MIN_CM
    assert pressure_to_height_cm(CFG.ceiling_mmhg, CFG) == CELL_HEIGHT_MAX_CM
    assert pressure_to_height_cm(-100.0, CFG) == CELL_HEIGHT_MIN_CM
    assert pressure_to_height_cm(1000.0, CFG) == CELL_HEIGHT_MAX_CM
    # headline number: unloading base -> target sinks the shoulder ~2.5 cm
    relief = (pressure_to_height_cm(CFG.base_mmhg, CFG)
              - pressure_to_height_cm(CFG.unload_target_mmhg, CFG))
    assert 2.0 < relief < 3.0


def test_config_clinical_sanity():
    assert CFG.floor_mmhg < CFG.unload_target_mmhg < CFG.base_mmhg <= CFG.ceiling_mmhg
    assert CFG.inner_radius_cm < CFG.taper_radius_cm
    # slow enough: a full base->unload transition must take >= min_full_adjust_s
    assert (CFG.max_rate_mmhg_s * CFG.min_full_adjust_s
            >= (CFG.base_mmhg - CFG.unload_target_mmhg) - 1.0)


def test_side_postures():
    assert SIDE_POSTURES == (Posture.LEFT_SIDE, Posture.RIGHT_SIDE)


def test_pressure_map_validity():
    assert PressureMap(np.zeros((32, 24)), 0.0, GEO).is_valid()
    assert not PressureMap(np.full((32, 24), np.nan), 0.0, GEO).is_valid()
    assert not PressureMap(np.full((32, 24), -1.0), 0.0, GEO).is_valid()
    assert not PressureMap(np.zeros((3, 3)), 0.0, GEO).is_valid()


def test_loaded_fraction_and_peak():
    g = np.zeros((32, 24))
    g[0, 0] = 50.0
    pm = PressureMap(g, 1.0, GEO)
    assert pm.peak_mmhg == 50.0
    assert pm.loaded_fraction(8.0) == pytest.approx(1.0 / (32 * 24))


def test_base_targets_cover_grid():
    t = base_targets(CFG)
    assert set(t) == set(GEO.all_cells())
    assert all(v.target_mmhg == CFG.base_mmhg and v.reason == "base"
               for v in t.values())


def test_uniform_pressures():
    p = uniform_pressures(CFG, 33.0)
    assert len(p) == GEO.cell_rows * GEO.cell_cols
    assert set(p.values()) == {33.0}
    assert set(p) == set(GEO.all_cells())


def test_dataclass_construction():
    plan = CraterPlan(0.0, (28.0, 32.0), frozenset({(1, 1)}), {(1, 2): 35.0},
                      frozenset(), CFG.unload_target_mmhg, CFG.base_mmhg)
    verdict = SafetyVerdict(True, False)
    frame = EngineFrame(0.0, 0.5, Posture.LEFT_SIDE, False, True, False, True,
                        (), (28.0, 32.0), 85.0, 26.0, 19.0, 2.5,
                        {(0, 0): 45.0}, {(0, 0): 45.0})
    ms = MoveState(0.0, False, 7.0, True, True, (28.0, 32.0))
    lm = Landmarks(0.0, Posture.LEFT_SIDE)
    assert lm.shoulder_xy_cm is None
    assert plan.unload_target_mmhg == CFG.unload_target_mmhg
    assert frame.settled and ms.settled and verdict.ok
    ct = CellTarget(1, 1, 26.0, "shoulder_unload")
    assert ct.target_mmhg == CFG.unload_target_mmhg