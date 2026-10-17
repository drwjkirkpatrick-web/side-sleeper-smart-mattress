"""End-to-end tests (P10): one continuous simulated night through the real
pipeline — settle, unload, flip, re-settle, re-unload, supine release, back
to the left — plus system-level invariants and a CLI smoke run.

The night fixture runs the full 260 s default scenario ONCE and shares the
frames across tests: this is the audit of the whole program, not of any
single module.
"""
import pytest

import cli
from cli import main
from core import MattressConfig, Posture
from engine import MattressEngine

CFG = MattressConfig()
DT = 0.5


@pytest.fixture(scope="module")
def night():
    eng = MattressEngine()
    return eng.run(260.0, dt=DT)


def frame_at(frames, t: float):
    return frames[int(round(t / DT)) - 1]


# --------------------------------------------------------------------------- #
# the whole night, in order
# --------------------------------------------------------------------------- #

def test_full_night_sequence(night) -> None:
    # phase 1: settled on the left, crater landed by t=50
    f50 = frame_at(night, 50.0)
    assert f50.posture == Posture.LEFT_SIDE and f50.settled
    assert f50.support_inner_mmhg <= 28.0

    # phase 2: flip window produces moving frames, then right-side settle
    assert any(f.moving for f in night if 57.0 <= f.t <= 67.0)
    f115 = frame_at(night, 115.0)
    assert f115.posture == Posture.RIGHT_SIDE and f115.settled
    assert f115.support_inner_mmhg <= 28.0

    # phase 3: supine release (no actuation for back-sleepers)
    supine = [f for f in night if 134.0 <= f.t <= 186.0]
    assert supine and all(f.posture == Posture.SUPINE for f in supine)
    assert all(not f.settled for f in supine)
    f180 = frame_at(night, 180.0)
    assert min(f180.pressures.values()) >= 42.0

    # phase 4: back to the left, crater landed again by the end
    f250 = frame_at(night, 250.0)
    assert f250.posture == Posture.LEFT_SIDE and f250.settled
    assert f250.support_inner_mmhg <= 28.0


# --------------------------------------------------------------------------- #
# system-level invariants
# --------------------------------------------------------------------------- #

def test_never_moves_under_a_moving_body(night) -> None:
    """The freeze guarantee: while the sleeper moves, applied pressures do
    not change at all (fail-safe frames excepted — safety may re-level)."""
    for a, b in zip(night, night[1:]):
        if b.moving and not b.fail_safe:
            assert b.pressures == a.pressures, f"pressures changed at t={b.t}"


def test_unload_stays_inside_the_crater(night) -> None:
    """Only cells within the taper radius of the detected shoulder ever go
    below base — the rest of the mattress keeps full support."""
    geo = CFG.geometry
    for f in night:
        # spatial isolation is complete only once the active crater has
        # landed; before that, the PREVIOUS side's cells are legitimately
        # still re-inflating in place (slew-limited), wherever they are.
        if (f.shoulder_xy_cm is None or f.fail_safe or not f.settled
                or f.support_inner_mmhg > CFG.unload_target_mmhg + 2.0):
            continue
        for (r, c), p in f.pressures.items():
            if p < CFG.base_mmhg - 2.0:
                d = geo.dist_cm(geo.cell_center_xy_cm(r, c), f.shoulder_xy_cm)
                assert d <= CFG.taper_radius_cm + 1e-6, (
                    f"cell {(r, c)} at {d:.1f} cm lowered to {p} at t={f.t}")


def test_head_guard_honored(night) -> None:
    """Cells under the head/pillow region never lower — the neck reaches
    neutral on the SAME pillow, so head support must not move mid-sleep."""
    geo = CFG.geometry
    heads = {50.0: (15.0, 30.0),    # left phase head (scenario pose)
             115.0: (15.0, 110.0)}  # right phase head
    for t, head_xy in heads.items():
        f = frame_at(night, t)
        for (r, c), p in f.pressures.items():
            if geo.dist_cm(geo.cell_center_xy_cm(r, c), head_xy) <= CFG.head_guard_radius_cm:
                assert p >= CFG.base_mmhg - 2.0, (
                    f"head-guard cell {(r, c)} at {p} mmHg at t={t}")


def test_pressure_bounds_and_relief(night) -> None:
    for f in night:
        assert all(CFG.floor_mmhg - 1e-9 <= p <= CFG.ceiling_mmhg + 1e-9
                   for p in f.pressures.values())
        assert 0.0 <= f.shoulder_relief_cm <= 3.0
        assert f.support_inner_mmhg <= CFG.base_mmhg + 1e-9
    max_relief = max(f.shoulder_relief_cm for f in night)
    assert 2.3 <= max_relief <= 2.7  # ~2.5 cm shoulder sink at full unload


# --------------------------------------------------------------------------- #
# CLI smoke, end to end
# --------------------------------------------------------------------------- #

def test_cli_demo_writes_full_log(tmp_path) -> None:
    assert main(["demo", "--duration", "30", "--quiet",
                 "--log-dir", str(tmp_path)]) == 0
    csv_path = tmp_path / "demo_frames.csv"
    jsonl_path = tmp_path / "demo_frames.jsonl"
    assert csv_path.exists() and jsonl_path.exists()
    lines = csv_path.read_text().strip().splitlines()
    assert len(lines) == 61  # header + 60 frames of 0.5 s
    jlines = jsonl_path.read_text().strip().splitlines()
    assert len(jlines) == 60
    import json
    first = json.loads(jlines[0])
    for key in ("t", "posture", "settled", "support_inner_mmhg",
                "shoulder_relief_cm", "min_pressure"):
        assert key in first
    assert float(first["t"]) == pytest.approx(0.5)


def test_doctor_passes() -> None:
    assert main(["doctor"]) == 0


def test_renderers_exist_and_shapes() -> None:
    assert callable(cli.render_pressure_map)
    assert callable(cli.render_cells)
    assert callable(cli.frame_line)
