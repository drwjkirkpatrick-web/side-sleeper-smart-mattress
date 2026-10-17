"""tests/test_cli.py — P9 acceptance tests for the CLI.

All tests drive ``cli.main([...])`` in-process (no subprocess) and use
pytest's ``tmp_path`` for --log-dir so the real logs/ directory is never
touched.  Fixtures are built directly from the project modules.
"""
from __future__ import annotations

import csv
import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import cli
from core import (EngineFrame, MattressConfig, Posture, PressureMap,
                  uniform_pressures)

CFG = MattressConfig()

# Pinned flat record fields, in pinned order.
LOG_FIELDS = ["t", "posture", "moving", "settled", "fail_safe", "safety_ok",
              "shoulder_x", "shoulder_y", "shoulder_peak_mmhg",
              "support_inner_mmhg", "crater_delta_mmhg",
              "shoulder_relief_cm", "min_pressure"]


def _frame(pressures: dict, **overrides) -> EngineFrame:
    """A healthy settled LEFT_SIDE frame at t=46.5 unless overridden."""
    fields: dict[str, Any] = dict(t=46.5, dt=0.5, posture=Posture.LEFT_SIDE, moving=False,
                  settled=True, fail_safe=False, safety_ok=True,
                  safety_reasons=(), shoulder_xy_cm=(28.1, 32.4),
                  shoulder_peak_mmhg=85.0, support_inner_mmhg=26.2,
                  crater_delta_mmhg=18.8, shoulder_relief_cm=2.53,
                  targets=dict(pressures), pressures=dict(pressures))
    fields.update(overrides)
    return EngineFrame(**fields)


# --------------------------------------------------------------------- #
# demo                                                                   #
# --------------------------------------------------------------------- #
def test_demo_quiet_writes_frame_logs(tmp_path, capsys):
    rc = cli.main(["demo", "--duration", "20", "--quiet",
                   "--log-dir", str(tmp_path)])
    assert rc == 0

    csv_path = tmp_path / "demo_frames.csv"
    jsonl_path = tmp_path / "demo_frames.jsonl"
    assert csv_path.exists()
    assert jsonl_path.exists()

    with csv_path.open(newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == LOG_FIELDS          # header row
    assert len(rows) == 41                # header + 40 data rows (20s / 0.5s)
    assert all(len(row) == len(LOG_FIELDS) for row in rows)

    lines = jsonl_path.read_text().splitlines()
    assert len(lines) == 40

    first = json.loads(lines[0])
    assert set(first) == set(LOG_FIELDS)
    assert isinstance(first["posture"], str)
    assert isinstance(first["settled"], bool)
    assert 0.0 <= first["min_pressure"] <= CFG.ceiling_mmhg

    ts = [float(row[0]) for row in rows[1:]]
    assert ts[0] == pytest.approx(0.5)
    assert all(b - a == pytest.approx(0.5) for a, b in zip(ts, ts[1:]))

    out = capsys.readouterr().out
    assert "== t=" not in out               # --quiet suppresses frame output
    assert "total frames: 40" in out        # summary still printed


def test_demo_interval_and_map_flag(tmp_path, capsys):
    rc = cli.main(["demo", "--duration", "25", "--interval", "10", "--map",
                   "--log-dir", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "== t=000.5s ==" in out          # first frame satisfies mark 0
    assert "== t=010.0s ==" in out
    assert "== t=020.0s ==" in out
    assert "== t=005.0s ==" not in out      # no prints between marks
    assert "pressure map (mmHg, row 0 = head)" in out   # --map heatmap
    assert (tmp_path / "demo_frames.csv").exists()


# --------------------------------------------------------------------- #
# renderers                                                              #
# --------------------------------------------------------------------- #
def test_render_pressure_map_rows_head_first():
    grid = np.full((32, 24), 10.0)
    grid[0:3, 10:14] = 70.0                 # hot blob at the HEAD end (ceiling)
    pmap = PressureMap(grid=grid, t=0.0, geometry=CFG.geometry)

    out = cli.render_pressure_map(pmap, CFG)
    lines = out.splitlines()
    assert len(lines) == 33                 # 1 legend + 32 map rows
    assert "row 0 = head" in lines[0]
    assert ".:-=+*#%@" in lines[0]

    map_rows = lines[1:]
    for line in map_rows:
        assert len(line[3:]) == 24          # 3-char index prefix + 24 cols
    assert "@" in map_rows[0]               # head row printed first
    assert "@" not in map_rows[-1]          # feet row stays cool
    assert map_rows[0][:3].strip() == "0"   # row index every 4 rows
    assert map_rows[4][:3].strip() == "4"
    assert map_rows[1][:3].strip() == ""    # row 1 carries no index


def test_render_cells_symbols():
    pressures = uniform_pressures(CFG, 45.0)
    pressures[(1, 1)] = 26.0                # crater landed
    pressures[(2, 3)] = 35.0                # in flight / taper
    frame = _frame(pressures)

    out = cli.render_cells(frame, CFG)
    lines = out.splitlines()
    assert len(lines) == 11                 # legend + 10 cell rows
    assert lines[0] == "cells: O=unloaded o=in-flight .=base (row 0 = head)"
    assert all(len(line) == 8 for line in lines[1:])

    block = "".join(lines[1:])
    assert len(block) == 80
    assert block.count("O") == 1
    assert block.count("o") == 1
    assert block.count(".") == 78


def test_frame_line_healthy_and_fail_safe():
    healthy = _frame(uniform_pressures(CFG, 45.0))
    line = cli.frame_line(healthy)
    assert line.startswith("t=046.5s ")     # 1 decimal, zero-padded to 5
    assert "LEFT_SIDE" in line
    assert "settled" in line
    assert "shoulder=(28.1, 32.4)" in line
    assert "inner=26.2mmHg" in line
    assert "relief=2.53cm" in line
    assert line.endswith("[OK]")

    fail_safe = _frame(uniform_pressures(CFG, 45.0), fail_safe=True,
                       safety_ok=False, safety_reasons=("stale sensor frame",))
    assert "[FAIL-SAFE:stale sensor frame]" in cli.frame_line(fail_safe)

    fault = _frame(uniform_pressures(CFG, 45.0), safety_ok=False,
                   safety_reasons=("target out of range",))
    assert "[FAULT:target out of range]" in cli.frame_line(fault)

    moving = _frame(uniform_pressures(CFG, 45.0), settled=False, moving=True,
                    shoulder_xy_cm=None)
    moving_line = cli.frame_line(moving)
    assert " moving " in moving_line
    assert "shoulder=--" in moving_line

    unsettled = _frame(uniform_pressures(CFG, 45.0), settled=False,
                       moving=False, shoulder_xy_cm=None)
    assert " unsettled " in cli.frame_line(unsettled)


# --------------------------------------------------------------------- #
# calibrate                                                              #
# --------------------------------------------------------------------- #
def test_calibrate_writes_baseline_json(tmp_path, capsys):
    rc = cli.main(["calibrate", "--log-dir", str(tmp_path)])
    assert rc == 0

    data = json.loads((tmp_path / "baseline.json").read_text())
    assert data["duration_s"] == 30.0
    assert data["global_mean"] >= 0.0
    assert data["global_max"] >= data["global_mean"]
    assert len(data["mean_grid"]) == 32
    assert all(len(row) == 24 for row in data["mean_grid"])
    assert len(data["max_grid"]) == 32
    assert all(len(row) == 24 for row in data["max_grid"])

    out = capsys.readouterr().out
    assert "noisiest sensor" in out


# --------------------------------------------------------------------- #
# doctor                                                                 #
# --------------------------------------------------------------------- #
def test_doctor_self_test_passes(capsys):
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    for name in ("core", "sensors", "detection", "tracker", "zones",
                 "controller", "safety", "engine", "cli", "engine-smoke"):
        assert f"OK {name}" in out
    assert "FAIL" not in out


# --------------------------------------------------------------------- #
# run + help                                                             #
# --------------------------------------------------------------------- #
def test_run_interrupt_exits_gracefully(tmp_path, capsys, monkeypatch):
    class _HaltEngine:
        """Stub engine: the first run() call simulates Ctrl-C."""

        def __init__(self):
            self.cfg = MattressConfig()
            self.frames = []
            self.supervisor = SimpleNamespace(events=[])

        def run(self, duration_s, dt=None, on_frame=None):
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "MattressEngine", _HaltEngine)
    rc = cli.main(["run", "--log-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "demo_frames.csv").exists()
    assert (tmp_path / "demo_frames.jsonl").exists()
    assert "total frames: 0" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [
    ["--help"],
    ["demo", "--help"],
    ["run", "--help"],
    ["calibrate", "--help"],
    ["doctor", "--help"],
])
def test_help_returns_zero_without_raising(argv):
    assert cli.main(argv) == 0