"""cli.py — command-line interface + ASCII visualizer (P9).

Subcommands
-----------
demo       Run the scripted demo night (settle left, flip right, go supine,
           back left) with periodic ASCII visualization and frame logs.
run        The same rendering/logging loop, open-ended: stream at --dt
           until Ctrl-C, then summarize and exit 0.
calibrate  Capture an empty-bed baseline: per-sensor mean/max over 30 s.
doctor     Self-test: import every pipeline module, run a 5 s engine smoke.

Every frame (printed or not) is logged as one flat record to
<log-dir>/demo_frames.csv and <log-dir>/demo_frames.jsonl so a whole night
can be replayed and audited offline.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from core import EngineFrame, MattressConfig, Posture, PressureMap
from engine import MattressEngine
from sensors import (BodyPose, SimulatedSensorReader, SimulatedSleeper,
                     SleepScenario)

# ASCII heat scale for the sensor grid: 0 mmHg -> ' ', ceiling -> '@'.
_MAP_SCALE = " .:-=+*#%@"

# Flat per-frame log record: CSV header row and JSONL object keys.
LOG_FIELDS = ("t", "posture", "moving", "settled", "fail_safe", "safety_ok",
              "shoulder_x", "shoulder_y", "shoulder_peak_mmhg",
              "support_inner_mmhg", "crater_delta_mmhg",
              "shoulder_relief_cm", "min_pressure")

_DOCTOR_MODULES = ("core", "sensors", "detection", "tracker", "zones",
                   "controller", "safety", "engine", "cli")


# --------------------------------------------------------------------- #
# renderers                                                             #
# --------------------------------------------------------------------- #
def render_pressure_map(pmap: Optional[PressureMap],
                        cfg: MattressConfig) -> str:
    """Render the 32x24 sensor grid as ASCII, head row (row 0) first.

    Char scale ' .:-=+*#%@' spans 0..cfg.ceiling_mmhg; a minimal-width row
    index prefixes every 4th row so the head/feet orientation stays
    readable in the terminal.  Trailing spaces are stripped per row.
    """
    legend = "pressure map (mmHg, row 0 = head) scale: " + _MAP_SCALE.strip()
    if pmap is None:
        return legend + "\nno sensor data"
    rows = cfg.geometry.sensor_rows
    cols = cfg.geometry.sensor_cols
    index_width = len(str((rows - 1) // 4 * 4))   # widest printed row index
    ceiling = cfg.ceiling_mmhg if cfg.ceiling_mmhg > 0 else 1.0
    lines = [legend]
    for i in range(rows):
        chars = []
        for j in range(cols):
            value = float(pmap.grid[i, j])
            if not math.isfinite(value):
                value = 0.0                     # NaN/inf render as empty
            k = int(value / ceiling * (len(_MAP_SCALE) - 1))
            chars.append(_MAP_SCALE[min(max(k, 0), len(_MAP_SCALE) - 1)])
        row = "".join(chars).rstrip()
        prefix = (f"{i:{index_width}d} " if i % 4 == 0
                  else " " * (index_width + 1))
        lines.append((prefix + row).rstrip())
    return "\n".join(lines)


def render_cells(frame: EngineFrame, cfg: MattressConfig) -> str:
    """Render the 10x8 air-cell grid, one char per cell, head row first.

    'O' = crater landed (p <= unload target + 2), 'o' = in flight / taper
    (p < base - 2), '.' = holding at base.
    """
    lines = ["cells: O=unloaded o=in-flight .=base (row 0 = head)"]
    for r in range(cfg.geometry.cell_rows):
        chars = []
        for c in range(cfg.geometry.cell_cols):
            p = frame.pressures.get((r, c), cfg.base_mmhg)
            if p <= cfg.unload_target_mmhg + 2.0:
                chars.append("O")
            elif p < cfg.base_mmhg - 2.0:
                chars.append("o")
            else:
                chars.append(".")
        lines.append("".join(chars))
    return "\n".join(lines)


def frame_line(frame: EngineFrame) -> str:
    """One-line status: time, posture, motion flag, shoulder, support, relief."""
    if frame.settled:
        motion = "settled"
    elif frame.moving:
        motion = "moving"
    else:
        motion = "unsettled"
    if frame.shoulder_xy_cm is None:
        shoulder = "--"
    else:
        shoulder = (f"({frame.shoulder_xy_cm[0]:.1f}, "
                    f"{frame.shoulder_xy_cm[1]:.1f})")
    first_reason = frame.safety_reasons[0] if frame.safety_reasons else ""
    if frame.fail_safe:
        status = f"FAIL-SAFE:{first_reason}" if first_reason else "FAIL-SAFE"
    elif not frame.safety_ok:
        status = f"FAULT:{first_reason}" if first_reason else "FAULT"
    else:
        status = "OK"
    return (f"t={frame.t:05.1f}s {frame.posture.name} {motion} "
            f"shoulder={shoulder} "
            f"inner={frame.support_inner_mmhg:.1f}mmHg "
            f"relief={frame.shoulder_relief_cm:.2f}cm [{status}]")


# --------------------------------------------------------------------- #
# frame logging                                                          #
# --------------------------------------------------------------------- #
def _frame_record(frame: EngineFrame) -> dict:
    """Flat log record for one tick (one CSV row / one JSONL object)."""
    x, y = (frame.shoulder_xy_cm if frame.shoulder_xy_cm is not None
            else (None, None))
    return {
        "t": float(frame.t),
        "posture": frame.posture.value,
        "moving": bool(frame.moving),
        "settled": bool(frame.settled),
        "fail_safe": bool(frame.fail_safe),
        "safety_ok": bool(frame.safety_ok),
        "shoulder_x": None if x is None else float(x),
        "shoulder_y": None if y is None else float(y),
        "shoulder_peak_mmhg": float(frame.shoulder_peak_mmhg),
        "support_inner_mmhg": float(frame.support_inner_mmhg),
        "crater_delta_mmhg": float(frame.crater_delta_mmhg),
        "shoulder_relief_cm": float(frame.shoulder_relief_cm),
        "min_pressure": (float(min(frame.pressures.values()))
                         if frame.pressures else 0.0),
    }


def _write_frame_logs(frames: list[EngineFrame], log_dir: Path) -> None:
    """Write demo_frames.csv (header + one row per frame) and demo_frames.jsonl."""
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "demo_frames.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(LOG_FIELDS)
        for frame in frames:
            rec = _frame_record(frame)
            writer.writerow(["" if rec[k] is None else rec[k]
                             for k in LOG_FIELDS])
    with open(log_dir / "demo_frames.jsonl", "w") as fh:
        for frame in frames:
            fh.write(json.dumps(_frame_record(frame)) + "\n")


# --------------------------------------------------------------------- #
# night loop (demo + run)                                                #
# --------------------------------------------------------------------- #
def _phase_runs(frames: list[EngineFrame]) -> list[tuple[Posture,
                                                        list[EngineFrame]]]:
    """Group the night into contiguous same-posture runs (posture phases)."""
    runs: list[tuple[Posture, list[EngineFrame]]] = []
    for frame in frames:
        if runs and runs[-1][0] is frame.posture:
            runs[-1][1].append(frame)
        else:
            runs.append((frame.posture, [frame]))
    return runs


def _print_summary(engine: MattressEngine) -> None:
    """Final block: per-posture-phase settle/land/relief stats + totals.

    "Crater landed" = first frame (at/after the phase's first settled frame)
    whose inner-cell support average reached the unload target + 2 mmHg.
    """
    cfg = engine.cfg
    frames = engine.frames
    print("== summary ==")
    for posture, run in _phase_runs(frames):
        first_settled = next((f.t for f in run if f.settled), None)
        landed_after = None
        if first_settled is not None:
            landed = next((f.t for f in run
                           if f.t >= first_settled
                           and f.support_inner_mmhg
                           <= cfg.unload_target_mmhg + 2.0), None)
            if landed is not None:
                landed_after = landed - first_settled
        settled_txt = ("--" if first_settled is None
                       else f"{first_settled:05.1f}s")
        landed_txt = "--" if landed_after is None else f"+{landed_after:.1f}s"
        max_relief = max((f.shoulder_relief_cm for f in run), default=0.0)
        print(f"  {posture.value:11s} t={run[0].t:05.1f}-{run[-1].t:05.1f} "
              f"({len(run):4d} frames) first-settled={settled_txt} "
              f"crater-landed={landed_txt} max-relief={max_relief:.2f}cm")
    events = getattr(engine.supervisor, "events", ())
    print(f"safety events: {len(events)}")
    print(f"total frames: {len(frames)}")


def _make_frame_printer(engine: MattressEngine,
                        args: argparse.Namespace) -> Callable[[EngineFrame], None]:
    """Build the on_frame callback: visualize the first frame at/after each
    --interval multiple (marks 0, I, 2I, ...).  --quiet silences it entirely."""
    state = {"mark": 0.0}

    def on_frame(frame: EngineFrame) -> None:
        if args.quiet:
            return
        if frame.t + 1e-9 < state["mark"]:
            return
        print(f"== t={frame.t:05.1f}s ==")
        print(frame_line(frame))
        print(render_cells(frame, engine.cfg))
        if args.map:
            print(render_pressure_map(engine.last_map, engine.cfg))
        print()
        if args.interval > 0:
            # advance past every interval multiple this frame already passed
            state["mark"] += args.interval
            while frame.t + 1e-9 >= state["mark"]:
                state["mark"] += args.interval
        else:
            state["mark"] = float("-inf")    # --interval <= 0: every frame

    return on_frame


def _run_night(args: argparse.Namespace,
               duration: Optional[float]) -> int:
    """Shared demo/run loop: tick, visualize, log, summarize.

    duration=None streams forever at --dt until KeyboardInterrupt, then
    still writes the logs and prints the summary (graceful exit 0).
    """
    if args.dt <= 0:
        print("error: --dt must be > 0", file=sys.stderr)
        return 2
    engine = MattressEngine()
    printer = _make_frame_printer(engine, args)
    try:
        if duration is None:
            while True:
                engine.run(args.dt, args.dt, on_frame=printer)
        else:
            engine.run(duration, args.dt, on_frame=printer)
    except KeyboardInterrupt:
        print("\n== interrupted - flushing logs ==")
    _write_frame_logs(engine.frames, args.log_dir)
    _print_summary(engine)
    return 0


# --------------------------------------------------------------------- #
# subcommands                                                            #
# --------------------------------------------------------------------- #
def _cmd_demo(args: argparse.Namespace) -> int:
    return _run_night(args, duration=args.duration)


def _cmd_run(args: argparse.Namespace) -> int:
    return _run_night(args, duration=None)


def _cmd_calibrate(args: argparse.Namespace) -> int:
    """Empty-bed baseline: 30 s at 0.5 s, per-sensor mean/max -> baseline.json."""
    pose = BodyPose(t=0.0, posture=Posture.EMPTY,
                    shoulder_xy_cm=(0.0, 0.0), head_xy_cm=(0.0, 0.0),
                    hip_xy_cm=(0.0, 0.0), label="empty_baseline")
    scenario = SleepScenario(poses=[pose])
    sleeper = SimulatedSleeper(scenario, noise_mmhg=1.5)
    reader = SimulatedSensorReader(sleeper)

    duration_s = 30.0
    dt = 0.5
    n_samples = int(round(duration_s / dt))
    total: Optional[np.ndarray] = None
    max_grid: Optional[np.ndarray] = None
    t = 0.0
    for _ in range(n_samples):
        t += dt
        grid = np.asarray(reader.read(t).grid, dtype=float)
        total = grid.copy() if total is None else total + grid
        max_grid = (grid.copy() if max_grid is None
                    else np.maximum(max_grid, grid))
    assert total is not None and max_grid is not None
    mean_grid = total / n_samples
    spread = max_grid - mean_grid
    noisiest = np.unravel_index(int(np.argmax(spread)), spread.shape)
    global_mean = float(mean_grid.mean())
    global_max = float(max_grid.max())

    print(f"calibration: {n_samples} frames over {duration_s:.0f}s "
          f"(dt={dt}s), empty bed, noise +/-1.5 mmHg")
    print(f"global mean {global_mean:.2f} mmHg | "
          f"global max {global_max:.2f} mmHg")
    print(f"noisiest sensor: row={noisiest[0]} col={noisiest[1]} "
          f"(max-mean spread {spread[noisiest]:.2f} mmHg)")

    args.log_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "duration_s": 30.0,
        "mean_grid": [[float(v) for v in row] for row in mean_grid],
        "max_grid": [[float(v) for v in row] for row in max_grid],
        "global_mean": global_mean,
        "global_max": global_max,
    }
    with open(args.log_dir / "baseline.json", "w") as fh:
        json.dump(payload, fh)
    print(f"baseline written to {args.log_dir / 'baseline.json'}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    """Self-test: import every module in order, then a 5 s engine smoke."""
    for name in _DOCTOR_MODULES:
        try:
            importlib.import_module(name)
        except Exception as exc:            # bad import or broken module body
            print(f"FAIL {name}: {exc}")
            return 1
        print(f"OK {name}")
    try:
        MattressEngine().run(5.0)
    except Exception as exc:
        print(f"FAIL engine-smoke: {exc}")
        return 1
    print("OK engine-smoke")
    return 0


# --------------------------------------------------------------------- #
# argument parsing                                                       #
# --------------------------------------------------------------------- #
def _add_night_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dt", type=float, default=0.5,
                   help="control tick in seconds (default 0.5)")
    p.add_argument("--interval", type=float, default=10.0,
                   help="print the first frame at/after each multiple of "
                        "this interval (default 10; <=0 prints every frame)")
    p.add_argument("--quiet", action="store_true",
                   help="suppress frame output (logs and summary still "
                        "written)")
    p.add_argument("--map", action="store_true",
                   help="also render the 32x24 pressure heatmap on each "
                        "printed frame")
    p.add_argument("--log-dir", type=Path, default=Path("logs"),
                   help="directory for demo_frames.csv/.jsonl (default: logs)")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="side-sleeper-smart-mattress",
        description="Smart mattress for side sleepers: find the down-side "
                    "shoulder and slowly unload it without waking anyone.")
    sub = parser.add_subparsers(dest="command", required=True,
                                metavar="{demo,run,calibrate,doctor}")

    demo = sub.add_parser(
        "demo", help="run the scripted demo night with ASCII visualization")
    demo.add_argument("--duration", type=float, default=260.0,
                      help="simulated seconds to run (default 260)")
    _add_night_flags(demo)
    demo.set_defaults(func=_cmd_demo)

    run = sub.add_parser(
        "run", help="stream frames live until Ctrl-C (same output and logs)")
    run.add_argument("--duration", type=float, default=None,
                     help="optional stop time in seconds; omit to run "
                          "until interrupted")
    _add_night_flags(run)
    run.set_defaults(func=_cmd_run)

    cal = sub.add_parser("calibrate", help="capture an empty-bed baseline")
    cal.add_argument("--log-dir", type=Path, default=Path("logs"),
                     help="directory for baseline.json (default: logs)")
    cal.set_defaults(func=_cmd_calibrate)

    doc = sub.add_parser("doctor", help="self-test imports + engine smoke")
    doc.set_defaults(func=_cmd_doctor)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.  Returns a process exit code (0 = success)."""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:      # --help exits 0, usage errors exit 2
        return exc.code if isinstance(exc.code, int) else 0
    result: int = args.func(args)
    return result


if __name__ == "__main__":  # pragma: no cover — manual entry
    raise SystemExit(main())