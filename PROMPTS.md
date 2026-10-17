# side-sleeper-smart-mattress — Ten Build Prompts

One program, ten prompts, built in order. Each prompt's deliverable is a module
plus its tests. The shared contract (`core.py`, Prompt 1) pins the types, units,
and clinical defaults every other prompt builds against.

**The idea in one paragraph.** A dense pressure-sensor grid (32×24, row 0 = head
end) watches the mattress. When the sleeper lies on their side, the program
finds the down-side shoulder and slowly deflates only the air cells under it —
a "crater" ~2.5 cm deep. The shoulder sinks in, the neck rides closer to
neutral on the same pillow, the down-side scalenes and upper trapezius stop
over-contracting, the costoclavicular space of the thoracic outlet stays open,
and the glenohumeral joint gets room. Every cell change is slew-rate-limited
(0.45 mmHg/s, so a full transition takes ≥ 40 s) and gated on 6 s of
stillness, so the sleeper is never woken by their own bed.

---

## P1 — Shared domain core (`core.py`)
Model a 190×140 cm mattress with a 32×24 pressure-sensor grid (row 0 = head)
and a 10×8 grid of independently inflatable cells. Units: mmHg / cm / s.
Define frozen dataclasses — `PressureMap`, `Landmarks`, `MoveState`,
`CellTarget`, `CraterPlan`, `SafetyVerdict`, `EngineFrame`, `MattressConfig` —
and encode the clinical defaults: shoulder unload target 26 mmHg (below the
~32 mmHg perfusion reference), floor 10, base 45, ceiling 70; actuation slew
≤ 0.45 mmHg/s (full transition ≥ 40 s); stillness gate 6 s; crater radii
9 / 22 cm; head-guard radius 14 cm; plus a linear pressure→height model to
estimate shoulder sink.
**Accept:** geometry helpers round-trip cm ↔ cell indices; `pytest tests/test_core.py` green.

## P2 — Sensor layer + sleeper simulator (`sensors.py`)
Define the `SimulatedSensorReader.read(t) -> PressureMap` driver interface (the
drop-in point for real hardware). Build `SleepScenario` + `SimulatedSleeper`:
synthesize side-lying pressure maps — head (peak 45 mmHg), shoulder with an
acromion peak ~85, arm ~30, pelvis ~65, thighs ~40 — for LEFT_SIDE (load hugs
the left edge), RIGHT_SIDE, SUPINE (symmetric), EMPTY. Posture transitions
blend blob positions over 6 s with extra turbulence noise. Sensor noise ±1.5
mmHg, optional per-sensor dropouts. `default_demo_scenario()` = the scripted
night: settle left → flip right at t=35 s → supine at t=130 s → back left at
t=190 s → end t=260 s.
**Accept:** side maps show the shoulder as the dominant cephalad peak; supine
maps are left/right symmetric; transitions produce intermediate maps; tests green.

## P3 — Landmark detection (`detection.py`)
`detect_landmarks(pmap, cfg) -> Landmarks`. Threshold at the body threshold,
find 8-connected blobs with a from-scratch flood fill (no scipy), score each
blob (centroid, peak, area). Classify along the mattress axis: head (x < 32,
small), shoulder (x in [18, 62], highest peak — the acromion is the point
load), pelvis (x in [62, 132]). Posture: EMPTY when nothing is loaded;
LEFT/RIGHT_SIDE when the load mass hugs one lateral edge (LEFT_SIDE = mass
near the LEFT edge); SUPINE when left/right masses balance; anything ambiguous
→ UNKNOWN (never PRONE in v1 — conservative). Shoulder confidence from blob
peak and area.
**Accept:** ≥ 90% posture accuracy and shoulder centroid within 5 cm on a
synthetic suite; EMPTY/NaN/fragment maps never crash and never actuate.

## P4 — Movement & stillness tracker (`tracker.py`)
`SleepTracker.update(landmarks) -> MoveState`. Keep a 3 s history window:
MOVING when posture flips, the shoulder centroid displaces > 4 cm across the
window, or detection confidence collapses. Accumulate still-time; require a
side posture, stable ≥ 4 s, and stillness ≥ the 6 s gate before `settled=True`.
Expose an EMA-smoothed stable shoulder position, reset on posture change.
**Accept:** unsettled within ~1 s of a scripted move; settled 6–7 s after it
stops; never settled for supine / empty / unknown.

## P5 — Crater planner — cell isolation (`zones.py`)
`plan_shoulder_crater(shoulder_xy, head_xy, cfg) -> CraterPlan` and
`plan_targets(plan, geometry)`. Inner cells (center ≤ 9 cm from the shoulder)
get the full unload target; a cosine taper runs from full unload at 9 cm to
base at 22 cm. Cells within 14 cm of the head centroid are head-guard: always
base, never lowered — dropping the shoulder lets the neck reach neutral on
the existing pillow, so head support must not move. Everything else stays
base.
**Accept:** crater is a compact connected region around the shoulder; head
cells never lowered even when the guard overlaps the crater; `plan_targets`
covers all 80 cells exactly once; no target outside [floor, ceiling].

## P6 — Slow actuation controller (`controller.py`)
`SlowController.tick(targets, move_state, dt)`. Per cell: EMA-smooth the
target (α = 0.35) so re-plans don't jerk, then slew toward it at ≤ 0.45 mmHg/s
with a hard 3 mmHg per-tick cap, ramping until within 0.25 mmHg of target.
The 2 mmHg deadband only gates NEW adjustments once a cell has settled —
full transitions always complete. While `moving`: freeze everything.
Always clamp to [floor 10, ceiling 70]. `fail_safe_pressures()` = uniform base.
**Accept:** base → 26 takes 40–45 s at dt = 0.5; zero jumps above the rate
cap; holds during a scripted move; insane targets clamp, never crash.

## P7 — Safety supervisor (`safety.py`)
`SafetySupervisor.review(...) -> SafetyVerdict` plus an append-only event log.
Checked in order: manual override → fail-safe; stale sensor frame (> 5 s) →
fail-safe; invalid (NaN/out-of-range) frame → fail-safe; EMPTY → release to
base (not a fault); UNKNOWN posture > 20 s → fail-safe. Any target below
floor or above ceiling is clamped and reported with its cell keys. Events log
each fault ONSET, never duplicate per tick. Fail-safe = uniform base
pressures, deliberately bypassing the slow ramp — safety beats sleep
preservation.
**Accept:** every injected fault type triggers exactly the right verdict and
fail-safe targets; healthy ticks pass clean.

## P8 — Control engine (`engine.py`)
`MattressEngine.step(t) -> EngineFrame` and `run(duration, dt, on_frame)`:
read → detect → track → plan (crater only when settled on a side, else base)
→ safety review (clamp targets; fail-safe overrides the controller outright)
→ controller tick → assemble the frame with posture, settled, shoulder peak,
inner-cell support average, crater delta, and estimated shoulder relief cm.
Fixed 0.5 s tick, full frame history, reader exceptions degrade to "stale
sensor" for the supervisor.
**Accept:** a 10-minute simulated night runs NaN-free; relief rises only
after the stillness gate; flipping sides re-targets the new shoulder; supine
releases the crater; a stalled reader trips fail-safe within ~5 s.

## P9 — CLI + visualizer (`cli.py`)
`python3 cli.py demo` runs the scripted night with ASCII heatmaps — the raw
pressure map and the cell grid (O = unload, o = taper, H = head-guard,
. = base) — a per-interval state line (t, posture, settled, shoulder xy,
inner avg, relief cm), and JSONL + CSV logs under `logs/`. `run` streams live
frames from any reader; `calibrate` captures an empty-bed baseline;
`doctor` self-tests imports and config sanity.
**Accept:** the demo shows the unload completing ~46 s after settle (6 s gate
+ 40 s ramp) and re-targeting after each flip; `--help` documents everything.

## P10 — End-to-end tests + README (`tests/test_e2e.py`, `README.md`)
E2E test of the full cycle: settle → unload to ≤ 28 mmHg inner average →
flip → re-settle → re-unload; supine releases to base; a stalled reader trips
fail-safe and recovery returns to normal. README covers the clinical
rationale (down-side scalene shortening, first-rib elevation and
costoclavicular narrowing at the thoracic outlet, acromion unloading,
neck-to-neutral on an unchanged pillow), the pipeline, the tuning table,
the hardware roadmap (FSR/velostat sensor array, air cells, pump + solenoid
valves, MCU or Jetson host), and the safety notes.
**Accept:** full suite green; README matches the real flags and numbers.