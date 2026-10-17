# side-sleeper-smart-mattress

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://img.shields.io/badge/tests-129%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)
![Scope](https://img.shields.io/badge/scope-simulation-orange)
![Actuation](https://img.shields.io/badge/actuation-sub--arousal%200.45%20mmHg%2Fs-9b59b6)

**A mattress that makes room for your shoulder — quietly, gently, while you
stay asleep.**

Side sleeping is the most common posture, and the downside shoulder pays for
it: it takes the load, the neck side-bends to meet a pillow that was never
quite tall enough, and the scalenes work all night. This project is the
control program for a mattress that fixes that — a dense pressure-sensor
grid finds exactly where your shoulder is, and only the air cells directly
under it slowly soften into a *crater*, letting the shoulder sink about
**2.5 cm** so your neck settles toward neutral *on the same pillow*.

No lumps. No whirring. No 3 a.m. wake-up. The bed changes shape slower than
a sleeper can notice, and only under a body that has been still for six
seconds.

---

## Why this matters (the clinical picture)

When you lie on your side, the down-side shoulder is wedged between your
body weight and the mattress:

- **The neck side-bends away from neutral.** The shoulder props the torso
  up; the head, on a pillow, sits lower than the shoulder column. The
  down-side scalenes and upper trapezius stay shortened and over-contracted
  all night.
- **The thoracic outlet narrows.** The scalenes attach to the first rib —
  when they're chronically hypertonic, they tug the rib up into the
  costoclavicular space, the gap the brachial plexus and subclavian vessels
  pass through. Less space, more irritation: think of the numb-arm-on-
  waking complaint side sleepers know well.
- **The glenohumeral joint gets compressed.** The shoulder bears peak
  interface pressure — right over the acromion — with nowhere to go.

The fix is not a firmer or softer mattress overall. It's *local*: lower
support under the shoulder itself so it can drop into the mattress. The
torso stays supported, the neck needs less lateral bend to reach the head,
the down-side scalenes get to rest at something closer to their resting
length, and the shoulder joint gets actual room.

Two design decisions carry most of the clinical weight:

1. **Unload to 26 mmHg** — deliberately below the ~32 mmHg interface-pressure
   reference associated with capillary perfusion, so tissue over the
   acromion stays perfused even while the joint gets room to sink.
2. **Head support never moves.** Dropping the shoulder reduces the
   pillow-height mismatch that caused the neck bend in the first place;
   moving head support mid-sleep would undo that. Head/pillow-zone cells are
   hard-guarded at full support.

## How it works

```
  pressure map            landmarks              movement            crater plan
32 x 24 sensors  ->  head/shoulder/hip  ->  moving vs settled  ->  inner / taper /
(8 mmHg loaded)     blobs + posture        (6 s stillness        head-guard cells
                    (own flood fill)        gate before           (cosine taper,
                                             any actuation)        no support cliff)
                                                                        |
                                                                        v
  fail-safe  <-  safety verdict  <-  slew-limited controller  <-  per-tick targets
  (uniform base)  (stall / invalid /    0.45 mmHg/s max -> full
                   posture lost /          transition >= 40 s
                   manual override)       (freezes while moving)
```

Every 0.5 s tick: read -> detect -> track -> plan -> ramp -> safety gate.
Only cells within **22 cm** of the detected shoulder ever leave base
support; cells within **9 cm** unload fully to 26 mmHg, a cosine taper
bridges 9-22 cm, and cells within **14 cm** of the head are never touched.

The whole control surface is data, frozen and tunable in
`MattressConfig` (`core.py`).

## The ten build prompts

The program was built from ten ordered prompts (full text in
[`PROMPTS.md`](PROMPTS.md)); each maps to a module with its own tests:

1. `core.py` — shared domain model + clinical defaults
2. `sensors.py` — sensor protocol + simulated sleeper (pressure-map physics)
3. `detection.py` — blob finding, posture, shoulder centroid
4. `tracker.py` — movement / stillness state machine
5. `zones.py` — crater planner + head guard
6. `controller.py` — slow slew-limited actuation
7. `safety.py` — fail-safe supervisor + event log
8. `engine.py` — the loop that wires it all together
9. `cli.py` — demo / run / calibrate / doctor + ASCII visualizer
10. e2e tests + this README

## Quickstart

```bash
cd ~/projects/side-sleeper-smart-mattress
python3 -m venv --system-site-packages .venv   # once
.venv/bin/python -m pip install numpy pytest

# watch a full simulated night (left -> flip -> right -> supine -> left)
.venv/bin/python cli.py demo

# slower narrative, with the raw pressure heatmap each step
.venv/bin/python cli.py demo --interval 5 --map

# endless live loop until Ctrl-C
.venv/bin/python cli.py run

# empty-bed baseline scan / self-test
.venv/bin/python cli.py calibrate
.venv/bin/python cli.py doctor

# the full test suite
.venv/bin/python -m pytest -q        # 129 tests
```

What the demo looks like while the crater lands (real output):

```
== t=010.0s ==
t=010.0s LEFT_SIDE settled shoulder=(27.2, 30.7) inner=43.2mmHg relief=0.24cm [OK]
cells: O=unloaded o=in-flight .=base (row 0 = head)
........
........

== t=030.0s ==
t=030.0s LEFT_SIDE settled shoulder=(26.9, 30.4) inner=34.2mmHg relief=1.44cm [OK]
```

inner support slides 45 -> 26 mmHg over ~40 s; `relief` is the estimated
physical sink of the shoulder (about 2.5 cm at full unload). Frames log to
`logs/demo_frames.csv` and `logs/demo_frames.jsonl`.

## Tuning

`MattressConfig` (all values mmHg / cm / s):

- `unload_target_mmhg = 26` — crater target (keep under the ~32 perfusion reference)
- `base_mmhg = 45`, `floor_mmhg = 10`, `ceiling_mmhg = 70` — support envelope
- `inner_radius_cm = 9`, `taper_radius_cm = 22` — crater size
- `head_guard_radius_cm = 14` — no-lowering zone around the head
- `max_rate_mmhg_s = 0.45` — actuation speed (40 s full transition)
- `stillness_gate_s = 6` — quiet period before any change
- `engine_dt_s = 0.5` — control tick

## Safety design

- **Fail-safe beats sleep preservation:** a stalled sensor bus (>5 s), an
  invalid frame, a posture the detector can't name for >20 s, an empty bed,
  or the manual override each collapse every cell to uniform base support
  immediately — bypassing the slow ramp on purpose.
- **Hard bounds:** no cell command leaves [10, 70] mmHg; the controller
  enforces a per-tick cap on top of the slew limit.
- **Never under a moving body:** all ramps freeze the instant the tracker
  sees movement, and resume where they left off.
- **Conservative by default:** ambiguous pressure maps read as UNKNOWN, and
  UNKNOWN never actuates.

## Scope and honest limitations

- The simulator is **open-loop**: sensor maps don't yet respond to cell
  state. On real hardware the sensor grid closes that loop for free.
- Pressure values are an interface-pressure proxy; real cells need
  calibration of the pressure -> height curve.
- This is a wellness/sleep-comfort simulation, **not a medical device**;
  it does not diagnose or treat thoracic outlet syndrome or anything else.

## Hardware roadmap (v2)

- **Sensing:** FSR / velostat 32x24 array (or two 16x24 strips) -> ADC -> MCU
  or the host's SPI/I2C, replacing `SimulatedSensorReader` 1:1.
- **Actuation:** 80 independently controlled air cells, quiet diaphragm pump
  + solenoid valve matrix (10x8), PWM relief valves for the slow ramps.
- **Host:** anything that runs Python 3.10+ (a Jetson fits, with headroom
  for a camera-based sleep-stage model later — actuation could then gate on
  actual sleep depth, not just stillness).

## License

MIT.
