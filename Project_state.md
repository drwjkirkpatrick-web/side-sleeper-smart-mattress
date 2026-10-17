# Project State: side-sleeper-smart-mattress

> **Last updated:** 2026-10-17
> **Current phase:** build
> **Overall health:** green

---

## 1. Goal (1–2 sentences)
A control program for a side-sleeper smart mattress: pressure sensors locate
the down-side shoulder, and only the air cells under it slowly deflate (a
~2.5 cm "crater") so the neck stays neutral on the same pillow — happier
scalenes, open thoracic outlet, room for the shoulder joint — without ever
waking the sleeper.

## 2. Current Status

### Done
- [x] Ten build prompts authored (`PROMPTS.md`)
- [x] P1 shared domain core: `core.py` (geometry, PressureMap, Landmarks,
      MoveState, CraterPlan, CellTarget, SafetyVerdict, EngineFrame,
      MattressConfig, pressure→height model) + `tests/test_core.py`

### In Progress
- [ ] Wave 1 (parallel subagents, one file each): sensors.py, detection.py,
      tracker.py, zones.py, controller.py, safety.py (+ per-module tests)

### Not Started
- [ ] P8 engine.py (parent-owned integration hub)
- [ ] P9 cli.py + visualizer (subagent)
- [ ] P10 e2e tests + README
- [ ] Final commit; GitHub push (Walker pushes `origin main`)

## 3. Architecture & Key Decisions

| Decision | Rationale | Date |
|---|---|---|
| Flat modules importing from `core.py` | one frozen shared contract; parallel subagents can't drift | 2026-10-17 |
| 32×24 sensor grid, 10×8 air cells, 190×140 cm | dense enough to find the acromion, coarse enough to be buildable hardware | 2026-10-17 |
| Unload target 26 mmHg, base 45, floor 10, ceiling 70 | 26 sits below the ~32 mmHg capillary-perfusion reference | 2026-10-17 |
| Slew 0.45 mmHg/s → full transition ≥ 40 s | sub-arousal actuation; sleeper never woken | 2026-10-17 |
| Stillness gate 6 s; freeze while moving | never adjust under a moving sleeper | 2026-10-17 |
| Head-guard: head cells never lowered | shoulder drop brings neck to neutral on the EXISTING pillow | 2026-10-17 |
| Deadband gates only NEW adjustments; ramps always complete | prevents oscillation without stalling full transitions | 2026-10-17 |
| Fail-safe bypasses the slow ramp (uniform base) | safety beats sleep preservation | 2026-10-17 |
| Sim body model is open-loop (maps don't respond to cell state) | v1 scope; real hardware closes the loop via the sensor grid | 2026-10-17 |

## 4. Blockers & Risks
- **Risk:** subagents drift from pinned contracts → mitigated by exact
  signatures in each brief; parent re-runs full suite on disk before commit.
- **Risk:** Ollama-Cloud provider stalls can kill a wave → partial-timeout
  fallback: parent writes the missing file itself (subagent-batch-production).

## 5. Next Step (only ONE)
> **Next:** Integrate wave-1 modules when they land, then build `engine.py`.

## 6. Environment & Tooling Notes
- Runtime: project venv `.venv/` — run everything with `.venv/bin/python`
  (python3 in PATH is Hermes's own runtime venv; it has no pytest)
  - numpy 2.5.4, pytest 9.1.1, Python 3.14.7, Jetson host
- Tests: `.venv/bin/python -m pytest -q` from project root
- Hermes skills used: subagent-batch-production, project-state-management
- Deployment target: local simulation now; FSR array + air-cell hardware later

## 7. Recent Session Log
- 2026-10-17: Project scaffolded; PROMPTS.md + core.py + core tests green;
  wave 1 (6 module subagents) dispatched.

## 8. References
- Plan / prompt list: `PROMPTS.md` (the ten prompts ARE the plan)
- Contract: `core.py`