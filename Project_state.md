# Project State: side-sleeper-smart-mattress

> **Last updated:** 2026-10-17
> **Current phase:** done (awaiting push)
> **Overall health:** green — build complete, ready to push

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
- [x] P1 shared domain core: `core.py` + `tests/test_core.py` (12 tests)
- [x] Wave 1 (6 parallel subagents, one file each): sensors.py, detection.py,
      tracker.py, zones.py, controller.py, safety.py (+ tests) — 87 tests,
      re-verified by parent; commit fcb0e33
- [x] P8 engine.py (parent-owned integration hub) + tests/test_engine.py
      — 9 integration tests; commit 2954607; full suite 108/108 green

### In Progress
(none — build complete)

### Done (added)
- [x] P9 cli.py + visualizer (subagent, first-run green; parent re-verified
      121/121) — demo/run/calibrate/doctor, ASCII renderers, CSV+JSONL logs
- [x] P10 e2e night test + README (Phosphorus voice) — 129/129 green
- [ ] `git push -u origin main` (remote repo CREATED: drwjkirkpatrick-web/
      side-sleeper-smart-mattress, description + 9 topics set via gh;
      origin = SSH alias github.com-hermes; Walker pushes)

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
| Demo scenario flip moved t=35 → t=60 s | first unload needs gate 6 s + ramp 40 s ≈ 46 s; the old boundary always interrupted it mid-ramp | 2026-10-17 |
| Engine resyncs SlowController after fail-safe | fail_safe_pressures() is a pure accessor (P6 note); rebuild with initial=applied so later ramps start from reality | 2026-10-17 |
| Sim body model is open-loop (maps don't respond to cell state) | v1 scope; real hardware closes the loop via the sensor grid | 2026-10-17 |

## 4. Blockers & Risks
- **Risk:** subagents drift from pinned contracts → mitigated by exact
  signatures in each brief; parent re-runs full suite on disk before commit.
- **Risk:** Ollama-Cloud provider stalls can kill a wave → partial-timeout
  fallback: parent writes the missing file itself (subagent-batch-production).

## 5. Next Step (only ONE)
> **Next:** Walker runs `git push -u origin main` — repo, description, topics, and origin are ready.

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
- 2026-10-17: Wave 1 landed (all 6 first-run green); parent re-verified 99/99
  on disk and committed. P8 engine built by parent; scenario flip timing
  fixed 35→60 s after engine tests exposed the interrupted first unload;
  108/108 green, committed. P9 CLI child dispatched.
- 2026-10-17: P9 CLI landed + verified (121/121). P10: e2e night suite added
  (spatial-isolation invariant tightened to landed frames after a real
  finding — old-side cells legitimately re-inflate in place mid-transition);
  README written in Phosphorus voice. Final: 129/129 green, all ten prompts
  executed. Ready for GitHub push.

## 8. References
- Plan / prompt list: `PROMPTS.md` (the ten prompts ARE the plan)
- Contract: `core.py`