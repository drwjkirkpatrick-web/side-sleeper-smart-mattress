"""safety.py — the safety supervisor (P7): the ruling authority of the bed.

Every control tick the engine asks the supervisor to review the state of the
world BEFORE any air cell is actuated; the supervisor answers with a
SafetyVerdict — may this tick proceed, must the engine collapse to uniform
base support right now, which cells had out-of-bounds targets, and why.

Clinical rationale — SAFETY BEATS SLEEP PRESERVATION.  The 0.45 mmHg/s slew
limit and the 6 s stillness gate exist so a healthy sleeper is never
disturbed by their own bed; they are comfort features, never safety
features.  When the supervisor rules fail_safe, the engine BYPASSES the
slow ramp and returns every cell to uniform base support immediately:
briefly disturbing a sleeper is an acceptable cost for never letting them
lie on a wrong, stale, or ambiguous surface.  A stale or invalid pressure
map means actuating blind on a body that cannot see the bed — a hard
fault.  An empty bed is released to base (a state change, not a fault).
UNKNOWN posture gets a short grace window; past it the system must stop
guessing where the shoulder is.

Clamping semantics: the VERDICT reports which cells were clamped
(``verdict.clamped``); the ENGINE applies the clamp by overwriting exactly
those cells' targets with the clamp bound — ``clamp_targets()`` does that
in one call and never mutates the input mapping.

Event log: one SafetyEvent per condition ONSET.  A condition that stays
active across ticks logs once; it logs again only after clearing and
returning.  Kinds: manual_override, sensor_timeout, invalid_sensor_frame,
bed_empty_release, posture_lost, clamped_targets.  Measured pressures
outside [floor, ceiling] add the diagnostic reason
"pressure_out_of_range" only — they never change ok/fail_safe (the
supervisor rules on what the bed is being COMMANDED to do; the bounds
sweep on targets is what keeps new commands in range).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from core import MattressConfig, Posture, SafetyVerdict

__all__ = ["SafetyEvent", "SafetySupervisor"]

# Canonical condition order (the verdict check order); onsets logged in it.
_EVENT_KINDS: tuple[str, ...] = (
    "manual_override",
    "sensor_timeout",
    "invalid_sensor_frame",
    "bed_empty_release",
    "posture_lost",
    "clamped_targets",
)


@dataclass(frozen=True)
class SafetyEvent:
    """One logged ONSET of a safety condition (append-only log entry).

    t      : seconds — the tick at which the condition was first seen
    kind   : one of the supervisor's condition kinds (see module docstring)
    detail : human-readable context for logs and the CLI
    """

    t: float
    kind: str
    detail: str


class SafetySupervisor:
    """Reviews each tick, rules fail-safe, keeps the onset-deduped event log.

    The supervisor never actuates anything itself: it returns a verdict and
    the engine obeys.  Checks run in pinned order (first fail-safe match
    sets the verdict cause); the target-bounds sweep is independent and
    co-exists with any cause.
    """

    def __init__(self, cfg: MattressConfig) -> None:
        self.cfg = cfg
        #: Flip to True (e.g. from the CLI) to force uniform base support.
        self.manual_override: bool = False
        self._events: list[SafetyEvent] = []
        self._active: frozenset[str] = frozenset()

    # -- public API ---------------------------------------------------------

    @property
    def events(self) -> tuple[SafetyEvent, ...]:
        """The append-only event log (grows monotonically; t ascending)."""
        return tuple(self._events)

    def clamp_targets(
        self, targets: Mapping[tuple[int, int], float]
    ) -> tuple[dict[tuple[int, int], float], tuple[tuple[int, int], ...]]:
        """Clamp every target into [floor_mmhg, ceiling_mmhg].

        Returns ``(clamped, clamped_keys)``: a NEW dict covering the same
        cells in the same key order, where only out-of-bounds values change
        (below floor -> floor, above ceiling -> ceiling), plus the sorted
        keys of the clamped cells.  The input mapping is never modified.

        NaN targets compare False against both bounds and pass through
        untouched — a NaN frame is a map-validity fault handled
        (fail-safe) by the invalid_sensor_frame path before targets matter.
        """
        clamped = dict(targets)
        keys: list[tuple[int, int]] = []
        for cell, value in targets.items():
            if value < self.cfg.floor_mmhg:
                clamped[cell] = self.cfg.floor_mmhg
                keys.append(cell)
            elif value > self.cfg.ceiling_mmhg:
                clamped[cell] = self.cfg.ceiling_mmhg
                keys.append(cell)
        return clamped, tuple(sorted(keys))

    def review(
        self,
        t: float,
        last_map_t: float,
        map_valid: bool,
        posture: Posture,
        unknown_for_s: float,
        targets: Mapping[tuple[int, int], float],
        pressures: Mapping[tuple[int, int], float],
    ) -> SafetyVerdict:
        """Rule on one control tick; the returned verdict is what the
        engine must obey this tick.

        Verdict cause (first fail-safe match wins):
          1. manual_override                  -> ok,   fail-safe (ramp bypassed)
          2. stale map  (t - last_map_t > sensor_timeout_s) -> fault, fail-safe
          3. invalid frame (not map_valid)    -> fault, fail-safe
          4. EMPTY posture                    -> ok,   fail-safe (release, not
                                                       a fault)
          5. UNKNOWN past unknown_grace_s    -> fault, fail-safe
        Independent bounds sweep: out-of-bounds TARGETS are clamped and
        reported (``clamped`` keys + reason "clamped_targets") without
        changing ok/fail_safe.  Out-of-range measured PRESSURES add the
        diagnostic reason "pressure_out_of_range" only.
        """
        cfg = self.cfg
        stale_s = t - last_map_t

        # Evaluate every condition once — the event log records all onsets,
        # including ones masked in the verdict by an earlier check.
        is_override = bool(self.manual_override)
        is_stale = stale_s > cfg.sensor_timeout_s
        is_invalid = not map_valid
        is_empty = posture == Posture.EMPTY
        is_lost = posture == Posture.UNKNOWN and unknown_for_s > cfg.unknown_grace_s
        _, clamped_keys = self.clamp_targets(targets)
        is_clamped = bool(clamped_keys)

        # -- verdict cause: first fail-safe match wins ----------------------
        if is_override:
            ok, fail_safe, reasons = True, True, ("manual_override",)
        elif is_stale:
            ok, fail_safe = False, True
            reasons = ("sensor_timeout", f"stale {stale_s:.1f}s")
        elif is_invalid:
            ok, fail_safe, reasons = False, True, ("invalid_sensor_frame",)
        elif is_empty:
            # Nobody in bed: release the crater to base.  A state change,
            # not a fault — ok stays True.
            ok, fail_safe, reasons = True, True, ("bed_empty_release",)
        elif is_lost:
            ok, fail_safe = False, True
            reasons = ("posture_lost", f"unknown {unknown_for_s:.0f}s")
        else:
            ok, fail_safe, reasons = True, False, ()

        # -- independent bounds sweep on commanded targets ------------------
        if is_clamped:
            reasons = reasons + ("clamped_targets", f"{len(clamped_keys)} cells")

        # -- measured pressures: diagnostic reason only ---------------------
        if any(
            not (cfg.floor_mmhg <= p <= cfg.ceiling_mmhg) for p in pressures.values()
        ):
            reasons = reasons + ("pressure_out_of_range",)

        # -- onset-deduped event log -----------------------------------------
        details: dict[str, str] = {}
        if is_override:
            details["manual_override"] = "manual override: uniform base, ramp bypassed"
        if is_stale:
            details["sensor_timeout"] = f"stale {stale_s:.1f}s"
        if is_invalid:
            details["invalid_sensor_frame"] = "invalid sensor frame (NaN / out of range)"
        if is_empty:
            details["bed_empty_release"] = "bed empty: released to uniform base"
        if is_lost:
            details["posture_lost"] = f"unknown {unknown_for_s:.0f}s"
        if is_clamped:
            details["clamped_targets"] = f"{len(clamped_keys)} cells"
        for kind in _EVENT_KINDS:
            if kind in details and kind not in self._active:
                self._events.append(SafetyEvent(t=t, kind=kind, detail=details[kind]))
        self._active = frozenset(details)

        return SafetyVerdict(
            ok=ok,
            fail_safe=fail_safe,
            reasons=reasons,
            clamped=clamped_keys,
            manual_override=bool(self.manual_override),
        )