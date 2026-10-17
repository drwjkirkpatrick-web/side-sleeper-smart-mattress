"""zones.py — P5 crater planner: isolate the air cells under the shoulder.

Turns a located down-side shoulder (and, when the detector found one, the
head centroid) into a :class:`~core.CraterPlan`: which air cells lower to
form the shoulder "crater", which taper around it, and which are guarded
because they carry head support.

Region layout (all distances measured from CELL CENTERS to the shoulder
point, in cm):

* inner      — centers within ``cfg.inner_radius_cm`` (9 cm) drop to the full
  unload target (26 mmHg by default, below the ~32 mmHg interface-pressure
  reference associated with capillary perfusion): tissue over the acromion
  stays perfused while the glenohumeral joint gets ~2.5 cm of room to sink.
* taper      — centers in ``(inner_radius_cm, taper_radius_cm]`` (9..22 cm)
  follow a raised-cosine falloff: full unload at the inner edge rising back
  to base at the outer edge, with zero slope at both ends — no support cliff
  at the crater rim that could poke the deltoid or roll the sleeper.
* head_guard — centers within ``cfg.head_guard_radius_cm`` (14 cm) of the
  head centroid stay at base, OVERRIDING inner/taper.  The clinical
  mechanism is that the SHOULDER drops while head support stays exactly
  where it was, so the neck reaches neutral on the SAME pillow; moving the
  pillow region mid-sleep would undo that geometry (and risk arousal).
  When no head was found, a static fallback guard pins every cell whose
  center x <= ``STATIC_HEAD_GUARD_X_CM`` (the pillow region near the head
  end): an unseen head is assumed to be on the pillow, so nothing there is
  ever lowered.
* base       — every other cell keeps base support.

Precedence: head guard > inner > taper > base.  Guarded cells are excluded
from inner/taper, so the plan's three cell sets are disjoint and a guarded
cell is never lowered — even when the guard overlaps the crater.

Every cell key comes from ``geometry.all_cells()``: a shoulder near (or
beyond) the mattress edge simply yields a crater clipped to real grid
cells; no off-grid cell can ever be referenced.
"""
from __future__ import annotations

import math

from core import CellTarget, CraterPlan, MattressConfig, MattressGeometry

__all__ = ["STATIC_HEAD_GUARD_X_CM", "plan_shoulder_crater", "plan_targets"]

# Cells whose center x is at or below this are head-guarded when the head
# was NOT found: the strip near the head end where the pillow sits (x = cm
# from the head end, row 0 = head end).  Conservative by design — an unfound
# head is treated as "possibly on the pillow", so nothing there is lowered.
STATIC_HEAD_GUARD_X_CM = 24.0

# CellTarget.reason vocabulary (mirrors the core.CellTarget docstring).
_REASON_UNLOAD = "shoulder_unload"
_REASON_TAPER = "taper"
_REASON_GUARD = "head_guard"
_REASON_BASE = "base"


def _taper_target_mmhg(d_cm: float, cfg: MattressConfig) -> float:
    """Raised-cosine taper target for a cell at ``d_cm`` from the shoulder.

    ``u = (d - inner_r) / (taper_r - inner_r)`` in [0, 1] and

        target = base - (base - unload) * 0.5 * (1 + cos(pi * u))

    which equals the full unload target at the inner edge, base at the outer
    edge, and rises monotonically in between (zero slope at both ends — no
    support cliff at the crater rim).  Clamped to [floor, ceiling]; a no-op
    for the clinical defaults, where the taper spans 26..45 mmHg inside
    [10, 70].
    """
    span = cfg.taper_radius_cm - cfg.inner_radius_cm
    u = (d_cm - cfg.inner_radius_cm) / span if span > 0.0 else 1.0
    u = min(max(u, 0.0), 1.0)
    drop = (cfg.base_mmhg - cfg.unload_target_mmhg) * 0.5 * (1.0 + math.cos(math.pi * u))
    return min(max(cfg.base_mmhg - drop, cfg.floor_mmhg), cfg.ceiling_mmhg)


def plan_shoulder_crater(
    shoulder_xy_cm: tuple[float, float],
    head_xy_cm: tuple[float, float] | None,
    cfg: MattressConfig,
) -> CraterPlan:
    """Plan the shoulder crater: inner unload ring, cosine taper, head guard.

    Parameters
    ----------
    shoulder_xy_cm:
        (x, y) cm of the down-side shoulder — x from the head end,
        y from the left edge.
    head_xy_cm:
        (x, y) cm of the head centroid, or ``None`` when the detector could
        not find the head (the static pillow-region guard then applies).
    cfg:
        Clinical configuration (radii, pressures, geometry).

    Returns
    -------
    CraterPlan
        ``t = 0.0`` (plans are stateless snapshots; the slow controller owns
        timing), pairwise-disjoint ``inner`` / ``taper`` / ``head_guard``
        cell sets, and the config's unload/base pressures recorded for
        downstream consumers.
    """
    geometry = cfg.geometry
    inner: set[tuple[int, int]] = set()
    taper: dict[tuple[int, int], float] = {}
    guarded: set[tuple[int, int]] = set()

    for cell in geometry.all_cells():
        center = geometry.cell_center_xy_cm(cell[0], cell[1])

        # Head guard first — it OVERRIDES inner/taper.  Head support must
        # never move: the shoulder drop is what lets the neck reach neutral
        # on the existing pillow.
        if head_xy_cm is not None:
            is_guarded = (geometry.dist_cm(center, head_xy_cm)
                          <= cfg.head_guard_radius_cm)
        else:
            # No head found: never lower the pillow region near the head end.
            is_guarded = center[0] <= STATIC_HEAD_GUARD_X_CM
        if is_guarded:
            guarded.add(cell)
            continue

        d = geometry.dist_cm(center, shoulder_xy_cm)
        if d <= cfg.inner_radius_cm:
            inner.add(cell)
        elif d <= cfg.taper_radius_cm:
            taper[cell] = _taper_target_mmhg(d, cfg)

    return CraterPlan(
        t=0.0,
        shoulder_xy_cm=shoulder_xy_cm,
        inner=frozenset(inner),
        taper=taper,
        head_guard=frozenset(guarded),
        unload_target_mmhg=cfg.unload_target_mmhg,
        base_mmhg=cfg.base_mmhg,
    )


def plan_targets(
    plan: CraterPlan,
    geometry: MattressGeometry,
) -> dict[tuple[int, int], CellTarget]:
    """Materialize a plan into exactly one :class:`~core.CellTarget` per cell.

    Same precedence as planning: head-guard cells stay at base (never
    lowered — dropping the shoulder lets the neck reach neutral on the same
    pillow, so the pillow region itself must not move), inner cells get the
    unload target, taper cells get their tapered target, and everything
    else stays at base.  The returned dict covers ``geometry.all_cells()``
    exactly once per cell.

    For plans built by :func:`plan_shoulder_crater` every target lies within
    the originating config's [floor, ceiling] envelope (taper values are
    clamped at plan time); the downstream safety supervisor re-clamps as
    belt-and-suspenders.
    """
    targets: dict[tuple[int, int], CellTarget] = {}
    for cell in geometry.all_cells():
        if cell in plan.head_guard:
            target_mmhg, reason = plan.base_mmhg, _REASON_GUARD
        elif cell in plan.inner:
            target_mmhg, reason = plan.unload_target_mmhg, _REASON_UNLOAD
        elif cell in plan.taper:
            target_mmhg, reason = plan.taper[cell], _REASON_TAPER
        else:
            target_mmhg, reason = plan.base_mmhg, _REASON_BASE
        targets[cell] = CellTarget(r=cell[0], c=cell[1],
                                   target_mmhg=target_mmhg, reason=reason)
    return targets