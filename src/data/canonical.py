"""Canonical orientation of a case: one rotation per geometry, from the geometry alone.

The registered geometries still differ in orientation (the inlet points a
median 11 degrees, 90th percentile 22, off the mean direction), the
operator is sensitive to it (a 10 degree rotation raised its error by
half), and the per-case error correlates with the inlet's tilt. The flow
does not depend on orientation, so instead of teaching the model to ignore
it, every case is turned into its own fixed frame:

    z  the inlet normal, pointing into the fluid (the inflow direction,
       ``directional.json``);
    x  a reference direction of the geometry, made perpendicular to z;
    y  z cross x (a proper rotation, never a mirror image).

The reference direction (``AXIS_RULES``):

    sac      inlet centroid -> sac centroid (mean of the sac wall nodes)
    outlets  outlet-4 centroid -> outlet-3 centroid (how the bifurcation lies)
    outlet3  inlet centroid -> outlet-3 centroid

A rule is well-conditioned for a case if its direction is at least
``MIN_ANGLE_DEG`` off the inlet axis: closer, the perpendicular part is
small and small shape differences would swing x a lot (a sac far straight
ahead of the inlet, for example). One rule is used for every case, so the
frame means the same thing across the dataset: ``choose_axis_rule`` takes
the one that is well-conditioned for the most training cases
(``aneug normalization --canonical`` reports all three). A case where it is
not falls back to the other rules in order, then to the coordinate axis
least parallel to z; the method used is returned.

The rotation is about the coordinate origin, where the solver pins the
pressure, so gauge pressure is unchanged; coordinates, velocity and every
vector input rotate (x' = R x, u' = R u), and distances and other scalars
do not. Predictions turn back with u = R^T u'. Relative L2 errors of the
velocity vectors are the same in either frame.
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np

from .geometry import GEODESIC_SOURCES

MIN_ANGLE_DEG = 15.0
AXIS_RULES = ("sac", "outlets", "outlet3")


def _references(case) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """The oriented inlet normal and each rule's reference direction (not yet perpendicular)."""
    n = np.asarray(case.directional["inlet_normal"], dtype=np.float64)
    n /= np.linalg.norm(n)
    b = case.geometry["checks"]["boundaries"]
    c = {k: np.asarray(b[k]["centroid"], dtype=np.float64) for k in ("inlet", "outlet3", "outlet4")}
    mesh = case.wall_mesh()
    sac = mesh["pos"][mesh["node_type"] == GEODESIC_SOURCES["geodesic_aneurysm"]].astype(np.float64).mean(axis=0)
    return n, {"sac": sac - c["inlet"], "outlets": c["outlet3"] - c["outlet4"], "outlet3": c["outlet3"] - c["inlet"]}


def _angle_from_axis(v: np.ndarray, n: np.ndarray) -> float:
    """Angle between the line of v and the axis n, in [0, 90] degrees."""
    p = v - (v @ n) * n
    return float(np.degrees(np.arctan2(np.linalg.norm(p), abs(v @ n))))


def rule_angles(case) -> Dict[str, float]:
    """Each rule's direction's angle from the inlet axis (degrees)."""
    n, refs = _references(case)
    return {k: _angle_from_axis(v, n) for k, v in refs.items()}


def choose_axis_rule(cases: Iterable) -> Tuple[str, Dict]:
    """The rule well-conditioned for the most of ``cases`` (ties: the larger median angle), and statistics."""
    angles = {k: [] for k in AXIS_RULES}
    for c in cases:
        for k, a in rule_angles(c).items():
            angles[k].append(a)
    stats = {k: {"well_conditioned": int(sum(x >= MIN_ANGLE_DEG for x in v)), "cases": len(v),
                 "min_deg": float(min(v)), "p05_deg": float(np.percentile(v, 5)), "median_deg": float(np.median(v))}
             for k, v in angles.items()}
    best = max(AXIS_RULES, key=lambda k: (stats[k]["well_conditioned"], stats[k]["median_deg"]))
    return best, stats


def canonical_rotation(case, rule: str = "sac") -> Tuple[np.ndarray, Dict]:
    """(3, 3) rotation R (rows: the canonical x, y, z axes in the case's frame) and how x was chosen.

    ``rule`` is tried first, then the other rules, then a coordinate axis. Needs the geometry stage and
    the directional stage (for the oriented inlet normal) of ``case``.
    """
    if rule not in AXIS_RULES:
        raise ValueError(f"unknown axis rule {rule!r}; available: {AXIS_RULES}")
    n, refs = _references(case)
    info: Dict = {"rule": rule, "angle_deg": _angle_from_axis(refs[rule], n)}
    for method in (rule,) + tuple(r for r in AXIS_RULES if r != rule):
        if _angle_from_axis(refs[method], n) >= MIN_ANGLE_DEG:
            v = refs[method]
            break
    else:
        method = "axis"
        v = np.eye(3)[int(np.argmin(np.abs(n)))]
    p = v - (v @ n) * n
    ex = p / np.linalg.norm(p)
    R = np.stack([ex, np.cross(n, ex), n])
    info["x_axis_from"] = method
    return R, info
