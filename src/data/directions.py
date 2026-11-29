"""Directional geometry features (``aneug directions``): local orientation and vessel size per point.

The geometry stage (geometry.py) gives distances only, which are the same in
every orientation. This stage adds where the vessel points and how wide it is:

    per point, directional_features.npy (N, 7) float32:
        wall_normal_x/y/z      gradient of the wall distance: the unit vector
                               from the closest wall point to the point, i.e.
                               the wall normal into the fluid carried inward
                               (on the wall, the interpolated wall normal).
                               It flips across the vessel's centre line.
        inlet_direction_x/y/z  gradient of geodesic_inlet: the local direction
                               away from the inlet through the fluid, along
                               the vessel. A least-squares fit over the
                               point's edges in the same fluid graph the
                               geodesics use (edges never cross a wall). Its
                               length is about 1 where the distance field is
                               smooth and shorter where fronts from different
                               ways round meet (e.g. inside the sac). Graph
                               distances zig-zag a little, so the fitted
                               gradient is averaged over each point and its
                               neighbours ``SMOOTH_PASSES`` times.
        local_diameter         diameter of the largest ball inside the fluid
                               that contains the point (the "local thickness"):
                               the vessel diameter in a vessel, the size of
                               the sac in the sac. In metres.
    per case, in directional.json:
        inlet_normal           unit normal of the inlet cap, pointing into
                               the fluid: the inflow direction. The datasets
                               give it to every point (inlet_normal_x/y/z).

Everything comes from the processed case (coordinates, geometry features,
wall_projection.npz, wall/wall_mesh.npz, geometry.json), so it works after
the raw files are purged and for any new geometry run through the geometry
stage; nothing comes from the CFD solution or from identifying the neck.

Vectors are in the case's frame and dimensionless, so the normalization
leaves them as they are, and rotating a case rotates them like the
coordinates (``src.train.symmetry``).

Local diameter, how: the centres are the points on the ridge of the wall
distance (the medial axis): off it the wall distance rises at slope 1
towards the axis, so a point is a centre candidate if it rises towards none
of its graph neighbours faster than ``RIDGE_SLOPE``. They are thinned so
that no two kept centres are closer than ``THIN`` times the larger one's
wall distance; each centre's ball (radius = its wall distance, so it holds no
wall) gives its diameter to every point inside it, and every point keeps the
largest, at least twice its own wall distance. The thinning keeps the work
near a few times N.

Thinning moves the kept centres up to ``THIN`` times the radius away from
the ball tangent at a near-wall point's foot, and a ball shifted sideways by
s leaves a gap of about s^2 / (2 r) at the wall, much deeper than the CFD
boundary layer. So a point also counts as inside a ball if it is within
``BALL_MARGIN`` times the radius beyond it and the centre lies on the fluid
side of the point's own closest wall (its wall normal points towards the
centre). That reaches the boundary layer, and a point behind a thin wall
(another vessel) never qualifies: its wall normal points away from the
centre. Points still in no ball (a few, on the wall or in corners) take the
largest value of their neighbours that are in one, once.

The ridge test and that fill use the ``DIAMETER_K`` nearest neighbours,
without any neighbour behind the point's own closest wall
(``wall_side_edges``): cheap, and never across a thin wall. So the diameter
needs only the coordinates, the wall distance and the wall normals, and
``patch_local_diameter`` (``aneug directions --diameter-only``) recomputes it
in an existing file without redoing the rest.

directional.json is written last and marks the stage complete
(``DIRECTIONS_VERSION``). ``directions_case`` skips complete cases unless
told to overwrite; failures are recorded in _failures/directions/.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from . import layout
from .geometry import interpolate, volume_graph
from .provenance import provenance
from .stats import ChannelStats

log = logging.getLogger(__name__)

POINT_CHANNELS = (
    "wall_normal_x", "wall_normal_y", "wall_normal_z",
    "inlet_direction_x", "inlet_direction_y", "inlet_direction_z",
    "local_diameter",
)
CASE_CHANNELS = ("inlet_normal_x", "inlet_normal_y", "inlet_normal_z")
# Input groups, in input order. Vector groups are 3 consecutive channels x, y, z.
GROUPS = {
    "wall_normal": POINT_CHANNELS[0:3],
    "inlet_direction": POINT_CHANNELS[3:6],
    "inlet_normal": CASE_CHANNELS,
    "local_diameter": POINT_CHANNELS[6:7],
}
VECTOR_GROUPS = ("wall_normal", "inlet_direction", "inlet_normal")
SCALAR_CHANNELS = ("local_diameter",)

ON_WALL = 1e-6   # m; closer than this the direction to the closest wall point is noise: use the wall normal
THIN = 0.25      # local diameter: centre spacing, as a fraction of the wall distance
RIDGE_SLOPE = 0.5  # local diameter: a centre candidate's wall distance rises towards no neighbour faster than this
BALL_MARGIN = 0.1  # local diameter: points this fraction of the radius beyond a ball, on its side of the wall, count
BALL_BATCH = 2048
DIAMETER_K = 16  # local diameter: nearest neighbours per point for the ridge test and the fill
SMOOTH_PASSES = 2  # inlet direction: neighbour averages of the fitted gradient (Dijkstra distances zig-zag)


def channels_for(groups) -> list:
    """Input channel names of the given groups, in the canonical order."""
    groups = list(groups)
    if groups == ["all"]:
        groups = list(GROUPS)
    unknown = sorted(set(groups) - set(GROUPS))
    if unknown:
        raise ValueError(f"unknown directional groups {unknown}; available: {list(GROUPS)}")
    return [c for g in GROUPS if g in groups for c in GROUPS[g]]


# --- the features ------------------------------------------------------------


def wall_normal(points: np.ndarray, pos: np.ndarray, faces: np.ndarray, face: np.ndarray, bary: np.ndarray,
                vertex_normals: np.ndarray) -> Tuple[np.ndarray, int]:
    """(N, 3) unit gradient of the wall distance, and the number of points that used the wall normal."""
    p = np.asarray(points, dtype=np.float64)
    closest = interpolate(np.asarray(pos, dtype=np.float64), faces, face, bary)
    v = p - closest
    d = np.linalg.norm(v, axis=1)
    on = d < ON_WALL
    out = np.empty_like(v)
    out[~on] = v[~on] / d[~on, None]
    n = interpolate(np.asarray(vertex_normals, dtype=np.float64), faces, face[on], bary[on])
    out[on] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    return out, int(on.sum())


def graph_gradient(points: np.ndarray, values: np.ndarray, edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Least-squares gradient of ``values`` at every point from its graph edges, weighted by 1/length^2.

    Returns (N, 3) gradients and the number of edges per point (points with
    fewer than 3 get a zero gradient).
    """
    p = np.asarray(points, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    n = len(p)
    a, b = edges[:, 0], edges[:, 1]
    d = p[b] - p[a]
    dv = v[b] - v[a]
    w = 1.0 / np.maximum((d * d).sum(axis=1), 1e-300)
    # Both ends get the same terms: d d^T and dv d do not change sign when the edge is reversed.
    both = lambda x: np.bincount(a, x, n) + np.bincount(b, x, n)
    A = np.empty((n, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            A[:, i, j] = A[:, j, i] = both(w * d[:, i] * d[:, j])
    rhs = np.stack([both(w * dv * d[:, i]) for i in range(3)], axis=1)
    count = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    lam = 1e-6 * np.trace(A, axis1=1, axis2=2) / 3 + 1e-300
    g = np.linalg.solve(A + lam[:, None, None] * np.eye(3), rhs[..., None])[..., 0]
    g[count < 3] = 0.0
    return g, count


def smooth_on_graph(values: np.ndarray, edges: np.ndarray, passes: int) -> np.ndarray:
    """Replace each point's (N, C) value by the mean over itself and its graph neighbours, ``passes`` times."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    a, b = edges[:, 0], edges[:, 1]
    deg = 1 + np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    for _ in range(passes):
        s = v.copy()
        for k in range(v.shape[1]):
            s[:, k] += np.bincount(a, v[b, k], n) + np.bincount(b, v[a, k], n)
        v = s / deg[:, None]
    return v


def wall_side_edges(points: np.ndarray, wall_distance: np.ndarray, wall_normals: np.ndarray,
                    k: int = DIAMETER_K) -> Tuple[np.ndarray, Dict]:
    """Edges (E, 2) of the k-nearest-neighbour graph without those that pass behind an end's own wall.

    An edge no longer than the sum of its ends' wall distances is covered by their two wall-free
    balls and is kept. Any other edge goes if one end lies behind the other's closest wall,
    (x_b - x_a) . n_a < -d_a with n_a a's wall normal (into the fluid) and d_a its wall distance,
    i.e. beyond the wall's tangent plane at a's foot point, or if the ends' wall normals point in
    opposite directions (two walls facing each other: nearly touching vessels, joined sideways).
    That removes the edges to a vessel on the other side of a thin wall, at the cost of a few dot
    products instead of the wall-crossing test of ``volume_graph``. A few edges inside the fluid go
    too (at concave walls), which only removes neighbours.
    """
    from scipy.spatial import cKDTree

    p = np.asarray(points, dtype=np.float64)
    d = np.asarray(wall_distance, dtype=np.float64)
    wn = np.asarray(wall_normals, dtype=np.float64)
    n = len(p)
    k = min(k, n - 1)
    _, nn = cKDTree(p).query(p, k=k + 1)
    i = np.repeat(np.arange(n), k + 1)
    j = nn.ravel()
    keep = i != j
    i, j = np.minimum(i[keep], j[keep]), np.maximum(i[keep], j[keep])
    code = np.unique(i.astype(np.int64) * n + j)
    a, b = code // n, code % n
    dx = p[b] - p[a]
    # Edges no longer than the sum of the ends' wall distances are covered by their two wall-free
    # balls, so they stay in the fluid. Others go if an end lies behind the other's wall, or if the
    # ends' walls face each other (opposite normals): two vessels nearly touching, joined sideways.
    safe = (dx * dx).sum(axis=1) <= (d[a] + d[b]) ** 2
    behind = ((dx * wn[a]).sum(axis=1) < -d[a]) | ((-dx * wn[b]).sum(axis=1) < -d[b])
    facing = (wn[a] * wn[b]).sum(axis=1) < 0
    drop = ~safe & (behind | facing)
    edges = np.stack([a[~drop], b[~drop]], axis=1)
    return edges, {"k": int(k), "edges": int(len(edges)), "edges_removed_behind_wall": int(drop.sum())}


def local_diameter(points: np.ndarray, wall_distance: np.ndarray,
                   wall_normals: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """(N,) diameter of the largest wall-free ball containing each point (see the module docstring).

    ``wall_normals`` (N, 3): the unit wall-distance gradients (``wall_normal``), for the neighbour
    edges (``wall_side_edges``) and the margin test.
    """
    from scipy.spatial import cKDTree

    p = np.asarray(points, dtype=np.float64)
    d = np.asarray(wall_distance, dtype=np.float64)
    wn = np.asarray(wall_normals, dtype=np.float64)
    n = len(p)
    edges, einfo = wall_side_edges(p, d, wn)
    # Off the medial axis the wall distance rises at slope 1 towards the axis; on it, it does not rise in
    # any direction. A point is a candidate centre if it rises towards no neighbour faster than RIDGE_SLOPE.
    a, b = edges[:, 0], edges[:, 1]
    length = np.maximum(np.linalg.norm(p[b] - p[a], axis=1), 1e-300)
    slope = (d[b] - d[a]) / length
    rise = np.full(n, -np.inf)
    np.maximum.at(rise, a, slope)
    np.maximum.at(rise, b, -slope)
    cand = np.flatnonzero((rise < RIDGE_SLOPE) & (d > 0))
    cand = cand[np.argsort(-d[cand], kind="stable")]
    ctree = cKDTree(p[cand])
    suppressed = np.zeros(len(cand), dtype=bool)
    keep = []
    for i, c in enumerate(cand):
        if suppressed[i]:
            continue
        keep.append(c)
        suppressed[ctree.query_ball_point(p[c], THIN * d[c])] = True
    centres = np.asarray(keep, dtype=np.int64)
    tree = cKDTree(p)
    diam = 2 * d
    in_ball = np.zeros(n, dtype=bool)
    memberships = margin_only = 0
    for s in range(0, len(centres), BALL_BATCH):
        c = centres[s:s + BALL_BATCH]
        lists = tree.query_ball_point(p[c], (1 + BALL_MARGIN) * d[c], return_sorted=False)
        lens = np.fromiter((len(x) for x in lists), dtype=np.int64, count=len(lists))
        if not lens.sum():
            continue
        idx = np.concatenate([np.asarray(x, dtype=np.int64) for x in lists])
        cc = np.repeat(c, lens)
        to_centre = p[cc] - p[idx]
        inside = (to_centre * to_centre).sum(axis=1) <= d[cc] ** 2
        # In the margin: only if the centre is on the fluid side of the point's own closest wall.
        ok = inside | ((wn[idx] * to_centre).sum(axis=1) > 0)
        idx, cc = idx[ok], cc[ok]
        np.maximum.at(diam, idx, 2 * d[cc])
        in_ball[idx] = True
        memberships += int(len(idx))
        margin_only += int((~inside[ok]).sum())
    # Points still in no ball take the largest value of their graph neighbours that are in one, once.
    # Graph edges stay in the fluid.
    nb = np.full(n, -np.inf)
    sel = in_ball[b]
    np.maximum.at(nb, a[sel], diam[b[sel]])
    sel = in_ball[a]
    np.maximum.at(nb, b[sel], diam[a[sel]])
    fill = ~in_ball & np.isfinite(nb)
    diam[fill] = np.maximum(diam[fill], nb[fill])
    info = {"neighbour_edges": einfo, "medial_candidates": int(len(cand)), "centres": int(len(centres)),
            "ball_memberships_per_point": memberships / max(n, 1),
            "margin_memberships_per_point": margin_only / max(n, 1),
            "points_in_no_ball": int((~in_ball).sum()), "points_from_neighbours": int(fill.sum())}
    return diam, info


def inlet_normal(geometry: dict, inlet_direction: np.ndarray, geodesic_inlet: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """The inlet cap normal (from the geometry stage), turned to point into the fluid."""
    src = geometry["checks"]["geodesic_sources"]["geodesic_inlet"]
    n = np.asarray(src["normal"], dtype=np.float64)
    n /= np.linalg.norm(n)
    radius = float(src.get("radius") or 0.0)
    near = geodesic_inlet <= max(radius, np.percentile(geodesic_inlet, 1))
    mean_dir = inlet_direction[near].mean(axis=0)
    if n @ mean_dir < 0:
        n = -n
    cos = float(n @ mean_dir / max(np.linalg.norm(mean_dir), 1e-30))
    return n, {"points_near_cap": int(near.sum()),
               "angle_to_mean_inlet_direction_near_cap_deg": float(np.degrees(np.arccos(np.clip(cos, -1, 1))))}


def compute_directions(case) -> Dict[str, Any]:
    """All directional features of one ``ProcessedCase`` with geometry. Nothing is written."""
    pts = np.asarray(case.coordinates, dtype=np.float64)
    geo = np.asarray(case.geometry_features, dtype=np.float64)
    ch = case.geometry_channels
    wall_d, g_in = geo[:, ch.index("wall_distance")], geo[:, ch.index("geodesic_inlet")]
    mesh = case.wall_mesh()
    pos, faces, normals = mesh["pos"], mesh["faces"].astype(np.int64), mesh["fluid_vertex_normals"]
    face, bary = case._projection
    face = np.asarray(face, dtype=np.int64)
    bary = np.asarray(bary, dtype=np.float64)

    checks: Dict[str, Any] = {}
    wn, on_wall = wall_normal(pts, pos, faces, face, bary, normals)
    checks["wall_normal_points_on_wall"] = on_wall
    edges, _, _, ginfo = volume_graph(pts, wall_d, np.asarray(pos, dtype=np.float64), faces,
                                      np.asarray(normals, dtype=np.float64))
    checks["volume_graph"] = ginfo
    gi, count = graph_gradient(pts, g_in, edges)
    gi = smooth_on_graph(gi, edges, SMOOTH_PASSES)
    mag = np.linalg.norm(gi, axis=1)
    checks["inlet_direction"] = {"points_without_fit": int((count < 3).sum()),
                                 "length_median": float(np.median(mag)),
                                 "length_p05": float(np.percentile(mag, 5)),
                                 "length_p95": float(np.percentile(mag, 95))}
    # The wall normals as stored (float32), so ``patch_local_diameter`` on the stored file gives the same.
    diam, dinfo = local_diameter(pts, wall_d, wn.astype(np.float32))
    checks["local_diameter"] = {**dinfo, "median_m": float(np.median(diam)), "max_m": float(diam.max())}
    n_in, ninfo = inlet_normal(case.geometry, gi, g_in)
    checks["inlet_normal"] = ninfo
    features = np.concatenate([wn, gi, diam[:, None]], axis=1).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("non-finite directional features")
    return {"features": features, "inlet_normal": n_in, "checks": checks}


# --- the stage ---------------------------------------------------------------


@dataclass
class DirectionsResult:
    case_id: str
    status: str  # computed or skipped
    seconds: float = 0.0


def directions_case(case_dir: Path, *, overwrite: bool = False) -> DirectionsResult:
    """Compute and write the directional features of one processed case with geometry."""
    from .processed import ProcessedCase

    case_dir = Path(case_dir)
    cid = case_dir.name
    if not layout.has_geometry(case_dir):
        raise FileNotFoundError(f"{case_dir} has no geometry features; run `aneug features {cid}` first")
    if layout.has_directions(case_dir) and not overwrite:
        return DirectionsResult(cid, "skipped")
    t0 = time.time()
    case = ProcessedCase(case_dir)
    res = compute_directions(case)
    marker = case_dir / layout.DIRECTIONAL_METADATA_FILE
    if marker.exists():
        marker.unlink()
    path = case_dir / layout.DIRECTIONAL_FEATURES_FILE
    tmp = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex[:8]}")
    with open(tmp, "wb") as f:
        np.save(f, res["features"])
    os.replace(tmp, path)
    stats = ChannelStats(len(POINT_CHANNELS))
    stats.update(res["features"].astype(np.float64))
    meta = {
        "directions_version": layout.DIRECTIONS_VERSION,
        "case_id": cid,
        "num_points": int(len(res["features"])),
        "point_channels": list(POINT_CHANNELS),
        "case_channels": list(CASE_CHANNELS),
        "inlet_normal": [float(x) for x in res["inlet_normal"]],
        "units": {"wall_normal": "1", "inlet_direction": "1 (m/m)", "local_diameter": "m", "inlet_normal": "1"},
        "feature_stats": stats.to_dict(POINT_CHANNELS),
        "checks": res["checks"],
        "provenance": provenance(),
    }
    tmp = marker.with_name(f".{marker.name}.tmp-{uuid.uuid4().hex[:8]}")
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    os.replace(tmp, marker)
    return DirectionsResult(cid, "computed", time.time() - t0)


def patch_local_diameter(case_dir: Path, *, overwrite: bool = False) -> DirectionsResult:
    """Recompute only the local diameter of a case whose directional features were already written
    (by an earlier version), keeping the other channels and the inlet normal; marks it current.

    The diameter needs only the coordinates, the wall distance and the stored wall normals, so this
    skips the fluid graph and the inlet-direction fit, the slow part of the stage. The result is the
    same as recomputing the case from scratch.
    """
    from .processed import ProcessedCase

    case_dir = Path(case_dir)
    cid = case_dir.name
    marker = case_dir / layout.DIRECTIONAL_METADATA_FILE
    path = case_dir / layout.DIRECTIONAL_FEATURES_FILE
    if not (marker.is_file() and path.is_file()):
        raise FileNotFoundError(f"{case_dir} has no directional features to patch; run `aneug directions {cid}`")
    meta = json.loads(marker.read_text())
    if meta.get("directions_version") == layout.DIRECTIONS_VERSION and not overwrite:
        return DirectionsResult(cid, "skipped")
    if meta.get("point_channels") != list(POINT_CHANNELS):
        raise ValueError(f"{cid}: directional channels {meta.get('point_channels')} are not {list(POINT_CHANNELS)}; "
                         "recompute the case without --diameter-only")
    t0 = time.time()
    case = ProcessedCase(case_dir)
    feats = np.array(np.load(path), dtype=np.float32)
    if feats.shape != (case.num_points, len(POINT_CHANNELS)):
        raise ValueError(f"{cid}: {path.name} has shape {feats.shape}")
    pts = np.asarray(case.coordinates, dtype=np.float64)
    wall_d = np.asarray(case.geometry_features[:, case.geometry_channels.index("wall_distance")], dtype=np.float64)
    diam, dinfo = local_diameter(pts, wall_d, feats[:, 0:3])
    feats[:, POINT_CHANNELS.index("local_diameter")] = diam.astype(np.float32)
    if not np.isfinite(feats).all():
        raise ValueError("non-finite directional features")
    previous = meta.get("directions_version")
    marker.unlink()
    tmp = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex[:8]}")
    with open(tmp, "wb") as f:
        np.save(f, feats)
    os.replace(tmp, path)
    stats = ChannelStats(len(POINT_CHANNELS))
    stats.update(feats.astype(np.float64))
    meta.update({
        "directions_version": layout.DIRECTIONS_VERSION,
        "feature_stats": stats.to_dict(POINT_CHANNELS),
        "local_diameter_patched": {"from_version": previous, "provenance": provenance()},
    })
    meta.setdefault("checks", {})["local_diameter"] = {**dinfo, "median_m": float(np.median(diam)),
                                                       "max_m": float(diam.max())}
    tmp = marker.with_name(f".{marker.name}.tmp-{uuid.uuid4().hex[:8]}")
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    os.replace(tmp, marker)
    return DirectionsResult(cid, "computed", time.time() - t0)


def failure_path(out_root: Path, case_id: str) -> Path:
    return Path(out_root) / layout.FAILURES_SUBDIR / "directions" / f"{case_id}.json"


def record_failure(out_root: Path, case_id: str, exc: BaseException) -> Path:
    import traceback

    path = failure_path(out_root, case_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "case_id": case_id, "stage": "directions", "error_type": type(exc).__name__, "error": str(exc),
        "traceback": traceback.format_exception(type(exc), exc, exc.__traceback__), "provenance": provenance(),
    }, indent=2) + "\n")
    return path


def clear_failure(out_root: Path, case_id: str) -> None:
    path = failure_path(out_root, case_id)
    if path.exists():
        path.unlink()
