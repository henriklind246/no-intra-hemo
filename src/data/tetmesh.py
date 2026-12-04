"""Tetrahedral mesh of a case's volume points that stays inside the fluid.

The processed cases keep the CFD's volume points but not its cells, and a
stream tracer (ParaView) needs cells to interpolate the velocity between
points. ``fluid_tetrahedra`` triangulates the points (3D Delaunay, Qhull)
and removes the tetrahedra outside the fluid. Delaunay fills the points'
convex hull, which includes the space between branches, the bifurcation
crotch, and the gap where a sac touches its parent artery; unchecked, those
tetrahedra would let streamlines jump between vessels. With the wall mesh
and the same tests the geodesic graph uses (``geometry.volume_graph``), a
tetrahedron is removed if

- one of its edges passes through a wall triangle, or has its midpoint
  outside the wall (a chord across a gap or a concave crotch, which can run
  from wall to wall without passing through a triangle);
- its centroid lies outside the wall;
- it is flat (Qhull's triangulation of coplanar points, e.g. on a cap).

An edge no longer than the sum of its end points' wall distances, and a
centroid inside the wall-free ball of one of its vertices, are inside the
fluid without a test. Every point keeps its own value; ParaView interpolates
linearly inside each tetrahedron. ``info`` counts what was removed and the
points left in no tetrahedron (holes would show up there).
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Tuple

import numpy as np

from .geometry import CROSS_TOL, interpolate, project_to_surface, segments_cross_wall

log = logging.getLogger("aneug")

FLAT = 1e-9  # volume / (longest edge)^3 below this is flat (a regular tetrahedron has 0.118)
_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])


def outside_wall(x: np.ndarray, pos: np.ndarray, faces: np.ndarray, vertex_normals: np.ndarray,
                 tol: float = CROSS_TOL) -> np.ndarray:
    """True for points on the outer side of the wall at their closest wall point (normals point into the
    fluid), as in ``geometry.volume_graph``."""
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        return np.zeros(0, dtype=bool)
    _, face, bary = project_to_surface(x, pos, faces)
    tri = np.asarray(pos, dtype=np.float64)[faces[face]]
    q = (bary[:, :, None] * tri).sum(axis=1)
    normal = interpolate(np.asarray(vertex_normals, dtype=np.float64), faces, face, bary)
    return np.einsum("ij,ij->i", x - q, normal) < -tol


def enclosed_volume(pos: np.ndarray, faces: np.ndarray, vertex_normals: np.ndarray) -> float:
    """Volume (m^3) inside the wall mesh, its open rims (inlet, outlets) closed by a fan from each rim's
    centroid. Triangles are oriented by the fluid-facing vertex normals, so the winding need not be
    consistent."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    p = np.asarray(pos, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).copy()
    a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    into_fluid = np.asarray(vertex_normals, dtype=np.float64)[f].sum(axis=1)
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), into_fluid) > 0  # outward normals point out of the fluid
    f[flip] = f[flip][:, [0, 2, 1]]
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    _, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    rim = directed[counts[inverse.ravel()] == 1]  # boundary edges, in the direction of their (outward) face
    o = p[f].reshape(-1, 3).mean(axis=0)
    q = p - o
    volume = np.einsum("ij,ij->i", q[f[:, 0]], np.cross(q[f[:, 1]], q[f[:, 2]])).sum() / 6
    if len(rim):
        n = len(p)
        _, loop = connected_components(coo_matrix((np.ones(len(rim)), (rim[:, 0], rim[:, 1])), shape=(n, n)),
                                       directed=False)
        for k in np.unique(loop[rim[:, 0]]):
            e = rim[loop[rim[:, 0]] == k]
            apex = p[np.unique(e)].mean(axis=0) - o
            # The cap triangle (apex, b, a) runs the rim edge a -> b backwards, as a closed surface needs.
            volume += np.einsum("ij,ij->i", np.broadcast_to(apex, (len(e), 3)),
                                np.cross(q[e[:, 1]], q[e[:, 0]])).sum() / 6
    return float(volume)


def fluid_tetrahedra(points: np.ndarray, wall_distance: np.ndarray, pos: np.ndarray, faces: np.ndarray,
                     vertex_normals: np.ndarray, *, end_tolerance: float = CROSS_TOL
                     ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """(M, 4) tetrahedra (indices into ``points``) inside the fluid, and statistics (see the module docstring).

    ``end_tolerance`` (m): a wall crossing closer than this to an end of an edge does not count, so a point
    on the wall may lie a little outside the wall mesh."""
    from scipy.spatial import Delaunay

    t0 = time.time()
    p = np.asarray(points, dtype=np.float64)
    wd = np.asarray(wall_distance, dtype=np.float64)
    n = len(p)
    center = p.mean(axis=0)
    scale = float(np.abs(p - center).max()) or 1.0
    tets = Delaunay((p - center) / scale).simplices.astype(np.int64)  # unit box: Qhull's tolerances are relative
    t_delaunay = time.time() - t0
    total = len(tets)

    # Flat tetrahedra.
    a = p[tets[:, 0]]
    vol = np.abs(np.einsum("ij,ij->i", p[tets[:, 1]] - a, np.cross(p[tets[:, 2]] - a, p[tets[:, 3]] - a))) / 6
    longest = np.zeros(total)
    for i, j in _EDGES:
        longest = np.maximum(longest, np.linalg.norm(p[tets[:, i]] - p[tets[:, j]], axis=1))
    flat = vol <= FLAT * longest**3

    # Edges through the wall or with the midpoint outside it.
    pairs = np.sort(tets[:, _EDGES].reshape(-1, 2), axis=1)
    code, inverse = np.unique(pairs[:, 0] * n + pairs[:, 1], return_inverse=True)
    del pairs
    ea, eb = code // n, code % n
    length = np.linalg.norm(p[ea] - p[eb], axis=1)
    check = np.flatnonzero(length > wd[ea] + wd[eb])
    crosses = segments_cross_wall(p[ea[check]], p[eb[check]], pos, faces, tol=end_tolerance)
    mid_out = outside_wall(0.5 * (p[ea[check]] + p[eb[check]]), pos, faces, vertex_normals)
    bad_edge = np.zeros(len(code), dtype=bool)
    bad_edge[check] = crosses | mid_out
    by_edge = bad_edge[inverse.reshape(total, 6)].any(axis=1)

    # Centroids outside the wall.
    c = p[tets].mean(axis=1)
    covered = np.zeros(total, dtype=bool)
    for j in range(4):
        covered |= np.linalg.norm(c - p[tets[:, j]], axis=1) < wd[tets[:, j]]
    test = np.flatnonzero(~covered & ~flat & ~by_edge)
    by_centroid = np.zeros(total, dtype=bool)
    by_centroid[test] = outside_wall(c[test], pos, faces, vertex_normals)

    keep = ~(flat | by_edge | by_centroid)
    kept = tets[keep]
    used = np.zeros(n, dtype=bool)
    used[kept.ravel()] = True
    inside = enclosed_volume(pos, faces, vertex_normals)
    info = {
        "points": int(n),
        "delaunay_tetrahedra": int(total),
        "tetrahedra": int(keep.sum()),
        "removed_flat": int(flat.sum()),
        "removed_edge_through_or_outside_wall": int((by_edge & ~flat).sum()),
        "removed_centroid_outside_wall": int(by_centroid.sum()),
        "edges": int(len(code)),
        "edges_checked_near_wall": int(check.size),
        "edges_crossing_wall": int(crosses.sum()),
        "edges_midpoint_outside": int((mid_out & ~crosses).sum()),
        "points_in_no_tetrahedron": int((~used).sum()),
        "points_in_no_tetrahedron_off_wall": int((~used & (wd > 1e-6)).sum()),
        "volume_m3": float(vol[keep].sum()),
        "removed_volume_m3": float(vol[~keep].sum()),
        "wall_volume_m3": inside,
        "volume_fraction": float(vol[keep].sum() / inside) if inside > 0 else float("nan"),
        "end_tolerance_m": float(end_tolerance),
        "seconds_delaunay": round(t_delaunay, 1),
        "seconds": round(time.time() - t0, 1),
    }
    log.info("tetrahedra: %d of %d Delaunay kept (removed %d flat, %d by an edge through or outside the wall, "
             "%d by the centroid), filling %.2f%% of the volume inside the wall; %d points in no tetrahedron "
             "(%d off the wall); %.0f s",
             info["tetrahedra"], total, info["removed_flat"], info["removed_edge_through_or_outside_wall"],
             info["removed_centroid_outside_wall"], 100 * info["volume_fraction"], info["points_in_no_tetrahedron"],
             info["points_in_no_tetrahedron_off_wall"], info["seconds"])
    return kept, info
