"""The solver's wall shear stress for each processed case (``aneug wss``), and the blood viscosity law.

The raw ``wall_data.pt`` of every transient case holds the CFD's wall shear
stress (Pa) at the nodes of the wall mesh, for every snapshot:
``x/y/z_wall_shear`` and its magnitude ``wall_shear``, (T, M, 1) each, with
the node coordinates ``x/y/z_coordinate`` in the volume's frame (stable_0:
T = 80, M = 35488, the node count of ``wall_graph_static.pt``). This stage
copies it into the processed case, so WSS can be evaluated after the raw
data is purged:

    wall/wss.npy    (T, M, 3) float32, Pa, in the node order of wall/wall_mesh.npz
                    (NaN for orphan nodes the solver file does not have)
    wall/wss.json   checks and statistics; written last, marks the stage complete

Checks. The solver's nodes are matched to the wall mesh: the same order if
the coordinates agree within ``MATCH_TOL_M``, otherwise by nearest node,
which must be within ``MATCH_TOL_M`` and one-to-one for every non-orphan
node, or the case fails. The number of snapshots must equal the processed
solution's. Recorded only: whether the coordinates are the same in every
snapshot, how well the vector's length matches ``wall_shear``, how far the
vector is from tangential (its component along the fluid-facing normal),
and the snapshot of largest mean WSS.

Viscosity. The CFD is non-Newtonian: ``viscosity_lam`` in blood_data.pt
ranges from 0.0035 to 0.014 Pa s in stable_0. WSS from a predicted velocity
needs the same law, applied to the shear rate at the wall. ``CARREAU_BLOOD``
is the usual Carreau model of blood (Cho & Kensey 1991), whose
infinite-shear viscosity matches the dataset's minimum. The check here
(on by default; ``--no-viscosity-check`` skips it) reads two snapshots of
blood_data.pt, takes the shear rate sqrt(2 S:S) from the solver's velocity
gradients, compares ``viscosity_lam`` with the law and fits the four
parameters, so the law can be confirmed before WSS is evaluated.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional

import numpy as np

from . import layout, raw
from .provenance import provenance

log = logging.getLogger("aneug.wss")

MATCH_TOL_M = 1e-6  # 1 micrometre; the wall mesh spacing is ~0.2 mm
WSS_FIELDS = ("x_wall_shear", "y_wall_shear", "z_wall_shear")
MAGNITUDE_FIELD = "wall_shear"
# Cho & Kensey (1991) Carreau model of blood: mu(g) = mu_inf + (mu0 - mu_inf) (1 + (lam g)^2)^((n - 1) / 2).
CARREAU_BLOOD = {"mu0": 0.056, "mu_inf": 0.00345, "lam": 3.313, "n": 0.3568}
GRADIENT_FIELDS = tuple(f"d{a}_velocity_d{b}" for a in "xyz" for b in "xyz")  # row a: velocity component
VISCOSITY_FIELD = "viscosity_lam"
VISCOSITY_SNAPSHOTS = (12, 42)  # peak inflow and diastole of the 80 snapshots (clipped to T)
VISCOSITY_SAMPLE = 200_000


def carreau(shear_rate: np.ndarray, mu0: float, mu_inf: float, lam: float, n: float) -> np.ndarray:
    """Carreau viscosity (Pa s) at shear rate (1/s)."""
    g = np.asarray(shear_rate, dtype=np.float64)
    return mu_inf + (mu0 - mu_inf) * (1.0 + (lam * g) ** 2) ** ((n - 1.0) / 2.0)


def shear_rate(grad: np.ndarray) -> np.ndarray:
    """sqrt(2 S:S) of velocity gradients (..., 3, 3), S the symmetric part."""
    s = 0.5 * (grad + np.swapaxes(grad, -1, -2))
    return np.sqrt(2.0 * np.einsum("...ij,...ij->...", s, s))


# --- the stage ---------------------------------------------------------------------------


@dataclass
class WssResult:
    case_id: str
    status: str  # computed or skipped
    seconds: float = 0.0
    warnings: int = 0


def _match_nodes(raw_pos: np.ndarray, pos: np.ndarray, orphan: np.ndarray) -> tuple:
    """(index into raw_pos per wall mesh node, -1 if none; check dict)."""
    if raw_pos.shape == pos.shape:
        d = np.linalg.norm(raw_pos - pos, axis=1)
        if d[~orphan].max(initial=0.0) <= MATCH_TOL_M:
            return np.arange(len(pos)), {"method": "same_order", "max_distance_m": float(d.max(initial=0.0))}
    from scipy.spatial import cKDTree

    d, idx = cKDTree(raw_pos).query(pos)
    ok = d <= MATCH_TOL_M
    check = {"method": "nearest_node", "max_distance_m": float(d[~orphan].max(initial=0.0)),
             "unmatched_nodes": int((~ok & ~orphan).sum()), "unmatched_orphans": int((~ok & orphan).sum()),
             "raw_nodes": int(len(raw_pos)), "mesh_nodes": int(len(pos))}
    if check["unmatched_nodes"]:
        raise raw.DataValidationError(
            f"{check['unmatched_nodes']} wall mesh node(s) have no wall_data.pt node within {MATCH_TOL_M} m "
            f"(largest distance {check['max_distance_m']:.3g} m): different meshes or frames")
    used = idx[ok]
    if len(np.unique(used)) != len(used):
        raise raw.DataValidationError("two wall mesh nodes match the same wall_data.pt node")
    return np.where(ok, idx, -1), check


def viscosity_check(blood_path: Path, snapshots=VISCOSITY_SNAPSHOTS, sample: int = VISCOSITY_SAMPLE,
                    seed: int = 0) -> Dict:
    """Compare the solver's viscosity with ``CARREAU_BLOOD`` at the solver's shear rate, and fit the law."""
    data = raw.load_blood_data(blood_path)
    missing = [f for f in GRADIENT_FIELDS + (VISCOSITY_FIELD,) if f not in data]
    if missing:
        return {"skipped": f"blood_data.pt lacks {missing}"}
    T, N = raw.field_time_points(data, VISCOSITY_FIELD)
    rng = np.random.default_rng(seed)
    pts = np.sort(rng.choice(N, size=min(sample, N), replace=False))
    g_all, mu_all = [], []
    for t in sorted({min(t, T - 1) for t in snapshots}):
        grad = np.stack([raw.read_field(data, f, t, t + 1)[0, pts] for f in GRADIENT_FIELDS], -1).reshape(-1, 3, 3)
        g_all.append(shear_rate(grad.astype(np.float64)))
        mu_all.append(raw.read_field(data, VISCOSITY_FIELD, t, t + 1)[0, pts].astype(np.float64))
    g, mu = np.concatenate(g_all), np.concatenate(mu_all)
    ok = np.isfinite(g) & np.isfinite(mu) & (mu > 0)
    g, mu = g[ok], mu[ok]
    rel = carreau(g, **CARREAU_BLOOD) / mu - 1.0
    out = {
        "snapshots": sorted({min(t, T - 1) for t in snapshots}), "points": int(len(g)),
        "viscosity_pa_s": {"min": float(mu.min()), "median": float(np.median(mu)), "max": float(mu.max())},
        "shear_rate_per_s": {"p05": float(np.percentile(g, 5)), "median": float(np.median(g)),
                             "p95": float(np.percentile(g, 95))},
        "carreau_blood": {"params": CARREAU_BLOOD, "median_abs_rel_error": float(np.median(np.abs(rel))),
                          "p95_abs_rel_error": float(np.percentile(np.abs(rel), 95))},
        "newtonian_fraction_within_1pct_of_min": float(np.mean(mu <= 1.01 * mu.min())),
    }
    try:
        from scipy.optimize import least_squares

        x0 = np.log([CARREAU_BLOOD[k] for k in ("mu0", "mu_inf", "lam")] + [CARREAU_BLOOD["n"]])

        def resid(x):
            mu0, mu_inf, lam = np.exp(x[:3])
            return np.log(carreau(g, mu0, mu_inf, lam, x[3])) - np.log(mu)

        fit = least_squares(resid, x0, bounds=([-10, -10, -10, -2], [2, 0, 10, 1]))
        mu0, mu_inf, lam = np.exp(fit.x[:3])
        p = {"mu0": float(mu0), "mu_inf": float(mu_inf), "lam": float(lam), "n": float(fit.x[3])}
        rf = carreau(g, **p) / mu - 1.0
        out["fit"] = {"params": p, "median_abs_rel_error": float(np.median(np.abs(rf))),
                      "p95_abs_rel_error": float(np.percentile(np.abs(rf), 95))}
    except ImportError:
        out["fit"] = {"skipped": "scipy not installed"}
    return out


def wss_case(case_dir: Path, raw_case: Path, *, overwrite: bool = False, check_viscosity: bool = True) -> WssResult:
    """Copy the solver's WSS of one case into wall/wss.npy (wall mesh node order), with checks."""
    from .processed import ProcessedCase

    case_dir, raw_case = Path(case_dir), Path(raw_case)
    cid = case_dir.name
    if not layout.has_geometry(case_dir):
        raise FileNotFoundError(f"{case_dir} has no geometry features; run `aneug features {cid}` first")
    if layout.has_wss(case_dir) and not overwrite:
        return WssResult(cid, "skipped")
    src = raw_case / layout.WALL_DATA_FILE
    if not src.is_file():
        raise FileNotFoundError(f"{src} not found (purged from scratch?)")
    t0 = time.time()
    case = ProcessedCase(case_dir)
    data = raw.torch_load(src)
    if not isinstance(data, Mapping):
        raise raw.DataValidationError(f"{src}: expected a dict of tensors, got {type(data).__name__}")
    T, M_raw = raw.field_time_points(data, WSS_FIELDS[0])
    if T != case.num_snapshots:
        raise raw.DataValidationError(f"wall_data.pt has {T} snapshots, the solution {case.num_snapshots}")
    for f in WSS_FIELDS + layout.COORDINATE_FIELDS:
        if raw.field_time_points(data, f) != (T, M_raw):
            raise raw.DataValidationError(f"{f} has shape {tuple(data[f].shape)}, not ({T}, {M_raw}, 1)")

    mesh = case.wall_mesh()
    pos = np.asarray(mesh["pos"], dtype=np.float64)
    orphan = np.asarray(mesh["orphan_mask"], dtype=bool)
    normals = np.asarray(mesh["fluid_vertex_normals"], dtype=np.float64)
    c0 = np.stack([raw.read_field(data, f, 0, 1)[0] for f in layout.COORDINATE_FIELDS], 1).astype(np.float64)
    c1 = np.stack([raw.read_field(data, f, T - 1, T)[0] for f in layout.COORDINATE_FIELDS], 1).astype(np.float64)
    order, match = _match_nodes(c0, pos, orphan)
    have = order >= 0
    checks: Dict = {"node_match": match, "coordinates_static_max_change_m": float(np.abs(c1 - c0).max())}
    warnings = []

    wss = np.full((T, len(pos), 3), np.nan, dtype=np.float32)
    mag_err, normal_frac, mean_mag = [], [], np.zeros(T)
    for a in range(0, T, 8):
        b = min(a + 8, T)
        block = np.stack([raw.read_field(data, f, a, b) for f in WSS_FIELDS], -1)  # (b - a, M_raw, 3)
        wss[a:b, have] = block[:, order[have]]
        if MAGNITUDE_FIELD in data:
            m = raw.read_field(data, MAGNITUDE_FIELD, a, b)
            mag_err.append(np.abs(np.linalg.norm(block, axis=-1) - m) / np.maximum(m, 1e-6))
        w = wss[a:b, have & ~orphan].astype(np.float64)
        wn = np.abs(np.einsum("tmc,mc->tm", w, normals[have & ~orphan]))
        normal_frac.append(wn / np.maximum(np.linalg.norm(w, axis=-1), 1e-12))
        mean_mag[a:b] = np.linalg.norm(w, axis=-1).mean(axis=1)
    if not np.isfinite(wss[:, have]).all():
        raise raw.DataValidationError("non-finite wall shear stress")
    if mag_err:
        e = np.concatenate(mag_err, axis=0)
        checks["magnitude_vs_wall_shear_rel"] = {"p99": float(np.percentile(e, 99)), "max": float(e.max())}
        if np.percentile(e, 99) > 1e-3:
            warnings.append("the vector's length differs from wall_shear by more than 0.1% at 1% of the nodes")
    nf = np.concatenate(normal_frac, axis=0)
    checks["normal_component_fraction"] = {"median": float(np.median(nf)), "p95": float(np.percentile(nf, 95))}
    if np.median(nf) > 0.05:
        warnings.append("the WSS vectors are not tangential to the wall mesh (median normal part > 5%)")
    if checks["coordinates_static_max_change_m"] > MATCH_TOL_M:
        warnings.append("the wall_data.pt coordinates change between snapshots")
    if check_viscosity:
        blood = raw_case / layout.BLOOD_FILE
        checks["viscosity"] = viscosity_check(blood) if blood.is_file() else {"skipped": "no blood_data.pt"}

    wall_dir = case_dir / layout.WALL_SUBDIR
    marker = wall_dir / layout.WSS_METADATA_FILE
    if marker.exists():
        marker.unlink()
    path = wall_dir / layout.WSS_FILE
    tmp = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex[:8]}")
    with open(tmp, "wb") as f:
        np.save(f, wss)
    os.replace(tmp, path)
    mags = np.linalg.norm(wss[:, have & ~orphan].astype(np.float64), axis=-1)
    meta = {
        "wss_version": layout.WSS_VERSION,
        "case_id": cid,
        "num_snapshots": int(T),
        "num_wall_nodes": int(len(pos)),
        "nodes_without_wss": int((~have).sum()),
        "units": "Pa",
        "source": f"{layout.WALL_DATA_FILE}: {', '.join(WSS_FIELDS)}",
        "peak_snapshot": int(np.argmax(mean_mag)),
        "magnitude_pa": {"mean": float(mags.mean()), "p99": float(np.percentile(mags, 99)), "max": float(mags.max()),
                         "time_mean_of_spatial_mean": [float(x) for x in mean_mag]},
        "checks": checks,
        "warnings": warnings,
        "provenance": provenance(),
    }
    tmp = marker.with_name(f".{marker.name}.tmp-{uuid.uuid4().hex[:8]}")
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    os.replace(tmp, marker)
    for w in warnings:
        log.warning("%s: %s", cid, w)
    return WssResult(cid, "computed", time.time() - t0, len(warnings))


def failure_path(out_root: Path, case_id: str) -> Path:
    return Path(out_root) / layout.FAILURES_SUBDIR / "wss" / f"{case_id}.json"


def record_failure(out_root: Path, case_id: str, exc: BaseException) -> Path:
    import traceback

    path = failure_path(out_root, case_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "case_id": case_id, "stage": "wss", "error_type": type(exc).__name__, "error": str(exc),
        "traceback": traceback.format_exception(type(exc), exc, exc.__traceback__), "provenance": provenance(),
    }, indent=2) + "\n")
    return path


def clear_failure(out_root: Path, case_id: str) -> None:
    path = failure_path(out_root, case_id)
    if path.exists():
        path.unlink()


def summarize(out_root: Path, case_ids) -> Optional[Dict]:
    """Pooled checks over cases that have the stage: for the log of ``aneug wss``."""
    rows = []
    for cid in case_ids:
        p = Path(out_root) / cid / layout.WALL_SUBDIR / layout.WSS_METADATA_FILE
        if p.is_file():
            rows.append(json.loads(p.read_text()))
    if not rows:
        return None
    visc = [r["checks"].get("viscosity", {}) for r in rows]
    carr = [v["carreau_blood"]["median_abs_rel_error"] for v in visc if "carreau_blood" in v]
    return {
        "cases": len(rows),
        "with_warnings": sum(bool(r["warnings"]) for r in rows),
        "match_methods": sorted({r["checks"]["node_match"]["method"] for r in rows}),
        "max_match_distance_m": max(r["checks"]["node_match"]["max_distance_m"] for r in rows),
        "normal_fraction_median": float(np.median([r["checks"]["normal_component_fraction"]["median"] for r in rows])),
        "carreau_median_abs_rel_error": float(np.median(carr)) if carr else None,
        "mean_wss_pa": float(np.mean([r["magnitude_pa"]["mean"] for r in rows])),
    }
