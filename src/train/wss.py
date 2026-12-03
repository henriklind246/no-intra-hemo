"""Wall shear stress of trained checkpoints, against the solver's (``python -m src.train wss``).

The operators are trained on velocity and pressure only; WSS is never
supervised. Here it is derived from the predicted velocity and compared
with the solver's WSS (``aneug wss``, wall/wss.npy), with the metrics of
the WSS surrogates published on AneuG-Flow, so the numbers can be put next
to theirs.

WSS from a velocity field. At every wall mesh node x_w (fluid-facing unit
normal n, local tangents t1, t2), the ``K`` nearest volume points are fitted
by weighted least squares with a profile that is zero on the wall (no-slip)::

    u(x) ~ eta (a + b eta + c1 xi1 + c2 xi2) + d1 xi1 + d2 xi2 + quadratic in xi,
    eta = (x - x_w).n,  xi = (x - x_w).t   (scaled by the stencil radius)

a = du/dn at the wall. The xi terms let the zero-velocity surface curve
away from the tangent plane (on a wall of curvature k the velocity is
about a (eta - k xi^2 / 2); without them the WSS of Poiseuille flow in a
tube comes out 9% low) and absorb a slightly misplaced wall. Points behind the wall are left out and the weights are
Gaussian in distance. The fit is linear in u, so du/dn at every node is a
fixed weighted sum over its stencil, built once per case. Then, with
g = du/dn, the shear rate at the wall is sqrt(|g|^2 + (g.n)^2) and

    WSS = mu(shear rate) (g - (g.n) n),

with the blood viscosity law of the CFD (Carreau, ``src.data.wss``;
``--newtonian MU`` for a constant). The sign convention of the solver
(force of the fluid on the wall, along the near-wall flow) is checked per
case against the CFD velocity's WSS and recorded.

Three comparisons per case:

    model vs solver        what a WSS surrogate paper reports
    cfd velocity vs solver the floor: the same stencil on the CFD's own velocity.
                           What the model cannot beat with this post-processing
    model vs cfd velocity  the model's own error, with the post-processing
                           error cancelled

Metrics, over the wall nodes (non-orphan, with a valid stencil), for all
nodes and for the sac (node type 1); w the WSS vector field, e the error:

    rel_l2            ||e(t)|| / ||w(t)||  (Frobenius over nodes and components),
                      per snapshot, then averaged over snapshots: rL2 of RHSIA
                      (arXiv 2601.19876, Eq. 6)
    rel_l2_peak       RMS_nodes |e(t)| / max over snapshots and nodes |w|. RHSIA's
                      "max-based" rL2* (Eq. 7) normalizes by a per-case maximum;
                      their rL2 / rL2* ratios (about 10 for WSS, 3.5 for TAWSS, 13
                      for OSI) fit a node-wise peak, so this is the closest reading
    rel_l2_cyclemax   ||e(t)|| / max_t ||w(t)||, Eq. 7 read literally
    magnitude_rel_l2  || |p| - |w| || / || |w| ||, WSS magnitude only

and the cycle quantities from the evaluated snapshots (evenly spaced over
the cycle): TAWSS = mean_t |w|, OSI = (1 - |mean_t w| / mean_t |w|) / 2,
RRT = 1 / ((1 - 2 OSI) TAWSS), each with rel_l2 and rel_l2_peak over the
nodes. Per case the snapshot metrics are averaged over snapshots; the
summary gives the mean and median over cases.

Outputs in ``--out`` (default analysis/wss_<part>_<runs>): snapshots.csv
(case, snapshot, comparison, region), cases.csv (case, comparison,
region, quantity), stencils.csv, summary.json. All are rewritten after
every case (``complete`` in summary.json says whether every case was
done), so a job stopped at its time limit keeps what it finished.

Cost: almost all of it is predicting full fields. Every 4th snapshot (20
per cycle, the default) of the 63 validation cases is 1260 fields for one
run, about 15 minutes on an A100, so one run per job fits the 30-minute
evaluation job; the cycle quantities from 20 evenly spaced snapshots are
computed the same way for the model, the floor and the solver.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..data.processed import ProcessedCase
from ..data.provenance import provenance
from ..data.splits import Split
from ..data.wss import CARREAU_BLOOD, carreau
from .config import TrainConfig

log = logging.getLogger("aneug.train")

DEFAULT_K = 32
MIN_POINTS = 8           # stencil points in front of the wall
MIN_OFF_WALL = 3         # of them at least this far off the wall (eta > OFF_WALL in stencil radii)
OFF_WALL = 0.05
BEHIND = 0.05            # points with eta < -BEHIND stencil radii are behind the wall: left out
MAX_COND = 1e4         # of the weighted (eta, eta^2) columns
RCOND = 1e-8           # relative cutoff of the stencil's pseudo-inverse
SAC_NODE_TYPE = 1
METRICS = ("rel_l2", "rel_l2_peak", "rel_l2_cyclemax", "magnitude_rel_l2")
CYCLE_QUANTITIES = ("tawss", "osi", "rrt")
SOLVER, CFD = "solver", "cfd_velocity"
# Published WSS results on AneuG-Flow, for the log and summary.json (percent).
LITERATURE = {
    "RHSIA (arXiv 2601.19876), transient WSS on the wall, 9:1 split": {
        "Graph transformer T1* (520 train + steady aug.)": {"rel_l2": 26.98, "rel_l2_peak": 2.84},
        "Graph transformer T1 (520 train)": {"rel_l2": 32.51, "rel_l2_peak": 3.45},
        "Graph U-Net U1 (520 train)": {"rel_l2": 36.88, "rel_l2_peak": 4.05},
        "LaB-VATr V1 (720 train)": {"rel_l2": 32.13, "rel_l2_peak": 3.87},
        "LaB-GATr G1 (720 train)": {"rel_l2": 38.44, "rel_l2_peak": 4.79},
        "T1* TAWSS": {"rel_l2": 13.54, "rel_l2_peak": 3.81},
        "T1* OSI": {"rel_l2": 68.35, "rel_l2_peak": 5.34},
        "T1* RRT": {"rel_l2": 17.31, "rel_l2_peak": 2.62},
    },
}


# --- viscosity -------------------------------------------------------------------------


def viscosity_law(newtonian: Optional[float] = None, params: Optional[dict] = None) -> Callable:
    if newtonian is not None:
        return lambda g: np.full_like(np.asarray(g, dtype=np.float64), float(newtonian))
    p = dict(CARREAU_BLOOD, **(params or {}))
    return lambda g: carreau(g, **p)


# --- the wall stencil --------------------------------------------------------------------


@dataclass
class WallStencil:
    points: np.ndarray   # (P,) the volume point indices used, sorted
    local: np.ndarray    # (M, K) index into ``points`` per wall node
    weights: np.ndarray  # (M, K) du/dn at the wall node = sum_k weights u_k (1/m)
    valid: np.ndarray    # (M,) bool
    normals: np.ndarray  # (M, 3) unit, into the fluid
    info: dict

    def gradient(self, u: np.ndarray) -> np.ndarray:
        """du/dn at the wall nodes (M, 3) from the velocity (P, 3) at ``points``."""
        return np.einsum("mk,mkc->mc", self.weights, np.asarray(u, dtype=np.float64)[self.local])


def _frame(n: np.ndarray):
    a = np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    return t1, np.cross(n, t1)


def build_stencil(points: np.ndarray, wall_pos: np.ndarray, normals: np.ndarray, use: np.ndarray,
                  k: int = DEFAULT_K) -> WallStencil:
    """Least-squares wall-gradient stencil of every wall node (see the module docstring)."""
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=np.float64)
    x = np.asarray(wall_pos, dtype=np.float64)
    n = np.asarray(normals, dtype=np.float64)
    nn = np.linalg.norm(n, axis=1, keepdims=True)
    has_normal = np.isfinite(nn[:, 0]) & (nn[:, 0] > 0)
    # Nodes without a normal (orphans) get a placeholder and are marked invalid below.
    n = np.where(has_normal[:, None], n / np.where(has_normal[:, None], nn, 1.0), [[0.0, 0.0, 1.0]])
    k = min(k, len(points))
    d, idx = cKDTree(points).query(x, k=k)
    d, idx = d.reshape(len(x), k), idx.reshape(len(x), k)
    h = np.median(d, axis=1)
    h = np.where(h > 0, h, 1.0)
    r = (points[idx] - x[:, None, :]) / h[:, None, None]
    t1, t2 = _frame(n)
    eta = np.einsum("mkc,mc->mk", r, n)
    x1, x2 = np.einsum("mkc,mc->mk", r, t1), np.einsum("mkc,mc->mk", r, t2)
    front = eta >= -BEHIND
    w = np.exp(-((d / h[:, None]) ** 2)) * front
    B = np.stack([eta, eta**2, eta * x1, eta * x2, x1, x2, x1**2, x1 * x2, x2**2], -1) * np.sqrt(w)[..., None]
    # Terms the stencil cannot see (e.g. xi1 xi2 on a structured grid) are dropped by the truncated
    # pseudo-inverse; the wall-normal profile (eta, eta^2) itself must be well determined.
    s = np.linalg.svd(B[..., :2], compute_uv=False)
    cond = s[:, 0] / np.maximum(s[:, -1], 1e-300)
    weights = np.linalg.pinv(B, rcond=RCOND)[:, 0, :] * np.sqrt(w) / h[:, None]
    valid = (np.asarray(use, dtype=bool) & (front.sum(1) >= MIN_POINTS)
             & ((front & (eta > OFF_WALL)).sum(1) >= MIN_OFF_WALL) & (cond < MAX_COND)
             & np.isfinite(weights).all(1) & has_normal)
    weights[~valid] = 0.0
    pts, local = np.unique(idx, return_inverse=True)
    info = {"k": int(k), "nodes": int(len(x)), "valid_nodes": int(valid.sum()),
            "excluded_nodes": int((~np.asarray(use, dtype=bool)).sum()),
            "invalid_stencils": int((np.asarray(use, dtype=bool) & ~valid).sum()),
            "median_radius_m": float(np.median(h)), "median_points_in_front": float(np.median(front.sum(1))),
            "stencil_points": int(len(pts))}
    return WallStencil(pts, local.reshape(idx.shape), weights, valid, n, info)


def wss_from_gradient(g: np.ndarray, normals: np.ndarray, viscosity: Callable) -> np.ndarray:
    """WSS (M, 3) in Pa from du/dn (M, 3) at the wall: mu(shear rate) times the tangential part."""
    gn = np.einsum("mc,mc->m", g, normals)
    gt = g - gn[:, None] * normals
    rate = np.sqrt(np.einsum("mc,mc->m", g, g) + gn**2)
    return viscosity(rate)[:, None] * gt


# --- metrics -------------------------------------------------------------------------------


def snapshot_metrics(pred: np.ndarray, true: np.ndarray, peak: float, cycle_norm: float) -> Dict[str, float]:
    """pred, true (M, 3) over the nodes of a region at one snapshot."""
    e = pred - true
    e2, t2 = float((e**2).sum()), float((true**2).sum())
    mp, mt = np.linalg.norm(pred, axis=1), np.linalg.norm(true, axis=1)
    return {
        "rel_l2": np.sqrt(e2 / t2) if t2 > 0 else np.nan,
        "rel_l2_peak": np.sqrt(e2 / len(e)) / peak if peak > 0 else np.nan,
        "rel_l2_cyclemax": np.sqrt(e2) / cycle_norm if cycle_norm > 0 else np.nan,
        "magnitude_rel_l2": float(np.linalg.norm(mp - mt) / np.linalg.norm(mt)) if mt.any() else np.nan,
    }


def cycle_quantities(w: np.ndarray) -> Dict[str, np.ndarray]:
    """TAWSS, OSI, RRT per node from WSS (S, M, 3) at evenly spaced snapshots over one cycle."""
    mag = np.linalg.norm(w, axis=-1)
    tawss = mag.mean(axis=0)
    mean_vec = np.linalg.norm(w.mean(axis=0), axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        osi = 0.5 * (1.0 - mean_vec / tawss)
        rrt = 1.0 / ((1.0 - 2.0 * osi) * tawss)
    return {"tawss": tawss, "osi": osi, "rrt": rrt}


def scalar_metrics(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    ok = np.isfinite(pred) & np.isfinite(true)
    p, t = pred[ok], true[ok]
    if not len(t):
        return {"rel_l2": np.nan, "rel_l2_peak": np.nan, "nodes": 0}
    e = p - t
    tn = np.linalg.norm(t)
    return {"rel_l2": float(np.linalg.norm(e) / tn) if tn > 0 else np.nan,
            "rel_l2_peak": float(np.sqrt(np.mean(e**2)) / np.abs(t).max()) if np.abs(t).max() > 0 else np.nan,
            "nodes": int(len(t))}


def case_rows(cid: str, comparison: str, pred: np.ndarray, true: np.ndarray, regions: Dict[str, np.ndarray],
              snaps: Sequence[int]) -> tuple:
    """Rows of snapshots.csv and cases.csv for one comparison: pred, true (S, M, 3) at the snapshots."""
    snap_rows, rows = [], []
    for region, m in regions.items():
        if not m.any():
            continue
        p, t = pred[:, m], true[:, m]
        peak = float(np.linalg.norm(t, axis=-1).max())
        cyc = float(np.sqrt((t**2).sum(axis=(1, 2))).max())
        per = []
        for i, s in enumerate(snaps):
            r = snapshot_metrics(p[i], t[i], peak, cyc)
            per.append(r)
            snap_rows.append({"case_id": cid, "comparison": comparison, "region": region, "snapshot": int(s), **r})
        rows.append({"case_id": cid, "comparison": comparison, "region": region, "quantity": "wss",
                     "nodes": int(m.sum()), **{k: float(np.nanmean([r[k] for r in per])) for k in METRICS}})
        cp, ct = cycle_quantities(p), cycle_quantities(t)
        for q in CYCLE_QUANTITIES:
            rows.append({"case_id": cid, "comparison": comparison, "region": region, "quantity": q,
                         **scalar_metrics(cp[q], ct[q])})
    return snap_rows, rows


def summarize(rows: List[dict]) -> List[dict]:
    """Mean and median over cases of every metric, per comparison, region and quantity."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["comparison"], r["region"], r["quantity"])].append(r)
    out = []
    for (comp, region, q), rs in sorted(groups.items()):
        row = {"comparison": comp, "region": region, "quantity": q, "cases": len(rs)}
        for k in METRICS:
            v = np.array([r.get(k, np.nan) for r in rs], dtype=np.float64)
            if np.isfinite(v).any():
                row[f"{k}_mean"] = float(np.nanmean(v))
                row[f"{k}_median"] = float(np.nanmedian(v))
        out.append(row)
    return out


def _write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# --- the command ------------------------------------------------------------------------


def evaluate_wss(run_dirs: Sequence[Path], out_dir: Path, *, part: str = "val", checkpoint: str = "best",
                 snapshot_stride: int = 4, cases: Optional[Sequence[str]] = None, max_cases: Optional[int] = None,
                 k: int = DEFAULT_K, newtonian: Optional[float] = None, floor_only: bool = False,
                 device: str = "auto", num_workers: int = 4, chunk: Optional[int] = None,
                 data_root: Optional[str] = None, pair_source: Optional[int] = None) -> dict:
    """WSS of each run's predicted velocity against the solver's and the CFD velocity's (see the module
    docstring); writes snapshots.csv, cases.csv, stencils.csv and summary.json to ``out_dir``. Pair runs
    predict every snapshot from the CFD field at ``pair_source`` (default: the run's first validation
    source), and that snapshot is the given CFD field."""
    run_dirs = [Path(r) for r in run_dirs]
    if not run_dirs:
        raise ValueError("give at least one run directory")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg0 = TrainConfig.load(run_dirs[0] / "config.json")
    root = Path(data_root or cfg0.data_root)
    split = Split.load(run_dirs[0] / "split.json")
    ids = list(cases) if cases else split.ids(part)
    if max_cases:
        ids = ids[:max_cases]
    if not ids:
        raise ValueError(f"no cases in part {part!r}")
    missing = [c for c in ids if not (root / c).is_dir() or not ProcessedCase(root / c).has_wss]
    if missing:
        raise FileNotFoundError(f"{len(missing)} case(s) have no solver WSS, e.g. {missing[:3]}: run "
                                "`aneug wss` (scripts/msi/submit_wss.sh) while the raw data exists")
    viscosity = viscosity_law(newtonian)
    runs = []
    if not floor_only:
        from .analysis import _Run
        from .trainer import resolve_device

        dev = resolve_device(device)
        runs = [_Run(r, checkpoint, dev, pair_source) for r in run_dirs]
        if len({r.name for r in runs}) != len(runs):
            raise ValueError("two runs have the same directory name")
    T = ProcessedCase(root / ids[0]).num_snapshots
    if T % snapshot_stride:
        raise ValueError(f"snapshot_stride must divide the {T} snapshots (even sampling over the cycle)")
    snaps = list(range(0, T, snapshot_stride))
    summary = {"runs": [str(r) for r in run_dirs], "part": part, "checkpoint": checkpoint,
               "snapshot_stride": snapshot_stride, "snapshots": len(snaps), "stencil_k": k,
               "viscosity": {"newtonian_pa_s": newtonian} if newtonian is not None else {"carreau": CARREAU_BLOOD},
               "steps": {r.name: r.step for r in runs}, "literature_percent": LITERATURE,
               "pair_sources": {r.name: r.pair_source for r in runs if r.pair},
               "provenance": provenance()}
    t0 = time.time()
    snap_rows, rows, case_info = [], [], []
    for n_case, cid in enumerate(ids, 1):
        tc = time.time()
        case = ProcessedCase(root / cid)
        mesh = case.wall_mesh()
        orphan = np.asarray(mesh["orphan_mask"], dtype=bool)
        true = np.asarray(case.wss[snaps], dtype=np.float64)  # (S, M, 3)
        use = ~orphan & np.isfinite(true).all(axis=(0, 2))
        st = build_stencil(np.asarray(case.coordinates), mesh["pos"], mesh["fluid_vertex_normals"], use, k=k)
        regions = {"all": st.valid, "sac": st.valid & (np.asarray(mesh["node_type"]) == SAC_NODE_TYPE)}

        def to_wss(u_points):  # (S, P, 3) -> (S, M, 3)
            return np.stack([wss_from_gradient(st.gradient(u), st.normals, viscosity) for u in u_points])

        u_cfd = np.stack([np.asarray(case.solution[t, st.points, :3], dtype=np.float64) for t in snaps])
        floor = to_wss(u_cfd)
        v = st.valid
        dot = float((floor[:, v] * true[:, v]).sum())
        cos = dot / max(float(np.linalg.norm(floor[:, v]) * np.linalg.norm(true[:, v])), 1e-300)
        sign = -1.0 if cos < 0 else 1.0
        floor *= sign
        if abs(cos) < 0.5:
            log.warning("%s: the CFD velocity's WSS and the solver's agree poorly in direction (cosine %.2f)",
                        cid, cos)
        info = {"case_id": cid, "sign": sign, "cosine_cfd_velocity_vs_solver": cos, **st.info}
        case_info.append(info)
        s_rows, c_rows = case_rows(cid, f"{CFD} vs {SOLVER}", floor, true, regions, snaps)
        snap_rows += s_rows
        rows += c_rows
        for run in runs:
            pred = run.predict(root, cid, snaps, dev, chunk=chunk or run.cfg.eval_chunk, num_workers=num_workers)
            model = sign * to_wss(pred[:, st.points, :3].astype(np.float64))
            del pred
            for ref_name, ref in ((SOLVER, true), (CFD, floor)):
                s_rows, c_rows = case_rows(cid, f"{run.name} vs {ref_name}", model, ref, regions, snaps)
                snap_rows += s_rows
                rows += c_rows
        _write_csv(out_dir / "snapshots.csv", snap_rows)
        _write_csv(out_dir / "cases.csv", rows)
        _write_csv(out_dir / "stencils.csv", case_info)
        got = {r["comparison"]: r for r in rows if r["case_id"] == cid and r["region"] == "all"
               and r["quantity"] == "wss"}
        eta = (time.time() - t0) / n_case * (len(ids) - n_case)
        log.info("[%d/%d] %s: WSS rel L2 (rel L2 peak) %s; %d/%d nodes; cosine %.2f; %.0f s (about %.0f min left)",
                 n_case, len(ids), cid,
                 "; ".join(f"{c} {r['rel_l2']:.3f} ({r['rel_l2_peak']:.4f})" for c, r in got.items()),
                 st.info["valid_nodes"], st.info["nodes"], cos, time.time() - tc, eta / 60)
        # After every case, so a job stopped at its time limit still has a summary of the cases it finished.
        _update_summary(summary, rows, case_info, len(ids), time.time() - t0)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log_summary(summary)
    return summary


def _update_summary(summary: dict, rows: List[dict], case_info: List[dict], total: int, seconds: float) -> None:
    summary.update({
        "cases": len(case_info), "cases_requested": total, "complete": len(case_info) == total, "seconds": seconds,
        "results": summarize(rows),
        "stencils": {"valid_node_fraction_median": float(np.median([i["valid_nodes"] / i["nodes"] for i in case_info])),
                     "sign_flipped_cases": int(sum(i["sign"] < 0 for i in case_info)),
                     "cosine_median": float(np.median([abs(i["cosine_cfd_velocity_vs_solver"]) for i in case_info]))},
    })


def log_summary(s: dict) -> None:
    st = s["stencils"]
    log.info("stencils: median %.1f%% of the wall nodes valid; solver sign convention flipped in %d case(s); "
             "median |cosine| CFD velocity WSS vs solver %.3f", 100 * st["valid_node_fraction_median"],
             st["sign_flipped_cases"], st["cosine_median"])
    for r in s["results"]:
        if r["region"] == "all":
            log.info("%-34s %-5s rel L2 %6.2f%% (median %6.2f%%), rel L2 peak %5.2f%%%s", r["comparison"],
                     r["quantity"], 100 * r.get("rel_l2_mean", np.nan), 100 * r.get("rel_l2_median", np.nan),
                     100 * r.get("rel_l2_peak_mean", np.nan),
                     f", magnitude rel L2 {100 * r['magnitude_rel_l2_mean']:.2f}%" if "magnitude_rel_l2_mean" in r
                     else "")
    for paper, models in s["literature_percent"].items():
        log.info("literature, %s:", paper)
        for m, v in models.items():
            log.info("    %-45s rel L2 %6.2f%%, rel L2* %5.2f%%", m, v["rel_l2"], v["rel_l2_peak"])
