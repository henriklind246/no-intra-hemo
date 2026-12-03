"""Diagnostics of trained checkpoints on whole validation cases (``python -m src.train analyze``).

For one or two runs (e.g. a baseline and a variant) and a set of validation
cases, every case is predicted at evenly spaced snapshots over the whole
cycle, and the error is taken apart in the ways that point to different
fixes:

1. Frequency (``frequency.csv``). The error over the cycle split into its
   temporal Fourier components: the time-mean field (k = 0) and harmonics
   k = 1, 2, ... (Parseval, so the shares add up to 1). Mostly k = 0: the
   model gets the geometry -> flow structure wrong. Mostly k >= 1: the
   evolution over the cycle is the weak spot. Also the CFD's own harmonic
   content from all snapshots (``harmonics.csv``: the share of the flow's
   energy in the mean and the first k harmonics, of all of it and of its
   time-varying part), and two reference errors from the CFD alone: the
   true time-mean field used as the prediction at every phase, and the
   previous snapshot used as the prediction (how much the flow changes
   from one snapshot to the next).
2. Region (``regions.csv``). Error by wall distance, by local diameter (with
   the directional features) and sac vs. vessel: relative L2 within each
   bin and the bin's share of the points and of the error.
3. Smoothness (``smoothness.csv``). At peak inflow and in diastole, velocity
   gradients of the truth and the predictions from the same least-squares
   operator on the same neighbour graph: the predicted / true RMS
   vorticity and velocity-gradient magnitude (below 1: smoother than the
   CFD) and the vorticity error, by region.
4. Geometry (``descriptors.csv``, ``descriptor_correlations.json``). For
   every training and validation case, descriptors read from the stage
   metadata (no field data): sac size (largest local diameter), inlet and
   outlet diameters, sac / inlet size ratio, sac share of the wall, inlet
   direction's angle from the training mean, flow split; the distance of
   each case to its nearest training case in those descriptors
   (standardized); and Spearman correlations of each with the runs'
   per-case validation errors (from their eval_val_best.csv).
5. Slices (``slices/<case>.npz``). Speed and error on the plane through the
   sac, the inlet and outlet 3, at peak inflow and for the time mean, for
   the CFD and each run. ``plot-analysis`` draws them (needs matplotlib).

Cases: ``--cases``, or by default ``--num-cases`` spread over the first
run's validation sac error (from its eval_val_best.csv), always including
the hardest, and with two runs also the cases where they differ most.
Everything is in physical units (m/s, Pa, mm); pressure is centered per
snapshot. Points are weighted equally, as in the other metrics.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..data.dataset import FullField
from ..data.normalize import Normalization
from ..data.processed import ProcessedCase
from ..data.provenance import provenance
from ..data.splits import Split
from ..models import build_model
from .config import TrainConfig

log = logging.getLogger("aneug.train")

WALL_BINS_MM = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, math.inf)
DIAMETER_BINS_MM = (0.0, 1.5, 2.0, 2.5, 3.5, 5.0, math.inf)
FREQUENCY_GROUPS = ((0, 0, "mean"), (1, 1, "h1"), (2, 2, "h2"), (3, 3, "h3"), (4, 8, "h4-8"), (9, 10**9, "h9+"))
HARMONICS_KEPT = (0, 1, 2, 4, 8, 16)
SMOOTH_SNAPSHOTS = (12, 42)  # peak inflow and diastole (of 80)
SLICE_SNAPSHOT = 12
SLICE_PIXELS = 400
DESCRIPTORS = ("sac_diameter_mm", "inlet_diameter_mm", "size_ratio", "outlet3_diameter_mm", "outlet4_diameter_mm",
               "sac_wall_fraction", "inlet_angle_deg", "flow_split_outlet3")


# --- small helpers -------------------------------------------------------------------


def _write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _ratio(a: float, b: float) -> float:
    return float(a / b) if b > 0 else float("nan")


def _sqrt_ratio(a: float, b: float) -> float:
    return float(np.sqrt(a / b)) if b > 0 else float("nan")


def _case_errors(run_dir: Path, part: str = "val") -> Dict[str, Dict[str, float]]:
    """Per-case means over snapshots of a run's eval_<part>_best.csv (empty if it does not exist)."""
    path = Path(run_dir) / f"eval_{part}_best.csv"
    if not path.is_file():
        return {}
    acc = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(path)):
        for k in ("velocity_rel_l2", "sac_velocity_rel_l2", "pressure_centered_rel_l2", "score"):
            if k in r and r[k] not in ("", "nan"):
                acc[r["case_id"]][k].append(float(r[k]))
    return {c: {k: float(np.mean(v)) for k, v in d.items()} for c, d in acc.items()}


def select_cases(run_dirs: Sequence[Path], num: int) -> Dict[str, str]:
    """Validation cases to analyse, with the reason each was picked."""
    first = _case_errors(run_dirs[0])
    if not first:
        raise FileNotFoundError(f"{run_dirs[0]}/eval_val_best.csv not found: run `evaluate {run_dirs[0]} --part val` "
                                "first, or pass --cases")
    key = "sac_velocity_rel_l2" if all("sac_velocity_rel_l2" in v for v in first.values()) else "velocity_rel_l2"
    ranked = sorted(first, key=lambda c: -first[c][key])
    picked: Dict[str, str] = {}
    for c in ranked[:3]:
        picked[c] = f"hardest ({key} {first[c][key]:.3f})"
    if len(run_dirs) > 1:
        second = _case_errors(run_dirs[1])
        common = [c for c in ranked if c in second and key in second[c]]
        for c in sorted(common, key=lambda c: -abs(second[c][key] - first[c][key]))[:3]:
            picked.setdefault(c, f"largest change between runs ({first[c][key]:.3f} -> {second[c][key]:.3f})")
    rest = num - len(picked)
    if rest > 0:
        for i in np.linspace(0, len(ranked) - 1, rest + 2)[1:-1].round().astype(int):
            picked.setdefault(ranked[i], f"spread (rank {i + 1} of {len(ranked)} by {key})")
    return picked


# --- predictions -----------------------------------------------------------------------


class _Run:
    def __init__(self, run_dir: Path, checkpoint: str, device: torch.device, pair_source: Optional[int] = None):
        from ..models import is_pair_model
        from .trainer import load_checkpoint

        self.dir = Path(run_dir)
        self.name = self.dir.name
        self.cfg = TrainConfig.load(self.dir / "config.json")
        self.split = Split.load(self.dir / "split.json")
        self.norm = Normalization.load(self.dir / "normalization.json")
        ckpt = load_checkpoint(self.dir / f"{checkpoint}.pt", device)
        self.model = build_model(ckpt["model_name"], **ckpt["model_config"]).to(device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.step = int(ckpt["step"])
        # Pair runs predict every snapshot from the CFD field at one source snapshot.
        self.pair = is_pair_model(ckpt["model_name"])
        self.pair_source = None
        if self.pair:
            self.pair_source = self.cfg.eval_sources()[0] if pair_source is None else int(pair_source)
            log.info("%s is a pair run: every snapshot is predicted from the CFD field at snapshot %d, which is "
                     "itself given, not predicted", self.name, self.pair_source)

    def part_of(self, cid: str) -> str:
        for part in ("val", "test", "train"):
            if cid in self.split.ids(part):
                return part
        raise ValueError(f"{cid} is not in the split of {self.dir}")

    @torch.no_grad()
    def predict(self, root: Path, cid: str, snapshots: Sequence[int], device: torch.device, *, chunk: int,
                num_workers: int) -> np.ndarray:
        """(len(snapshots), N, 4) physical predictions: velocity in m/s, gauge pressure in Pa."""
        from .trainer import _fields, _predict

        if self.pair:
            return self._predict_pairs(root, cid, snapshots, device, chunk=chunk, num_workers=num_workers)

        ds = FullField(self.split, self.part_of(cid), root, self.norm, chunk=chunk, cases=[cid],
                       snapshots=list(snapshots))
        out = None
        index = {t: i for i, t in enumerate(snapshots)}
        for field in _fields(ds, device, num_workers):
            preds = _predict(self.model, field, device, self.cfg.amp)
            full = torch.cat([p[0, 0] for p in preds], dim=0).cpu().numpy()
            if out is None:
                out = np.empty((len(snapshots),) + full.shape, dtype=np.float32)
            out[index[int(field[0]["snapshots"][0])]] = self.norm.physical(full)
        R = ds.case_rotation(0)
        if R is not None:  # canonical frame -> the case's own frame (u = R^T u')
            out[..., :3] = out[..., :3] @ R.astype(np.float32)
        return out


    def _predict_pairs(self, root: Path, cid: str, snapshots: Sequence[int], device: torch.device, *, chunk: int,
                       num_workers: int) -> np.ndarray:
        """``predict`` of a pair run: every snapshot from the CFD field at ``pair_source`` (one step), and the
        source snapshot itself as that given field."""
        from ..data.pairs import PairField, pair_valid
        from .trainer import _fields, _predict_pair

        src, mode = self.pair_source, self.cfg.pair_mode
        targets = [t for t in snapshots if t != src]
        bad = [t for t in targets if not pair_valid(src, t, mode)]
        if bad:
            raise ValueError(f"{self.name} was trained on {mode} pairs only: from source snapshot {src} it does "
                             f"not predict snapshots {bad[:5]}; use --pair-source 0")
        case = ProcessedCase(root / cid)
        out = np.empty((len(snapshots), case.num_points, 4), dtype=np.float32)
        index = {t: i for i, t in enumerate(snapshots)}
        if src in index:
            out[index[src]] = _truth(case, [src], self.norm.pressure_reference)[0]
        if not targets:
            return out
        ds = PairField(self.split, self.part_of(cid), root, self.norm, pairs=[(src, t) for t in targets],
                       chunk=chunk, cases=[cid])
        R = ds.case_rotation(0)
        for field in _fields(ds, device, num_workers):
            preds = _predict_pair(self.model, field, device, self.cfg.amp)
            full = self.norm.physical(torch.cat([p[0, 0] for p in preds], dim=0).cpu().numpy())
            if R is not None:  # canonical frame -> the case's own frame (u = R^T u')
                full[..., :3] = full[..., :3] @ R.astype(np.float32)
            out[index[int(field[0]["snapshots"][0])]] = full
        return out


def _truth(case: ProcessedCase, snapshots: Sequence[int], reference: float) -> np.ndarray:
    y = np.stack([np.asarray(case.solution[t], dtype=np.float32) for t in snapshots])
    y[..., 3] -= np.float32(reference)
    return y


def _center_pressure(y: np.ndarray) -> np.ndarray:
    """Pressure minus each snapshot's field mean (only pressure differences carry physics)."""
    return y[..., 3] - y[..., 3].mean(axis=1, keepdims=True)


# --- 1. frequency ------------------------------------------------------------------------


def _spectral_energy(x: np.ndarray, masks: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """x (T, N) or (T, N, C) sampled evenly over one period -> per region, energy per harmonic k
    (k = 0 .. T // 2), scaled so that it sums to sum_t |x_t|^2 (Parseval)."""
    T = x.shape[0]
    X = np.fft.rfft(x.astype(np.float64), axis=0)
    e = np.abs(X) ** 2
    if e.ndim == 3:
        e = e.sum(axis=2)
    w = np.full(e.shape[0], 2.0)
    w[0] = 1.0
    if T % 2 == 0:
        w[-1] = 1.0
    e = e * w[:, None] / T
    return {name: e[:, m].sum(axis=1) for name, m in masks.items()}


def _group(e: np.ndarray) -> Dict[str, float]:
    total = e.sum()
    return {name: _ratio(e[lo:hi + 1].sum(), total) for lo, hi, name in FREQUENCY_GROUPS}


def frequency_rows(cid: str, truth: np.ndarray, preds: Dict[str, np.ndarray], masks) -> List[dict]:
    """Error split over temporal harmonics, per run, region and variable."""
    rows = []
    for var, get in (("velocity", lambda y: y[..., :3]), ("pressure_centered", _center_pressure)):
        t = get(truth)
        ref = _spectral_energy(t, masks)
        for run, p in preds.items():
            err = _spectral_energy(get(p) - t, masks)
            for region in masks:
                e, r = err[region], ref[region]
                rows.append({"case_id": cid, "run": run, "variable": var, "region": region,
                             "rel_l2": _sqrt_ratio(e.sum(), r.sum()),
                             "mean_field_rel_l2": _sqrt_ratio(e[0], r[0]),
                             "time_varying_rel_l2": _sqrt_ratio(e[1:].sum(), r[1:].sum()),
                             **{f"error_share_{k}": v for k, v in _group(e).items()},
                             "error_energy": float(e.sum()), "truth_energy": float(r.sum()),
                             "error_energy_mean": float(e[0]), "truth_energy_mean": float(r[0])})
    return rows


def harmonic_rows(cid: str, truth_all: np.ndarray, masks) -> List[dict]:
    """The CFD's own content over all snapshots, and reference errors that need no model."""
    rows = []
    for var, get in (("velocity", lambda y: y[..., :3]), ("pressure_centered", _center_pressure)):
        t = get(truth_all)
        en = _spectral_energy(t, masks)
        prev = np.roll(t, 1, axis=0)
        for region, m in masks.items():
            e = en[region]
            row = {"case_id": cid, "variable": var, "region": region,
                   "time_varying_share_of_energy": _ratio(e[1:].sum(), e.sum())}
            for k in HARMONICS_KEPT:
                row[f"energy_in_mean_and_first_{k}"] = _ratio(e[:k + 1].sum(), e.sum())
                if k:
                    row[f"time_varying_energy_in_first_{k}"] = _ratio(e[1:k + 1].sum(), e[1:].sum())
            # The true time-mean as the prediction at every phase; the previous snapshot as the prediction.
            row["time_mean_as_prediction_rel_l2"] = _sqrt_ratio(e[1:].sum(), e.sum())
            d = (t - prev)[:, m]
            row["previous_snapshot_as_prediction_rel_l2"] = _sqrt_ratio(float((d**2).sum()),
                                                                        float((t[:, m] ** 2).sum()))
            rows.append(row)
    return rows


# --- 2. region ---------------------------------------------------------------------------


def _bin_label(lo: float, hi: float) -> str:
    return f"{lo:g}-{hi:g}" if math.isfinite(hi) else f">{lo:g}"


def region_rows(cid: str, truth: np.ndarray, preds: Dict[str, np.ndarray], wall_mm: np.ndarray,
                diam_mm: Optional[np.ndarray], sac: np.ndarray) -> List[dict]:
    ref = (truth[..., :3].astype(np.float64) ** 2).sum(axis=(0, 2))
    groups = {("sac", "sac"): sac, ("sac", "vessel"): ~sac}
    for lo, hi in zip(WALL_BINS_MM[:-1], WALL_BINS_MM[1:]):
        groups[("wall_distance_mm", _bin_label(lo, hi))] = (wall_mm >= lo) & (wall_mm < hi)
    if diam_mm is not None:
        for lo, hi in zip(DIAMETER_BINS_MM[:-1], DIAMETER_BINS_MM[1:]):
            groups[("local_diameter_mm", _bin_label(lo, hi))] = (diam_mm >= lo) & (diam_mm < hi)
    rows = []
    for run, p in preds.items():
        d = p[..., :3].astype(np.float64) - truth[..., :3]
        err = (d**2).sum(axis=(0, 2))
        abs_err = np.sqrt((d**2).sum(axis=2)).sum(axis=0)
        total = err.sum()
        for (kind, label), m in groups.items():
            rows.append({"case_id": cid, "run": run, "grouping": kind, "bin": label,
                         "point_share": _ratio(m.sum(), len(m)),
                         "velocity_rel_l2": _sqrt_ratio(err[m].sum(), ref[m].sum()),
                         "velocity_mae": _ratio(abs_err[m].sum(), m.sum() * len(truth)),
                         "error_share": _ratio(err[m].sum(), total),
                         "error_energy": float(err[m].sum()), "truth_energy": float(ref[m].sum()),
                         "points": int(m.sum())})
    return rows


# --- 3. smoothness -----------------------------------------------------------------------


def gradient_operator(points: np.ndarray, edges: np.ndarray):
    """Least-squares gradients over graph edges (weights 1/length^2), with the matrices inverted once:
    returns grad(values (N, C)) -> (N, C, 3)."""
    p = np.asarray(points, dtype=np.float64)
    n = len(p)
    a, b = edges[:, 0], edges[:, 1]
    d = p[b] - p[a]
    w = 1.0 / np.maximum((d * d).sum(axis=1), 1e-300)
    both = lambda x: np.bincount(a, x, n) + np.bincount(b, x, n)
    A = np.empty((n, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            A[:, i, j] = A[:, j, i] = both(w * d[:, i] * d[:, j])
    count = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    lam = 1e-6 * np.trace(A, axis1=1, axis2=2) / 3 + 1e-300
    inv = np.linalg.inv(A + lam[:, None, None] * np.eye(3))
    inv[count < 3] = 0.0

    def grad(values: np.ndarray) -> np.ndarray:
        v = np.asarray(values, dtype=np.float64).reshape(n, -1)
        dv = v[b] - v[a]
        rhs = np.stack([np.stack([both(w * dv[:, c] * d[:, i]) for i in range(3)], axis=1)
                        for c in range(v.shape[1])], axis=1)
        return np.einsum("nij,ncj->nci", inv, rhs)

    return grad


def vorticity(G: np.ndarray) -> np.ndarray:
    """(N, 3, 3) velocity gradient G[n, i, j] = du_i/dx_j -> (N, 3) vorticity."""
    return np.stack([G[:, 2, 1] - G[:, 1, 2], G[:, 0, 2] - G[:, 2, 0], G[:, 1, 0] - G[:, 0, 1]], axis=1)


def smoothness_rows(cid: str, truth: np.ndarray, preds: Dict[str, np.ndarray], snapshots: Sequence[int],
                    grad, masks) -> List[dict]:
    rows = []
    for t in SMOOTH_SNAPSHOTS:
        i = int(np.argmin([abs(s - t) for s in snapshots]))
        Gt = grad(truth[i, :, :3])
        wt = vorticity(Gt)
        for run, p in preds.items():
            Gp = grad(p[i, :, :3])
            wp = vorticity(Gp)
            for region, m in masks.items():
                st, sp = float((wt[m] ** 2).sum()), float((wp[m] ** 2).sum())
                gt, gp = float((Gt[m] ** 2).sum()), float((Gp[m] ** 2).sum())
                rows.append({"case_id": cid, "run": run, "snapshot": int(snapshots[i]), "region": region,
                             "vorticity_rms_ratio": _sqrt_ratio(sp, st),
                             "gradient_rms_ratio": _sqrt_ratio(gp, gt),
                             "vorticity_rel_l2": _sqrt_ratio(float(((wp[m] - wt[m]) ** 2).sum()), st),
                             "true_vorticity_rms_per_s": float(np.sqrt(st / max(m.sum(), 1))),
                             "vorticity_energy_true": st, "vorticity_energy_pred": sp,
                             "gradient_energy_true": gt, "gradient_energy_pred": gp,
                             "vorticity_error_energy": float(((wp[m] - wt[m]) ** 2).sum())})
    return rows


# --- 5. slices ---------------------------------------------------------------------------


def slice_plane(case: ProcessedCase):
    """Origin and in-plane unit vectors of the plane through the sac, inlet and outlet-3 centroids."""
    mesh = case.wall_mesh()
    sac = mesh["pos"][mesh["node_type"] == 1].astype(np.float64).mean(axis=0)
    b = case.geometry["checks"]["boundaries"]
    inlet, out3 = np.asarray(b["inlet"]["centroid"]), np.asarray(b["outlet3"]["centroid"])
    e1 = inlet - sac
    e1 /= np.linalg.norm(e1)
    n = np.cross(e1, out3 - sac)
    if np.linalg.norm(n) < 1e-9 * np.linalg.norm(out3 - sac):
        n = np.cross(e1, [0.0, 0.0, 1.0] if abs(e1[2]) < 0.9 else [1.0, 0.0, 0.0])
    n /= np.linalg.norm(n)
    return sac, e1, np.cross(n, e1), n


def slice_sampler(case: ProcessedCase, points: np.ndarray, pixels: int = SLICE_PIXELS):
    """Pixels of the plane inside the fluid and inverse-distance weights of their 4 nearest points:
    returns (sample(values (N, ...)) -> (H, W, ...) with NaN outside, metadata)."""
    from scipy.spatial import cKDTree

    origin, e1, e2, n = slice_plane(case)
    rel = points - origin
    spacing = float(case.geometry["checks"]["volume_graph"]["median_nearest_neighbour_distance"])
    near = np.abs(rel @ n) < 2 * spacing
    u, v = rel[near] @ e1, rel[near] @ e2
    lo = np.array([u.min(), v.min()])
    hi = np.array([u.max(), v.max()])
    size = (hi - lo).max() / pixels
    W, H = (np.ceil((hi - lo) / size).astype(int) + 1)
    gu, gv = np.meshgrid(lo[0] + size * np.arange(W), lo[1] + size * np.arange(H))
    grid = origin + gu[..., None] * e1 + gv[..., None] * e2
    dist, idx = cKDTree(points).query(grid.reshape(-1, 3), k=4)
    inside = dist[:, 0] < 1.5 * spacing
    wts = 1.0 / np.maximum(dist, 1e-12)
    wts /= wts.sum(axis=1, keepdims=True)

    def sample(values: np.ndarray) -> np.ndarray:
        v = np.asarray(values, dtype=np.float64)
        out = (v[idx] * wts.reshape(wts.shape + (1,) * (v.ndim - 1))).sum(axis=1)
        out[~inside] = np.nan
        return out.reshape((H, W) + v.shape[1:]).astype(np.float32)

    meta = {"origin": origin.tolist(), "e1": e1.tolist(), "e2": e2.tolist(), "pixel_mm": 1e3 * size,
            "extent_mm": [1e3 * lo[0], 1e3 * (lo[0] + size * (W - 1)), 1e3 * lo[1], 1e3 * (lo[1] + size * (H - 1))]}
    return sample, meta


def save_slices(path: Path, case: ProcessedCase, points: np.ndarray, truth: np.ndarray,
                preds: Dict[str, np.ndarray], snapshots: Sequence[int]) -> None:
    sample, meta = slice_sampler(case, points)
    i = int(np.argmin([abs(s - SLICE_SNAPSHOT) for s in snapshots]))
    arrays = {}
    for label, y in (("cfd", truth), *preds.items()):
        for when, field in (("peak", y[i, :, :3]), ("mean", y[..., :3].mean(axis=0))):
            arrays[f"{label}__{when}__velocity"] = sample(field)
    np.savez_compressed(path, **arrays, meta=json.dumps({**meta, "case_id": case.case_id, "runs": list(preds),
                                                         "peak_snapshot": int(snapshots[i])}))


# --- 4. geometry descriptors -------------------------------------------------------------


def case_descriptors(root: Path, split: Split, norm: Normalization) -> List[dict]:
    """Descriptors of every training and validation case, from the stage metadata only."""
    rows, normals = [], {}
    for part in ("train", "val"):
        for cid in split.ids(part):
            c = ProcessedCase(Path(root) / cid)
            g = c.geometry
            b = g["checks"]["boundaries"]
            counts = g["checks"]["node_type_counts"]
            row = {"case_id": cid, "part": part, "num_points": c.num_points,
                   "aneurysm_type": g.get("aneurysm_type"),
                   "inlet_diameter_mm": 2e3 * b["inlet"]["mean_radius"],
                   "outlet3_diameter_mm": 2e3 * b["outlet3"]["mean_radius"],
                   "outlet4_diameter_mm": 2e3 * b["outlet4"]["mean_radius"],
                   "sac_wall_fraction": _ratio(counts.get("aneurysm", 0), sum(counts.values()))}
            fs = norm.case_flow_split(c)
            row["flow_split_outlet3"] = float(fs[0]) if fs else float("nan")
            if c.has_directions:
                d = c.directional
                row["sac_diameter_mm"] = 1e3 * d["feature_stats"]["local_diameter"]["max"]
                row["size_ratio"] = row["sac_diameter_mm"] / row["inlet_diameter_mm"]
                normals[cid] = np.asarray(d["inlet_normal"], dtype=np.float64)
            rows.append(row)
    train_n = [normals[r["case_id"]] for r in rows if r["part"] == "train" and r["case_id"] in normals]
    if train_n:
        axis = np.mean(train_n, axis=0)
        axis /= np.linalg.norm(axis)
        for r in rows:
            if r["case_id"] in normals:
                r["inlet_angle_deg"] = float(np.degrees(np.arccos(np.clip(normals[r["case_id"]] @ axis, -1, 1))))
    _nearest_training_case(rows)
    return rows


def _nearest_training_case(rows: List[dict]) -> None:
    keys = [k for k in DESCRIPTORS if all(k in r and np.isfinite(r[k]) for r in rows)]
    if not keys:
        return
    x = np.array([[r[k] for k in keys] for r in rows], dtype=np.float64)
    train = np.array([r["part"] == "train" for r in rows])
    mu, sd = x[train].mean(axis=0), x[train].std(axis=0)
    z = (x - mu) / np.where(sd > 0, sd, 1.0)
    zt = z[train]
    tid = [r["case_id"] for r, t in zip(rows, train) if t]
    for r, zi in zip(rows, z):
        dist = np.linalg.norm(zt - zi, axis=1)
        if r["part"] == "train":  # leave the case itself out
            dist[tid.index(r["case_id"])] = np.inf
        j = int(np.argmin(dist))
        r["nearest_training_case"], r["nearest_training_distance"] = tid[j], float(dist[j])
    for r in rows:
        r["descriptors_used_for_distance"] = ",".join(keys)


def descriptor_correlations(rows: List[dict], errors: Dict[str, Dict[str, Dict[str, float]]]) -> dict:
    """Spearman correlation of each descriptor with each run's per-case errors (validation and training)."""
    from scipy.stats import spearmanr

    keys = [k for k in (*DESCRIPTORS, "nearest_training_distance", "num_points") if any(k in r for r in rows)]
    out = {}
    for label, per_case in errors.items():
        for metric in ("velocity_rel_l2", "sac_velocity_rel_l2"):
            sub = [r for r in rows if r["case_id"] in per_case and metric in per_case[r["case_id"]]]
            if len(sub) < 5:
                continue
            y = [per_case[r["case_id"]][metric] for r in sub]
            res = {}
            for k in keys:
                pairs = [(r[k], v) for r, v in zip(sub, y) if k in r and np.isfinite(r[k])]
                if len(pairs) >= 5:
                    rho, pval = spearmanr(*zip(*pairs))
                    res[k] = {"spearman": float(rho), "p_value": float(pval), "cases": len(pairs)}
            out[f"{label} {metric}"] = dict(sorted(res.items(), key=lambda kv: -abs(kv[1]["spearman"])))
    return out


# --- the whole analysis ------------------------------------------------------------------


def _pooled(rows: List[dict], by: Sequence[str], sums: Dict[str, tuple]) -> List[dict]:
    """Pool energy sums over cases: rows grouped by ``by``; ``sums`` maps an output name to
    (numerator key, denominator key, sqrt?)."""
    acc = defaultdict(lambda: defaultdict(float))
    for r in rows:
        k = tuple(r[b] for b in by)
        for num, den, _ in sums.values():
            acc[k][num] += r[num]
            acc[k][den] += r[den]
        acc[k]["cases"] += 1
    out = []
    for k, s in acc.items():
        row = dict(zip(by, k))
        for name, (num, den, root) in sums.items():
            row[name] = (_sqrt_ratio if root else _ratio)(s[num], s[den])
        row["cases"] = int(s["cases"])
        out.append(row)
    return out


def analyze(run_dirs: Sequence[Path], out_dir: Path, *, cases: Optional[Sequence[str]] = None, num_cases: int = 15,
            snapshot_stride: int = 2, checkpoint: str = "best", device: str = "auto", num_workers: int = 4,
            chunk: Optional[int] = None, data_root: Optional[str] = None, predictions: bool = True,
            pair_source: Optional[int] = None) -> dict:
    from .trainer import resolve_device

    run_dirs = [Path(r) for r in run_dirs]
    if not 1 <= len(run_dirs) <= 2:
        raise ValueError("give one or two run directories")
    out_dir = Path(out_dir)
    (out_dir / "slices").mkdir(parents=True, exist_ok=True)
    dev = resolve_device(device)
    cfg0 = TrainConfig.load(run_dirs[0] / "config.json")
    root = Path(data_root or cfg0.data_root)
    split = Split.load(run_dirs[0] / "split.json")
    norm0 = Normalization.load(run_dirs[0] / "normalization.json")
    t0 = time.time()
    summary = {"runs": [str(r) for r in run_dirs], "checkpoint": checkpoint, "snapshot_stride": snapshot_stride,
               "provenance": provenance()}

    # 4. Geometry descriptors of every case, and their correlation with the per-case errors.
    rows = case_descriptors(root, split, norm0)
    errors = {}
    for r in run_dirs:
        for part in ("val", "train"):
            e = _case_errors(r, part)
            if e:
                errors[f"{r.name} {part}"] = e
                for row in rows:
                    for k, v in e.get(row["case_id"], {}).items():
                        row[f"{r.name}__{k}"] = v
    _write_csv(out_dir / "descriptors.csv", rows)
    corr = descriptor_correlations(rows, errors)
    (out_dir / "descriptor_correlations.json").write_text(json.dumps(corr, indent=2) + "\n")
    summary["descriptor_correlations_top"] = {k: dict(list(v.items())[:4]) for k, v in corr.items()}
    if not predictions:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    picked = {c: "given" for c in cases} if cases else select_cases(run_dirs, num_cases)
    summary["cases"] = picked
    runs = [_Run(r, checkpoint, dev, pair_source) for r in run_dirs]
    summary["steps"] = {run.name: run.step for run in runs}
    summary["pair_sources"] = {run.name: run.pair_source for run in runs if run.pair}
    if len({run.name for run in runs}) != len(runs):
        raise ValueError("the two runs have the same directory name")
    T = ProcessedCase(root / next(iter(picked))).num_snapshots
    if T % snapshot_stride:
        raise ValueError(f"snapshot_stride must divide the {T} snapshots (even sampling over the cycle)")
    snaps = list(range(0, T, snapshot_stride))
    freq, harm, region, smooth = [], [], [], []
    for n_case, cid in enumerate(picked, 1):
        tc = time.time()
        case = ProcessedCase(root / cid)
        pts = np.asarray(case.coordinates, dtype=np.float64)
        sac = np.asarray(case.sac_mask)
        masks = {"all": np.ones(len(sac), dtype=bool), "sac": sac, "vessel": ~sac}
        truth_all = _truth(case, range(T), norm0.pressure_reference)
        harm += harmonic_rows(cid, truth_all, masks)
        truth = truth_all[snaps]
        del truth_all
        preds = {run.name: run.predict(root, cid, snaps, dev, chunk=chunk or run.cfg.eval_chunk,
                                       num_workers=num_workers) for run in runs}
        freq += frequency_rows(cid, truth, preds, masks)
        geo = np.asarray(case.geometry_features, dtype=np.float64)
        wall = geo[:, case.geometry_channels.index("wall_distance")]
        diam = (np.asarray(case.directional_features[:, 6], dtype=np.float64) * 1e3 if case.has_directions
                else None)
        region += region_rows(cid, truth, preds, wall * 1e3, diam, sac)
        if case.has_directions:
            from ..data.directions import wall_side_edges

            edges, _ = wall_side_edges(pts, wall, np.asarray(case.directional_features[:, :3], dtype=np.float64))
            smooth += smoothness_rows(cid, truth, preds, snaps, gradient_operator(pts, edges), masks)
        save_slices(out_dir / "slices" / f"{cid}.npz", case, pts, truth, preds, snaps)
        v = [r for r in freq if r["case_id"] == cid and r["variable"] == "velocity" and r["region"] == "all"]
        log.info("[%d/%d] %s (%s): velocity rel L2 %s; mean-field share of the error %s; %.0f s", n_case,
                 len(picked), cid, picked[cid], ", ".join(f"{r['run']} {r['rel_l2']:.3f}" for r in v),
                 ", ".join(f"{r['run']} {r['error_share_mean']:.2f}" for r in v), time.time() - tc)
        del truth, preds
        # After every case, so a job that hits its time limit keeps the cases it finished.
        _write_csv(out_dir / "frequency.csv", freq)
        _write_csv(out_dir / "harmonics.csv", harm)
        _write_csv(out_dir / "regions.csv", region)
        _write_csv(out_dir / "smoothness.csv", smooth)

    # Pooled over the analysed cases.
    pooled_freq = _pooled(freq, ("run", "variable", "region"), {
        "rel_l2": ("error_energy", "truth_energy", True),
        "mean_field_rel_l2": ("error_energy_mean", "truth_energy_mean", True),
        "error_share_mean": ("error_energy_mean", "error_energy", False)})
    pooled_region = _pooled(region, ("run", "grouping", "bin"), {
        "velocity_rel_l2": ("error_energy", "truth_energy", True)})
    pooled_smooth = _pooled(smooth, ("run", "snapshot", "region"), {
        "vorticity_rms_ratio": ("vorticity_energy_pred", "vorticity_energy_true", True),
        "gradient_rms_ratio": ("gradient_energy_pred", "gradient_energy_true", True),
        "vorticity_rel_l2": ("vorticity_error_energy", "vorticity_energy_true", True)})
    h = defaultdict(list)
    for r in harm:
        h[(r["variable"], r["region"])].append(r)
    pooled_harm = [{"variable": v, "region": g, **{k: float(np.mean([r[k] for r in rs])) for k in rs[0]
                                                   if k not in ("case_id", "variable", "region")}}
                   for (v, g), rs in h.items()]
    summary.update({"frequency": pooled_freq, "harmonics_mean_over_cases": pooled_harm,
                    "regions": pooled_region, "smoothness": pooled_smooth, "seconds": time.time() - t0})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    _log_summary(summary)
    return summary


def _log_summary(s: dict) -> None:
    for r in s["frequency"]:
        if r["variable"] == "velocity":
            log.info("velocity %-6s %-16s rel L2 %.3f, mean field %.3f, mean-field share of the error %.2f",
                     r["region"], r["run"], r["rel_l2"], r["mean_field_rel_l2"], r["error_share_mean"])
    for r in s["harmonics_mean_over_cases"]:
        if r["variable"] == "velocity":
            log.info("CFD velocity %-6s: time-varying %.1f%% of the energy; first 4 harmonics hold %.1f%% of it; "
                     "time-mean as prediction rel L2 %.3f; previous snapshot %.3f", r["region"],
                     100 * r["time_varying_share_of_energy"], 100 * r["time_varying_energy_in_first_4"],
                     r["time_mean_as_prediction_rel_l2"], r["previous_snapshot_as_prediction_rel_l2"])
    for r in s["smoothness"]:
        log.info("smoothness %-16s snapshot %d %-6s: vorticity RMS pred/true %.2f, gradient %.2f, vorticity "
                 "rel L2 %.2f", r["run"], r["snapshot"], r["region"], r["vorticity_rms_ratio"],
                 r["gradient_rms_ratio"], r["vorticity_rel_l2"])
