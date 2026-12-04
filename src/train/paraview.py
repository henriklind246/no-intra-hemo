"""Volume fields of one case for streamline figures in ParaView (``python -m src.train paraview``).

For one case and a few snapshots, the CFD flow and each run's prediction
go onto the same tetrahedral mesh of the case's own volume points
(``src.data.tetmesh``: Delaunay, minus every tetrahedron outside the wall),
together with the wall and one set of seed points, so every panel of a
figure is traced through identical cells from identical seeds. Files in
``--out`` (default analysis/paraview/<case>):

    volume_t012.vtu   one per snapshot: the points (m) and tetrahedra, with point data
                      velocity_cfd, velocity_<label>          m/s
                      velocity_error_<label>                  |u_pred - u_cfd|, m/s
                      pressure_cfd, pressure_<label>          gauge pressure, Pa
                      velocity_cfd_t000                       pair runs: the CFD field they are given
                      sac (1 in the sac region), wall_distance (m)
    volume.pvd        the snapshots as one time series (time = snapshot index)
    wall.vtp          the wall mesh with node_type (0 wall, 1 sac, 2 inlet, 3 and 4 outlets) and sac
    seeds.vtp/.csv    streamline seeds: ``--sac-seeds`` spread over the sac interior and ``--neck-seeds``
                      across the neck (region 0 sac, 1 neck); geometry only, so the same for every
                      snapshot and every field
    errors.csv        per label and snapshot, the evaluation's metrics (src/train/metrics.py) on this
                      field: sac_velocity_rel_l2 (the sac-only relative L2 velocity error),
                      velocity_rel_l2, MAE, error shares; for pair runs also ``persistence``, the
                      given source field used as the prediction (what the source alone explains)
    mesh.npz          the tetrahedra, reused by a rerun on the same case
    summary.json      runs, the split part of the case for each (``unseen``), errors, mesh and seed checks

The sac region is ``ProcessedCase.sac_mask`` (the points closest to the sac
wall), the same as the evaluation's ``sac_`` metrics. Neck seeds are points
within ``--neck-band-mm`` of a point on the other side of the sac region's
boundary, reached without crossing the wall; seeds are picked by farthest-point
sampling (deterministic) among points at least ``--seed-min-wall-mm`` from the
wall, so they do not start in the slow boundary layer. ``--errors-only`` skips
the mesh and the files for ParaView: a quick look at the errors of more
snapshots first. Pair runs predict every snapshot from the CFD field at
``--pair-source`` (default: the run's first validation source, 0), as in
``analyze`` and ``wss``.

``paraview-cases`` ranks (case, snapshot) pairs by how much a second run
improves on a first in the sac, from their existing evaluation CSVs (no
predictions), to choose a case to draw.
"""

from __future__ import annotations

import csv
import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..data import vtk
from ..data.geometry import CROSS_TOL, segments_cross_wall
from ..data.processed import ProcessedCase
from ..data.provenance import provenance
from ..data.tetmesh import fluid_tetrahedra, outside_wall
from .config import TrainConfig
from .metrics import _sac_metrics, field_sums, metrics_from_sums

log = logging.getLogger("aneug.train")

SAC, NECK = 0, 1
MESH_FILE = "mesh.npz"
ROW_KEYS = ("case_id", "snapshot", "label", "run", "step", "part", "pair_source", "lead", "given_field")
ERROR_COLUMNS =("sac_velocity_rel_l2", "velocity_rel_l2", "sac_velocity_mae", "velocity_mae",
                 "sac_velocity_error_share", "sac_point_fraction", "pressure_centered_rel_l2",
                 "sac_pressure_centered_rel_l2")


# --- errors -----------------------------------------------------------------------------------


def field_errors(pred: np.ndarray, true: np.ndarray, sac: np.ndarray) -> Dict[str, float]:
    """The evaluation's metrics of one field, (N, 4) physical (m/s, gauge Pa), over all points and the sac."""
    p = torch.from_numpy(np.asarray(pred, dtype=np.float64))
    t = torch.from_numpy(np.asarray(true, dtype=np.float64))
    one = torch.ones(4, dtype=torch.float64)
    s_all = field_sums(p, t, one).numpy()
    s_sac = field_sums(p, t, one, weight=torch.from_numpy(np.asarray(sac, dtype=np.float64))).numpy()
    m = metrics_from_sums(s_all)
    m.pop("normalized_mse")  # the outputs are not normalized here
    m.update(_sac_metrics(s_all, s_sac))
    return m


# --- seeds ------------------------------------------------------------------------------------


def farthest_point_sample(x: np.ndarray, k: int) -> np.ndarray:
    """Indices of ``k`` points of ``x`` spread out by farthest-point sampling, from the one nearest the centroid."""
    x = np.asarray(x, dtype=np.float64)
    k = min(int(k), len(x))
    if k <= 0:
        return np.zeros(0, dtype=np.int64)
    i = int(np.argmin(np.linalg.norm(x - x.mean(axis=0), axis=1)))
    chosen = [i]
    d = np.linalg.norm(x - x[i], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(x - x[i], axis=1))
    return np.array(chosen, dtype=np.int64)


def neck_mask(points: np.ndarray, sac: np.ndarray, band: float, pos: np.ndarray, faces: np.ndarray,
              vertex_normals: np.ndarray) -> np.ndarray:
    """Points within ``band`` (m) of a point on the other side of the sac region's boundary, joined to it
    through the fluid (not through the wall, as where a sac touches its parent artery)."""
    from scipy.spatial import cKDTree

    p = np.asarray(points, dtype=np.float64)
    s_idx, v_idx = np.flatnonzero(sac), np.flatnonzero(~sac)
    out = np.zeros(len(p), dtype=bool)
    if not len(s_idx) or not len(v_idx):
        return out
    d_sv, j_sv = cKDTree(p[v_idx]).query(p[s_idx], distance_upper_bound=band)
    d_vs, j_vs = cKDTree(p[s_idx]).query(p[v_idx], distance_upper_bound=band)
    near_s, near_v = np.isfinite(d_sv), np.isfinite(d_vs)
    a = np.concatenate([s_idx[near_s], v_idx[near_v]])
    b = np.concatenate([v_idx[j_sv[near_s]], s_idx[j_vs[near_v]]])
    if not len(a):
        return out
    through = segments_cross_wall(p[a], p[b], pos, faces) | outside_wall(0.5 * (p[a] + p[b]), pos, faces,
                                                                         vertex_normals)
    out[a[~through]] = True
    return out


def streamline_seeds(points: np.ndarray, sac: np.ndarray, wall_distance: np.ndarray, pos: np.ndarray,
                     faces: np.ndarray, vertex_normals: np.ndarray, *, sac_seeds: int = 40, neck_seeds: int = 20,
                     neck_band: float = 0.5e-3, min_wall: float = 0.2e-3) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Seed point indices (into ``points``) and their region (SAC or NECK), and a summary."""
    sac = np.asarray(sac, dtype=bool)
    if not sac.any():
        raise ValueError("the case has no sac points")
    wd = np.asarray(wall_distance, dtype=np.float64)
    neck = neck_mask(points, sac, neck_band, pos, faces, vertex_normals)
    info = {"neck_band_m": neck_band, "min_wall_distance_m": min_wall, "neck_points": int(neck.sum()),
            "sac_points": int(sac.sum())}
    picked, region = [], []
    for name, mask, k, label in (("neck", neck, neck_seeds, NECK), ("sac", sac & ~neck, sac_seeds, SAC)):
        cand = np.flatnonzero(mask)
        if not len(cand) or k <= 0:
            info[f"{name}_seeds"] = 0
            continue
        # Small regions: half the region's largest wall distance, if that is below min_wall.
        floor = min(min_wall, 0.5 * float(wd[cand].max()))
        cand = cand[wd[cand] >= floor]
        idx = cand[farthest_point_sample(np.asarray(points, dtype=np.float64)[cand], k)]
        picked.append(idx)
        region.append(np.full(len(idx), label, dtype=np.int64))
        info[f"{name}_seeds"] = int(len(idx))
        info[f"{name}_seed_min_wall_distance_m"] = float(floor)
    if not picked:
        raise ValueError("no seed points: no sac or neck points away from the wall")
    return np.concatenate(picked), np.concatenate(region), info


# --- the mesh ---------------------------------------------------------------------------------


def case_mesh(case: ProcessedCase, out_dir: Path, end_tolerance: float = CROSS_TOL) -> Tuple[np.ndarray, dict]:
    """The case's fluid tetrahedra, from ``out_dir/mesh.npz`` when it was made for the same case and points."""
    path = Path(out_dir) / MESH_FILE
    if path.is_file():
        with np.load(path) as z:
            info = json.loads(str(z["info"]))
            if (str(z["case_id"]) == case.case_id and info["points"] == case.num_points
                    and info["end_tolerance_m"] == end_tolerance):
                log.info("tetrahedra from %s (%d)", path, info["tetrahedra"])
                return z["tetrahedra"].astype(np.int64), info
    mesh = case.wall_mesh()
    wd = np.asarray(case.geometry_features[:, case.geometry_channels.index("wall_distance")], dtype=np.float64)
    tets, info = fluid_tetrahedra(np.asarray(case.coordinates), wd, mesh["pos"], mesh["faces"],
                                  mesh["fluid_vertex_normals"], end_tolerance=end_tolerance)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, tetrahedra=tets.astype(np.int32 if case.num_points < 2**31 else np.int64),
             case_id=case.case_id, info=json.dumps(info))
    return tets, info


# --- the command ------------------------------------------------------------------------------


def _labels(run_dirs: Sequence[Path], labels: Optional[Sequence[str]]) -> List[str]:
    labels = list(labels) if labels else [Path(r).name for r in run_dirs]
    if len(labels) != len(run_dirs):
        raise ValueError(f"{len(labels)} labels for {len(run_dirs)} runs")
    labels = [re.sub(r"[^A-Za-z0-9_]+", "_", s).strip("_") for s in labels]
    if len(set(labels)) != len(labels) or not all(labels) or "cfd" in labels:
        raise ValueError(f"labels must be different, non-empty and not 'cfd': {labels}")
    return labels


def _write_csv(path: Path, rows: List[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def export_case(run_dirs: Sequence[Path], out_dir: Path, *, case_id: str, snapshots: Sequence[int],
                labels: Optional[Sequence[str]] = None, checkpoint: str = "best", device: str = "auto",
                num_workers: int = 4, chunk: Optional[int] = None, data_root: Optional[str] = None,
                pair_source: Optional[int] = None, errors_only: bool = False, sac_seeds: int = 40,
                neck_seeds: int = 20, neck_band: float = 0.5e-3, seed_min_wall: float = 0.2e-3,
                end_tolerance: float = CROSS_TOL) -> dict:
    """Write the files listed in the module docstring to ``out_dir``; returns the summary."""
    from .analysis import _Run, _truth
    from .trainer import resolve_device

    t0 = time.time()
    run_dirs = [Path(r) for r in run_dirs]
    if not run_dirs:
        raise ValueError("give at least one run directory")
    labels = _labels(run_dirs, labels)
    snapshots = sorted({int(s) for s in snapshots})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(data_root or TrainConfig.load(run_dirs[0] / "config.json").data_root)
    case = ProcessedCase(root / case_id)
    T = case.num_snapshots
    if not snapshots or min(snapshots) < 0 or max(snapshots) >= T:
        raise ValueError(f"snapshots must be in 0..{T - 1}, not {snapshots}")
    dev = resolve_device(device)
    runs = dict(zip(labels, (_Run(r, checkpoint, dev, pair_source) for r in run_dirs)))
    parts = {label: run.part_of(case_id) for label, run in runs.items()}
    unseen = all(p != "train" for p in parts.values())
    if not unseen:
        log.warning("%s is a TRAINING case of %s: not an unseen geometry", case_id,
                    ", ".join(k for k, p in parts.items() if p == "train"))
    reference = next(iter(runs.values())).norm.pressure_reference
    truth = _truth(case, snapshots, reference)  # (S, N, 4): m/s and gauge Pa
    sac = np.asarray(case.sac_mask, dtype=bool)

    # Predictions and errors.
    preds, rows = {}, []
    for label, run in runs.items():
        preds[label] = run.predict(root, case_id, snapshots, dev, chunk=chunk or run.cfg.eval_chunk,
                                   num_workers=num_workers)
        for i, s in enumerate(snapshots):
            src = run.pair_source if run.pair else None
            rows.append({"case_id": case_id, "snapshot": s, "label": label, "run": run.name, "step": run.step,
                         "part": parts[label], "pair_source": "" if src is None else src,
                         "lead": "" if src is None else (s - src) % T, "given_field": src == s,
                         **field_errors(preds[label][i], truth[i], sac)})
    sources = sorted({run.pair_source for run in runs.values() if run.pair})
    for src in sources:
        given = _truth(case, [src], reference)[0]
        for i, s in enumerate(snapshots):
            rows.append({"case_id": case_id, "snapshot": s, "label": f"persistence_src{src}", "run": "",
                         "step": "", "part": "", "pair_source": src, "lead": (s - src) % T,
                         "given_field": src == s, **field_errors(given, truth[i], sac)})
    first = ROW_KEYS + ERROR_COLUMNS
    rows = [{**{k: r[k] for k in first}, **{k: v for k, v in r.items() if k not in first}} for r in rows]
    _write_csv(out_dir / "errors.csv", rows)
    for s in snapshots:
        log.info("snapshot %d: sac velocity rel L2 %s (whole field %s)", s,
                 ", ".join(f"{r['label']} {r['sac_velocity_rel_l2']:.3f}" for r in rows if r["snapshot"] == s),
                 ", ".join(f"{r['velocity_rel_l2']:.3f}" for r in rows if r["snapshot"] == s))

    summary = {
        "case_id": case_id, "snapshots": snapshots, "num_points": case.num_points, "unseen": unseen,
        "parts": parts, "checkpoint": checkpoint,
        "runs": {label: {"dir": str(run.dir), "name": run.name, "step": run.step, "model": run.cfg.model,
                         "pair_source": run.pair_source} for label, run in runs.items()},
        "sac_points": int(sac.sum()), "errors": rows,
        "wall_node_to_nearest_volume_point_m": case.geometry["checks"].get("wall_node_to_nearest_volume_point"),
        "provenance": provenance(),
    }
    if errors_only:
        summary["seconds"] = round(time.time() - t0, 1)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    # Mesh, wall and seeds.
    tets, mesh_info = case_mesh(case, out_dir, end_tolerance)
    points = np.asarray(case.coordinates)
    wd = np.asarray(case.geometry_features[:, case.geometry_channels.index("wall_distance")], dtype=np.float64)
    wall = case.wall_mesh()
    seeds, region, seed_info = streamline_seeds(points, sac, wd, wall["pos"], wall["faces"],
                                                wall["fluid_vertex_normals"], sac_seeds=sac_seeds,
                                                neck_seeds=neck_seeds, neck_band=neck_band, min_wall=seed_min_wall)
    seed_info["seeds_in_no_tetrahedron"] = int(len(seeds) - np.isin(seeds, tets).sum())
    vtk.write_vtp(out_dir / "wall.vtp", wall["pos"], triangles=wall["faces"],
                  point_data={"node_type": wall["node_type"].astype(np.int32),
                              "sac": wall["node_type"] == 1})
    vtk.write_vtp(out_dir / "seeds.vtp", points[seeds], vertices=True,
                  point_data={"region": region.astype(np.int32), "point_index": seeds.astype(np.int64)})
    with open(out_dir / "seeds.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "z", "region", "point_index"])
        for (x, y, z), r, i in zip(points[seeds].tolist(), region.tolist(), seeds.tolist()):
            w.writerow([repr(x), repr(y), repr(z), r, i])

    # One volume file per snapshot.
    given = {src: _truth(case, [src], reference)[0, :, :3] for src in sources}
    files = []
    for i, s in enumerate(snapshots):
        data = {"velocity_cfd": truth[i, :, :3]}
        for label in labels:
            data[f"velocity_{label}"] = preds[label][i, :, :3]
        for label in labels:
            data[f"velocity_error_{label}"] = np.linalg.norm(preds[label][i, :, :3] - truth[i, :, :3], axis=1)
        data["pressure_cfd"] = truth[i, :, 3]
        for label in labels:
            data[f"pressure_{label}"] = preds[label][i, :, 3]
        for src, u in given.items():
            data[f"velocity_cfd_t{src:03d}"] = u
        data["sac"] = sac
        data["wall_distance"] = wd
        name = f"volume_t{s:03d}.vtu"
        vtk.write_vtu(out_dir / name, points, tets, data)
        files.append((s, name))
        log.info("wrote %s", out_dir / name)
    vtk.write_pvd(out_dir / "volume.pvd", files)
    summary.update({"mesh": mesh_info, "seeds": seed_info, "files": [f for _, f in files],
                    "seconds": round(time.time() - t0, 1)})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if mesh_info["points_in_no_tetrahedron_off_wall"]:
        log.warning("%d points off the wall are in no tetrahedron: look for holes (Extract Surface in ParaView)",
                    mesh_info["points_in_no_tetrahedron_off_wall"])
    return summary


# --- choosing a case --------------------------------------------------------------------------


def _eval_rows(run_dir: Path, part: str, checkpoint: str, pair_source: Optional[int]) -> Tuple[dict, str]:
    path = Path(run_dir) / f"eval_{part}_{checkpoint}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run `evaluate {run_dir} --part {part}` first")
    rows = list(csv.DictReader(open(path)))
    note = ""
    if rows and "source_snapshot" in rows[0]:
        src = TrainConfig.load(Path(run_dir) / "config.json").eval_sources()[0] if pair_source is None else pair_source
        rows = [r for r in rows if int(r["source_snapshot"]) == src]
        if not rows:
            raise ValueError(f"{path} has no rows from source snapshot {src}")
        note = f"from source {src}"
    return {(r["case_id"], int(r["snapshot"])): r for r in rows}, note


def rank_cases(run_dirs: Sequence[Path], *, part: str = "val", checkpoint: str = "best",
               pair_source: Optional[int] = None, snapshots: Optional[Sequence[int]] = None,
               labels: Optional[Sequence[str]] = None, metric: str = "sac_velocity_rel_l2") -> List[dict]:
    """(case, snapshot) rows of two runs' evaluation CSVs, ranked by how much the second run lowers ``metric``
    below the first (the first run's error minus the second's, largest first)."""
    run_dirs = [Path(r) for r in run_dirs]
    if len(run_dirs) != 2:
        raise ValueError("give two run directories: the baseline and the run that should improve on it")
    a_label, b_label = _labels(run_dirs, labels)
    (a, a_note), (b, b_note) = (_eval_rows(r, part, checkpoint, pair_source) for r in run_dirs)
    for rows, r in ((a, run_dirs[0]), (b, run_dirs[1])):
        if rows and metric not in next(iter(rows.values())):
            raise ValueError(f"{r}: its eval_{part}_{checkpoint}.csv has no {metric}; evaluate it again")
    out = []
    for key in sorted(set(a) & set(b)):
        if snapshots and key[1] not in snapshots:
            continue
        ea, eb = float(a[key][metric]), float(b[key][metric])
        out.append({"case_id": key[0], "snapshot": key[1], f"{a_label}_{metric}": ea, f"{b_label}_{metric}": eb,
                    "reduction": ea - eb, "ratio": eb / ea if ea > 0 else float("nan"),
                    f"{a_label}_velocity_rel_l2": float(a[key]["velocity_rel_l2"]),
                    f"{b_label}_velocity_rel_l2": float(b[key]["velocity_rel_l2"])})
    if not out:
        raise ValueError("the two runs' evaluations have no (case, snapshot) in common")
    out.sort(key=lambda r: -r["reduction"])
    for i, r in enumerate(out, 1):
        r["rank"] = i
    log.info("%d (case, snapshot) pairs in both evaluations (%s %s, %s %s)", len(out), a_label, a_note or "",
             b_label, b_note or "")
    return out


def log_ranking(rows: List[dict], top: int, metric: str, cases: Optional[Sequence[str]] = None) -> None:
    keys = [k for k in rows[0] if k.endswith(metric)]
    log.info("%4s  %-14s %8s  %10s %10s  %9s %6s", "rank", "case", "snapshot", *[k[: -len(metric) - 1][:10] for k in keys],
             "reduction", "ratio")
    shown = rows[:top] + [r for r in rows[top:] if cases and r["case_id"] in cases]
    for r in shown:
        log.info("%4d  %-14s %8d  %10.3f %10.3f  %9.3f %6.2f", r["rank"], r["case_id"], r["snapshot"],
                 *[r[k] for k in keys], r["reduction"], r["ratio"])
