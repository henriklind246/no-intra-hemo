"""Error metrics of predicted flow fields, in physical units.

``FieldMetrics`` accumulates, for every (case, snapshot) field, sums over its
points (in float64, chunk by chunk, so chunked and whole-field evaluation give
the same numbers) and turns them into per-field metrics:

    velocity_rel_l2           ||u_pred - u|| / ||u||, over the velocity vectors
    pressure_rel_l2           the same for gauge pressure (p - 101325 Pa)
    pressure_centered_rel_l2  the same after removing each field's mean
                              pressure from prediction and truth: only the
                              pressure differences, which carry the physics
    velocity_mae, velocity_rmse   in m/s (norm of the vector error)
    pressure_mae, pressure_centered_rmse   in Pa
    normalized_mse            mean squared error of the normalized outputs
                              (the training loss, for comparison)
    score                     (velocity_rel_l2 + pressure_centered_rel_l2) / 2,
                              used to pick the best checkpoint

The aneurysm sac gets the same metrics over its points only (``sac_`` prefix,
without score and normalized_mse), when ``update`` is given the sac mask
(``ProcessedCase.sac_mask``: the points whose closest wall is the sac):

    sac_velocity_rel_l2, sac_pressure_rel_l2, sac_pressure_centered_rel_l2,
    sac_velocity_mae, sac_velocity_rmse, sac_pressure_mae, sac_pressure_centered_rmse
                              relative to the sac's own flow (its velocities are
                              lower, so relative errors there come out larger);
                              the centered pressure removes the sac's mean
    sac_point_fraction        share of the field's points in the sac
    sac_velocity_error_share  share of the field's summed squared velocity
                              error in the sac (compare with the point fraction)

All sums weight every point equally (the mesh is finer near the wall, so this
is not a volume average). ``summary`` averages the field metrics over all
fields, and also reports per case (mean over its snapshots) the median and the
worst cases, by score and by sac velocity error, and per snapshot index the
mean over cases.

``PairMetrics`` does the same for the source-target pair formulation, per
(case, source, target) field instead of per (case, snapshot), and adds to the
summary the means per lead (target - source mod T, in snapshots) and per
source. For a rollout the "source" is the true snapshot the rollout started
from, so the lead counts the snapshots since the last true field.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

SUMS = ("n", "eu2", "u2", "eu_abs", "ep", "ep2", "p", "p2", "ep_abs", "nse")
METRICS = ("velocity_rel_l2", "pressure_rel_l2", "pressure_centered_rel_l2", "velocity_mae", "velocity_rmse",
           "pressure_mae", "pressure_centered_rmse", "normalized_mse", "score")
# The same over the sac points only (score and normalized_mse are left out), and how much of the field
# the sac is: its share of the points and of the summed squared velocity error.
SAC_METRICS = tuple(f"sac_{k}" for k in METRICS if k not in ("normalized_mse", "score")) + (
    "sac_point_fraction", "sac_velocity_error_share")


def field_sums(pred: torch.Tensor, target: torch.Tensor, scale: torch.Tensor,
               weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """(..., K, 4) normalized prediction and target -> (..., len(SUMS)) float64 sums over the K points.

    ``weight`` (..., K), broadcastable to the points of ``pred``, weights each
    point's terms (a 0/1 mask sums over a region only); by default all are 1.
    """
    pred, target = pred.double(), target.double()
    d = pred - target
    e, t = d * scale.double(), target * scale.double()
    eu, u = e[..., :3], t[..., :3]
    ep, p = e[..., 3], t[..., 3]
    if weight is None:
        w = torch.ones_like(ep)
    else:
        # Move before converting: MPS has no float64.
        w = torch.broadcast_to(weight.to(ep.device).to(torch.float64), ep.shape)
    wsum = lambda x: (x * w).sum(-1)
    return torch.stack([
        w.sum(-1), wsum((eu**2).sum(-1)), wsum((u**2).sum(-1)), wsum(eu.norm(dim=-1)),
        wsum(ep), wsum(ep**2), wsum(p), wsum(p**2), wsum(ep.abs()), wsum((d**2).sum(-1)),
    ], dim=-1)


def metrics_from_sums(s: np.ndarray) -> Dict[str, float]:
    n, eu2, u2, eu_abs, ep, ep2, p, p2, ep_abs, nse = s
    if not n > 0:  # no points (an empty region), or unknown (NaN)
        return {k: float("nan") for k in METRICS}
    ep_var = max(ep2 - ep**2 / n, 0.0)
    p_var = max(p2 - p**2 / n, 0.0)
    div = lambda a, b: float(np.sqrt(a / b)) if b > 0 else float("nan")
    m = {
        "velocity_rel_l2": div(eu2, u2),
        "pressure_rel_l2": div(ep2, p2),
        "pressure_centered_rel_l2": div(ep_var, p_var),
        "velocity_mae": float(eu_abs / n),
        "velocity_rmse": float(np.sqrt(eu2 / n)),
        "pressure_mae": float(ep_abs / n),
        "pressure_centered_rmse": float(np.sqrt(ep_var / n)),
        "normalized_mse": float(nse / (4 * n)),
    }
    m["score"] = 0.5 * (m["velocity_rel_l2"] + m["pressure_centered_rel_l2"])
    return m


def _sac_metrics(field: np.ndarray, sac: np.ndarray) -> Dict[str, float]:
    m = metrics_from_sums(sac)
    out = {f"sac_{k}": m[k] for k in METRICS if f"sac_{k}" in SAC_METRICS}
    share = lambda a, b: float(a / b) if b > 0 else float("nan")
    out["sac_point_fraction"] = share(sac[0], field[0])
    out["sac_velocity_error_share"] = share(sac[1], field[1])
    return out


def _nanmean(values) -> float:
    v = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


class FieldMetrics:
    def __init__(self, case_ids: Sequence[str], target_scale: Sequence[float]):
        self.case_ids = list(case_ids)
        self.scale = torch.as_tensor(np.asarray(target_scale, dtype=np.float64))
        # Per field: row 0 sums over all points, row 1 over the sac points (NaN if no sac mask was given).
        self._sums: Dict[Tuple[int, int], np.ndarray] = defaultdict(lambda: np.zeros((2, len(SUMS))))

    def update(self, pred: torch.Tensor, target: torch.Tensor, case: torch.Tensor, snapshots: torch.Tensor,
               sac: Optional[torch.Tensor] = None) -> None:
        """pred, target (B, s, K, 4) normalized; case (B,); snapshots (B, s); sac (B, K) bool, optional."""
        scale = self.scale.to(pred.device)
        sums = field_sums(pred, target, scale).cpu().numpy()
        if sac is None:
            sac_sums = np.full_like(sums, np.nan)
        else:
            sac_sums = field_sums(pred, target, scale, weight=sac[:, None, :]).cpu().numpy()
        case, snapshots = case.cpu().numpy(), snapshots.cpu().numpy()
        for b in range(sums.shape[0]):
            for j in range(sums.shape[1]):
                acc = self._sums[(int(case[b]), int(snapshots[b, j]))]
                acc[0] += sums[b, j]
                acc[1] += sac_sums[b, j]

    def __len__(self) -> int:
        return len(self._sums)

    def fields(self) -> List[dict]:
        rows = []
        for (c, t), s in sorted(self._sums.items()):
            rows.append({"case_id": self.case_ids[c], "snapshot": t, "num_points": int(s[0, 0]),
                         **metrics_from_sums(s[0]), **_sac_metrics(s[0], s[1])})
        return rows

    def summary(self, worst: int = 5) -> dict:
        rows = self.fields()
        if not rows:
            return {"num_fields": 0}
        out = {"num_fields": len(rows), "num_cases": len({r["case_id"] for r in rows})}
        out.update({k: _nanmean([r[k] for r in rows]) for k in (*METRICS, *SAC_METRICS)})
        by_case = defaultdict(list)
        by_snapshot = defaultdict(list)
        for r in rows:
            by_case[r["case_id"]].append(r)
            by_snapshot[r["snapshot"]].append(r)
        case_score = {c: _nanmean([r["score"] for r in rs]) for c, rs in by_case.items()}
        scores = np.array(list(case_score.values()))
        out["case_score_median"] = float(np.nanmedian(scores))
        out["case_score_p90"] = float(np.nanpercentile(scores, 90))
        out["worst_cases"] = [{"case_id": c, "score": s}
                              for c, s in sorted(case_score.items(), key=lambda kv: -kv[1])[:worst]]
        case_sac = {c: _nanmean([r["sac_velocity_rel_l2"] for r in rs]) for c, rs in by_case.items()}
        case_sac = {c: v for c, v in case_sac.items() if np.isfinite(v)}
        if case_sac:
            v = np.array(list(case_sac.values()))
            out["case_sac_velocity_rel_l2_median"] = float(np.median(v))
            out["case_sac_velocity_rel_l2_p90"] = float(np.percentile(v, 90))
            out["worst_sac_cases"] = [{"case_id": c, "sac_velocity_rel_l2": s}
                                      for c, s in sorted(case_sac.items(), key=lambda kv: -kv[1])[:worst]]
        out["per_snapshot"] = {int(t): {k: _nanmean([r[k] for r in rs]) for k in
                                        ("velocity_rel_l2", "pressure_centered_rel_l2", "score",
                                         "sac_velocity_rel_l2")}
                               for t, rs in sorted(by_snapshot.items())}
        return out

    def write_csv(self, path: Path) -> None:
        rows = self.fields()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["case_id", "snapshot", "num_points", *METRICS, *SAC_METRICS])
            w.writeheader()
            w.writerows(rows)


class PairMetrics(FieldMetrics):
    """``FieldMetrics`` per (case, source, target) field, for the pair formulation."""

    def __init__(self, case_ids: Sequence[str], target_scale: Sequence[float], num_snapshots: int):
        super().__init__(case_ids, target_scale)
        self.num_snapshots = num_snapshots

    def update(self, pred: torch.Tensor, target: torch.Tensor, case: torch.Tensor, snapshots: torch.Tensor,
               sac: Optional[torch.Tensor] = None, *, source: Optional[torch.Tensor] = None) -> None:
        """As ``FieldMetrics.update``, with ``source`` (B,) the source snapshot of each item (for a rollout,
        the true snapshot it started from)."""
        if source is None:
            raise ValueError("PairMetrics needs the source snapshot of each item")
        scale = self.scale.to(pred.device)
        sums = field_sums(pred, target, scale).cpu().numpy()
        if sac is None:
            sac_sums = np.full_like(sums, np.nan)
        else:
            sac_sums = field_sums(pred, target, scale, weight=sac[:, None, :]).cpu().numpy()
        case, snapshots, source = case.cpu().numpy(), snapshots.cpu().numpy(), source.cpu().numpy()
        for b in range(sums.shape[0]):
            for j in range(sums.shape[1]):
                acc = self._sums[(int(case[b]), int(source[b]), int(snapshots[b, j]))]
                acc[0] += sums[b, j]
                acc[1] += sac_sums[b, j]

    def fields(self) -> List[dict]:
        rows = []
        for (c, s, t), sums in sorted(self._sums.items()):
            rows.append({"case_id": self.case_ids[c], "source_snapshot": s, "snapshot": t,
                         "lead": (t - s) % self.num_snapshots, "num_points": int(sums[0, 0]),
                         **metrics_from_sums(sums[0]), **_sac_metrics(sums[0], sums[1])})
        return rows

    def summary(self, worst: int = 5) -> dict:
        out = super().summary(worst)
        rows = self.fields()
        for key, name in (("lead", "per_lead"), ("source_snapshot", "per_source")):
            groups = defaultdict(list)
            for r in rows:
                groups[r[key]].append(r)
            out[name] = {int(k): {m: _nanmean([r[m] for r in rs]) for m in
                                  ("velocity_rel_l2", "pressure_centered_rel_l2", "score", "sac_velocity_rel_l2")}
                         for k, rs in sorted(groups.items())}
        return out

    def write_csv(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["case_id", "source_snapshot", "snapshot", "lead", "num_points",
                                              *METRICS, *SAC_METRICS])
            w.writeheader()
            w.writerows(self.fields())
