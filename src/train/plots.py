"""Figures for an ``analyze`` output directory (``python -m src.train plot-analysis DIR``); needs matplotlib.

Writes into DIR/figures/:
    slices_<case>.png   speed of the CFD and each run, and each run's velocity error, on the plane through
                        the sac, inlet and outlet 3: at peak inflow and for the time mean
    summary.png         error by temporal frequency, by wall distance, smoothness by region, and the
                        descriptor most correlated with the validation sac error against it
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import List

import numpy as np


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_slices(npz: Path, out: Path) -> None:
    plt = _plt()
    z = np.load(npz)
    meta = json.loads(str(z["meta"]))
    runs = meta["runs"]
    ext = meta["extent_mm"]
    speed = lambda k: np.linalg.norm(z[k], axis=-1)
    rows = (("peak", f"snapshot {meta['peak_snapshot']}"), ("mean", "time mean"))
    cols = 1 + 2 * len(runs)
    fig, axes = plt.subplots(len(rows), cols, figsize=(3.2 * cols, 3.0 * len(rows)), squeeze=False)
    for i, (when, title) in enumerate(rows):
        cfd = z[f"cfd__{when}__velocity"]
        vmax = np.nanpercentile(speed(f"cfd__{when}__velocity"), 99.5)
        panels = [("CFD speed", speed(f"cfd__{when}__velocity"), "viridis", vmax)]
        panels += [(f"{r} speed", speed(f"{r}__{when}__velocity"), "viridis", vmax) for r in runs]
        panels += [(f"{r} error", np.linalg.norm(z[f"{r}__{when}__velocity"] - cfd, axis=-1), "magma", vmax)
                   for r in runs]
        for j, (name, img, cmap, vm) in enumerate(panels):
            ax = axes[i, j]
            im = ax.imshow(img, origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=vm)
            ax.set_title(f"{name}\n{title}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.colorbar(im, ax=axes[i, :].tolist(), shrink=0.8, label="m/s")
    fig.suptitle(f"{meta['case_id']}  (plane through sac, inlet, outlet 3; {meta['pixel_mm']:.3f} mm pixels)")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _read(path: Path) -> List[dict]:
    return list(csv.DictReader(open(path))) if path.is_file() else []


def plot_summary(d: Path, out: Path) -> None:
    plt = _plt()
    s = json.loads((d / "summary.json").read_text())
    runs = [Path(r).name for r in s["runs"]]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    width = 0.8 / max(len(runs), 1)

    # Error by temporal frequency (velocity), pooled over cases.
    ax = axes[0, 0]
    groups = ["mean", "h1", "h2", "h3", "h4-8", "h9+"]
    freq = [r for r in _read(d / "frequency.csv") if r["variable"] == "velocity"]
    for i, run in enumerate(runs):
        for region, hatch in (("all", ""), ("sac", "//")):
            rs = [r for r in freq if r["run"] == run and r["region"] == region]
            if not rs:
                continue
            e = np.array([[float(r[f"error_share_{g}"]) * float(r["error_energy"]) for g in groups] for r in rs])
            share = e.sum(axis=0) / e.sum()
            x = np.arange(len(groups)) + i * width + (0.4 * width if region == "sac" else 0)
            ax.bar(x, share, width * 0.45, label=f"{run} {region}", hatch=hatch, alpha=0.85)
    ax.set_xticks(np.arange(len(groups)) + 0.4 - width / 2, groups)
    ax.set_ylabel("share of the squared velocity error")
    ax.set_title("Velocity error by temporal frequency")
    ax.legend(fontsize=8)

    # Error by wall distance.
    ax = axes[0, 1]
    reg = [r for r in s.get("regions", []) if r["grouping"] == "wall_distance_mm"]
    bins = list(dict.fromkeys(r["bin"] for r in reg))
    for i, run in enumerate(runs):
        vals = [next((r["velocity_rel_l2"] for r in reg if r["run"] == run and r["bin"] == b), np.nan) for b in bins]
        ax.bar(np.arange(len(bins)) + i * width, vals, width, label=run)
    ax.set_xticks(np.arange(len(bins)) + width * (len(runs) - 1) / 2, bins)
    ax.set_xlabel("wall distance (mm)")
    ax.set_ylabel("velocity relative L2")
    ax.set_title("Error by distance from the wall")
    ax.legend(fontsize=8)

    # Smoothness.
    ax = axes[1, 0]
    sm = s.get("smoothness", [])
    labels = list(dict.fromkeys(f"t{r['snapshot']} {r['region']}" for r in sm))
    for i, run in enumerate(runs):
        vals = [next((r["vorticity_rms_ratio"] for r in sm if r["run"] == run and
                      f"t{r['snapshot']} {r['region']}" == lab), np.nan) for lab in labels]
        ax.bar(np.arange(len(labels)) + i * width, vals, width, label=run)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(labels)) + width * (len(runs) - 1) / 2, labels, rotation=30, fontsize=8)
    ax.set_ylabel("RMS vorticity, predicted / CFD")
    ax.set_title("Smoothness (below 1: smoother than the CFD)")
    ax.legend(fontsize=8)

    # Most correlated descriptor vs. validation sac error.
    ax = axes[1, 1]
    corr = json.loads((d / "descriptor_correlations.json").read_text()) if (d / "descriptor_correlations.json").is_file() else {}
    key = f"{runs[0]} val sac_velocity_rel_l2"
    desc = _read(d / "descriptors.csv")
    if corr.get(key) and desc:
        name, c = next(iter(corr[key].items()))
        for run in runs:
            pts = [(float(r[name]), float(r[f"{run}__sac_velocity_rel_l2"])) for r in desc
                   if r["part"] == "val" and r.get(f"{run}__sac_velocity_rel_l2") not in (None, "")
                   and r.get(name) not in (None, "")]
            if pts:
                ax.scatter(*zip(*pts), s=14, label=run, alpha=0.8)
        ax.set_xlabel(name)
        ax.set_ylabel("validation sac velocity rel L2 (per case)")
        ax.set_title(f"Most correlated descriptor (Spearman {c['spearman']:+.2f}, p {c['p_value']:.2g})")
        ax.legend(fontsize=8)
    else:
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_analysis(d: Path) -> List[Path]:
    d = Path(d)
    out = d / "figures"
    out.mkdir(exist_ok=True)
    written = []
    if (d / "summary.json").is_file():
        plot_summary(d, out / "summary.png")
        written.append(out / "summary.png")
    for npz in sorted((d / "slices").glob("*.npz")):
        p = out / f"slices_{npz.stem}.png"
        plot_slices(npz, p)
        written.append(p)
    return written
