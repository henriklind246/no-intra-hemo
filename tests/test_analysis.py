"""Tests of the checkpoint diagnostics (src/train/analysis.py, ``analyze``, ``plot-analysis``).

The pieces are checked on fields with known answers: the frequency split on
pure temporal harmonics (Parseval), least-squares gradients on a linear
field and the vorticity of a solid-body rotation, the CFD-only references on
a steady field. Then the whole command runs on the synthetic tube project
with two tiny trained runs (plain and directional inputs) and draws its
figures.
"""

import csv
import json

import numpy as np
import pytest

from src.data.normalize import normalization_path
from src.train import analysis, trainer
from src.train import cli as train_cli
from src.train.config import TrainConfig

from conftest import torch  # noqa: F401  (skips without torch)
from test_directions import project  # noqa: F401  (the tube project with directional features)

pytest.importorskip("scipy")


def test_spectral_energy_is_parseval_and_finds_the_harmonic():
    T, N = 40, 7
    t = np.arange(T)[:, None]
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=N), rng.normal(size=N)
    x = a + b * np.cos(2 * np.pi * 3 * t / T + 0.4)
    masks = {"all": np.ones(N, dtype=bool), "some": np.arange(N) < 3}
    e = analysis._spectral_energy(x, masks)
    assert e["all"].sum() == pytest.approx((x**2).sum())
    assert e["all"][0] == pytest.approx(T * (a**2).sum())
    assert e["all"][3] == pytest.approx(T * (b**2).sum() / 2)
    assert e["all"][[1, 2, 4, 5]].sum() == pytest.approx(0, abs=1e-9)
    assert e["some"].sum() == pytest.approx((x[:, :3] ** 2).sum())


def _fields(T=40, N=50, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T)[:, None, None]
    y = rng.normal(size=(1, N, 4)) + rng.normal(size=(1, N, 4)) * np.sin(2 * np.pi * t / T)
    return y.astype(np.float32)


def test_frequency_rows_put_the_error_where_it_is():
    truth = _fields()
    T, N = truth.shape[:2]
    masks = {"all": np.ones(N, dtype=bool)}
    t = np.arange(T)[:, None, None]
    offset = truth + np.float32(0.3)  # a wrong time mean only
    wobble = truth + (0.3 * np.cos(2 * np.pi * 2 * t / T)).astype(np.float32)  # wrong at harmonic 2 only
    rows = analysis.frequency_rows("c", truth, {"offset": offset, "wobble": wobble}, masks)
    v = {r["run"]: r for r in rows if r["variable"] == "velocity"}
    assert v["offset"]["error_share_mean"] == pytest.approx(1) and v["offset"]["time_varying_rel_l2"] < 1e-6
    assert v["wobble"]["error_share_h2"] == pytest.approx(1) and v["wobble"]["mean_field_rel_l2"] < 1e-6
    assert sum(v["wobble"][f"error_share_{g}"] for *_, g in analysis.FREQUENCY_GROUPS) == pytest.approx(1)
    # The pressure is centered per snapshot, so a uniform pressure offset is no error at all.
    p = {r["run"]: r for r in rows if r["variable"] == "pressure_centered"}
    assert p["offset"]["rel_l2"] < 1e-6


def test_cfd_references_on_a_steady_field():
    steady = np.repeat(_fields(T=1), 8, axis=0)
    rows = analysis.harmonic_rows("c", steady, {"all": np.ones(steady.shape[1], dtype=bool)})
    v = next(r for r in rows if r["variable"] == "velocity")
    assert v["time_varying_share_of_energy"] < 1e-12 and v["time_mean_as_prediction_rel_l2"] < 1e-6
    assert v["previous_snapshot_as_prediction_rel_l2"] == 0 and v["energy_in_mean_and_first_0"] == pytest.approx(1)


def test_gradients_and_vorticity_are_exact_for_linear_fields():
    rng = np.random.default_rng(1)
    pts = rng.uniform(-1e-3, 1e-3, size=(600, 3))
    from scipy.spatial import cKDTree

    _, nn = cKDTree(pts).query(pts, k=13)
    edges = np.unique(np.sort(np.stack([np.repeat(np.arange(len(pts)), 12), nn[:, 1:].ravel()], 1), axis=1), axis=0)
    grad = analysis.gradient_operator(pts, edges)
    M = rng.normal(size=(3, 3)) * 100
    G = grad(pts @ M.T)
    assert np.allclose(G, M[None], rtol=1e-5, atol=1e-6)
    omega = np.array([3.0, -2.0, 5.0])
    w = analysis.vorticity(grad(np.cross(omega, pts)))  # solid-body rotation: vorticity 2 omega
    assert np.allclose(w, 2 * omega, atol=1e-6)


def _tiny_run(project, name, normalization):
    cfg = TrainConfig(name=name, out_dir=str(project["tmp"] / "runs"), data_root=str(project["out"]),
                      split=str(project["split"]), normalization=str(normalization), model="linearno", width=16,
                      depth=2, heads=4, scheduler="onecycle", lr=5e-4, time_harmonics=2, points=64, batch_size=2,
                      steps=4, eval_every=4, log_every=2, checkpoint_every=4, num_workers=0, device="cpu",
                      eval_chunk=700)
    trainer.train(cfg)
    for part in ("val", "train"):
        trainer.evaluate_run(cfg.run_dir, part=part, device="cpu", num_workers=0)
    return cfg.run_dir


def test_analyze_and_plot_two_runs(project, tmp_path):
    a = _tiny_run(project, "plain", normalization_path(project["split"]))
    b = _tiny_run(project, "dir", normalization_path(project["split"], directional=True))
    out = tmp_path / "analysis"
    assert train_cli.main(["analyze", str(a), str(b), "--out", str(out), "--device", "cpu", "--num-workers", "0",
                           "--snapshot-stride", "2"]) == 0
    s = json.loads((out / "summary.json").read_text())
    (val,) = s["cases"]
    assert s["steps"] == {"plain": 4, "dir": 4}
    for f in ("frequency.csv", "harmonics.csv", "regions.csv", "smoothness.csv", "descriptors.csv",
              "descriptor_correlations.json", f"slices/{val}.npz"):
        assert (out / f).is_file(), f
    freq = list(csv.DictReader(open(out / "frequency.csv")))
    assert {r["run"] for r in freq} == {"plain", "dir"} and {r["region"] for r in freq} == {"all", "sac", "vessel"}
    shares = [sum(float(r[f"error_share_{g}"]) for *_, g in analysis.FREQUENCY_GROUPS) for r in freq]
    assert np.allclose(shares, 1)
    # The pooled "all" error matches the evaluation's velocity error on the same snapshots.
    ev = [float(r["velocity_rel_l2"]) for r in csv.DictReader(open(a / "eval_val_best.csv"))]
    allv = next(r for r in s["frequency"] if r["run"] == "plain" and r["variable"] == "velocity"
                and r["region"] == "all")
    assert np.isfinite(allv["rel_l2"]) and min(ev) * 0.5 < allv["rel_l2"] < max(ev) * 2
    reg = [r for r in csv.DictReader(open(out / "regions.csv")) if r["run"] == "plain"]
    for grouping in ("sac", "wall_distance_mm", "local_diameter_mm"):
        g = [r for r in reg if r["grouping"] == grouping]
        assert sum(float(r["point_share"]) for r in g) == pytest.approx(1)
        assert sum(float(r["error_share"]) for r in g) == pytest.approx(1)
    sm = list(csv.DictReader(open(out / "smoothness.csv")))
    assert sm and all(float(r["vorticity_rms_ratio"]) > 0 for r in sm)
    desc = list(csv.DictReader(open(out / "descriptors.csv")))
    assert {r["part"] for r in desc} == {"train", "val"} and all(r["nearest_training_case"] for r in desc)
    assert float(next(r for r in desc if r["case_id"] == val)["sac_diameter_mm"]) > 0
    z = np.load(out / "slices" / f"{val}.npz")
    assert {"cfd__peak__velocity", "plain__mean__velocity", "dir__peak__velocity"} <= set(z.files)
    img = z["cfd__peak__velocity"]
    assert img.ndim == 3 and img.shape[2] == 3 and np.isfinite(img).any() and np.isnan(img).any()

    pytest.importorskip("matplotlib")
    assert train_cli.main(["plot-analysis", str(out)]) == 0
    assert (out / "figures" / "summary.png").is_file() and (out / "figures" / f"slices_{val}.png").is_file()


def test_descriptors_only_needs_no_checkpoint(project, tmp_path):
    a = project["tmp"] / "runs" / "plain"
    if not (a / "config.json").exists():
        a = _tiny_run(project, "plain", normalization_path(project["split"]))
    (a / "best.pt").rename(a / "best.pt.hidden")
    try:
        assert train_cli.main(["analyze", str(a), "--out", str(tmp_path / "d"), "--descriptors-only"]) == 0
    finally:
        (a / "best.pt.hidden").rename(a / "best.pt")
    assert (tmp_path / "d" / "descriptors.csv").is_file() and not (tmp_path / "d" / "frequency.csv").exists()
