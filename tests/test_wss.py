"""Tests of the solver-WSS stage (src/data/wss.py, ``aneug wss``) and the WSS evaluation (src/train/wss.py).

The wall-gradient stencil is checked on Poiseuille flow in a tube with a
boundary-layer-like point cloud, where the WSS is known exactly
(mu 2U/R along the flow), and on a blunter profile; the shear-rate and viscosity pieces, the cycle
quantities (TAWSS, OSI) and the metrics on fields with known answers. The
stage runs on the synthetic tube cases of test_geometry, with the solver
file in the mesh's order and shuffled, and must refuse a file from another
mesh; its viscosity check must recover a Carreau law planted in
blood_data.pt. Finally the ``wss`` command runs on a tiny trained run, and
with ``--floor-only``.
"""

import csv
import json
import logging

import numpy as np
import pytest

from src.data import cli, layout
from src.data import wss as dwss
from src.data.processed import ProcessedCase
from src.train import wss as twss
from src.train import cli as train_cli
from src.data.normalize import normalization_path

from conftest import torch, write_case
from test_geometry import blood_from_points, tube, tube_volume, write_wall_files
from test_directions import project  # noqa: F401  (the tube project with directional features)

pytest.importorskip("scipy")


# --- the stencil ------------------------------------------------------------------------


def _poiseuille_tube(R=0.002, L=0.01, nt=48, nz=21, seed=0):
    """Wall nodes on a cylinder (normals inwards) and a cloud with a boundary layer, u_z = U (1 - rho^2 / R^2)."""
    rng = np.random.default_rng(seed)
    th = 2 * np.pi * np.arange(nt) / nt
    z = np.linspace(0, L, nz)
    zz, tt = np.meshgrid(z, th, indexing="ij")
    wall = np.stack([R * np.cos(tt), R * np.sin(tt), zz], -1).reshape(-1, 3)
    normals = -np.stack([np.cos(tt), np.sin(tt), 0 * tt], -1).reshape(-1, 3)
    layers = R * np.array([0.0, 0.01, 0.025, 0.045, 0.07, 0.1, 0.14, 0.2])
    # Prism-like stacks under every wall node and half-way between them.
    th2 = np.concatenate([th, th + np.pi / nt])
    z2 = np.concatenate([z, z[:-1] + (z[1] - z[0]) / 2])
    zz2, tt2 = np.meshgrid(z2, th2, indexing="ij")
    stacks = [np.stack([(R - d) * np.cos(tt2), (R - d) * np.sin(tt2), zz2], -1).reshape(-1, 3) for d in layers]
    rho = (R - layers[-1]) * np.sqrt(rng.uniform(0, 1, 20000))
    phi, zc = rng.uniform(0, 2 * np.pi, 20000), rng.uniform(0, L, 20000)
    core = np.stack([rho * np.cos(phi), rho * np.sin(phi), zc], -1)
    pts = np.vstack(stacks + [core])
    return pts, wall, normals


def test_stencil_recovers_poiseuille_wss():
    R, U, mu = 0.002, 0.4, 0.0035
    pts, wall, normals = _poiseuille_tube(R=R)
    u = np.zeros_like(pts)
    u[:, 2] = U * (1 - (pts[:, 0] ** 2 + pts[:, 1] ** 2) / R**2)
    interior = (wall[:, 2] > 0.001) & (wall[:, 2] < 0.009)  # away from the open ends
    st = twss.build_stencil(pts, wall, normals, np.ones(len(wall), dtype=bool))
    assert st.valid[interior].all()
    w = twss.wss_from_gradient(st.gradient(u[st.points]), st.normals, twss.viscosity_law(newtonian=mu))
    exact = np.zeros_like(wall)
    exact[:, 2] = mu * 2 * U / R  # along the flow
    err = np.linalg.norm(w[interior] - exact[interior], axis=1) / (mu * 2 * U / R)
    assert err.max() < 1e-6, err.max()  # the parabola is in the fitted profile
    # A blunter profile, as in pulsatile flow, is not: u_z = U (1 - rho^4 / R^4), WSS mu 4U/R.
    u[:, 2] = U * (1 - ((pts[:, 0] ** 2 + pts[:, 1] ** 2) / R**2) ** 2)
    w = twss.wss_from_gradient(st.gradient(u[st.points]), st.normals, twss.viscosity_law(newtonian=mu))
    err = np.linalg.norm(w[interior] - [0, 0, mu * 4 * U / R], axis=1) / (mu * 4 * U / R)
    assert err.max() < 0.01, err.max()
    # Linear in the velocity: twice the flow, twice the gradient.
    assert np.allclose(st.gradient(2 * u[st.points]), 2 * st.gradient(u[st.points]))


def test_stencil_leaves_out_points_behind_the_wall_and_sparse_nodes():
    pts, wall, normals = _poiseuille_tube()
    # A node with every neighbour behind it (normal flipped) has no valid stencil.
    flipped = normals.copy()
    flipped[5] *= -1
    use = np.ones(len(wall), dtype=bool)
    use[7] = False
    st = twss.build_stencil(pts, wall, flipped, use)
    assert not st.valid[5] and not st.valid[7] and st.valid[100]
    assert np.all(st.weights[5] == 0) and st.info["excluded_nodes"] == 1


def test_wss_from_gradient_drops_the_normal_part_and_applies_the_viscosity_law():
    n = np.array([[0.0, 0.0, 1.0]])
    g = np.array([[3.0, 4.0, 2.0]])  # tangential (3, 4), normal 2
    law = twss.viscosity_law()
    w = twss.wss_from_gradient(g, n, law)
    rate = np.sqrt(25 + 4 + 4)
    assert np.allclose(w, law(np.array([rate]))[0] * np.array([[3.0, 4.0, 0.0]]))
    assert dwss.carreau(np.array([0.0]), **dwss.CARREAU_BLOOD)[0] == pytest.approx(dwss.CARREAU_BLOOD["mu0"])
    assert dwss.carreau(np.array([1e9]), **dwss.CARREAU_BLOOD)[0] == pytest.approx(dwss.CARREAU_BLOOD["mu_inf"],
                                                                                 rel=1e-3)
    # Simple shear u = (g y, 0, 0): shear rate g.
    G = np.zeros((3, 3))
    G[0, 1] = 7.0
    assert dwss.shear_rate(G) == pytest.approx(7.0)


# --- metrics -----------------------------------------------------------------------------


def test_cycle_quantities():
    S, M = 40, 5
    t = np.arange(S)[:, None, None]
    e = np.array([1.0, 0.0, 0.0])
    steady = np.broadcast_to(2.0 * e, (S, M, 3))
    q = twss.cycle_quantities(steady)
    assert np.allclose(q["tawss"], 2) and np.allclose(q["osi"], 0) and np.allclose(q["rrt"], 0.5)
    reversing = np.cos(2 * np.pi * t / S) * e
    q = twss.cycle_quantities(np.broadcast_to(reversing, (S, M, 3)))
    assert np.allclose(q["osi"], 0.5) and np.allclose(q["tawss"], 2 / np.pi, rtol=1e-2)


def test_snapshot_metrics():
    true = np.array([[3.0, 0, 0], [0, 4.0, 0]])
    pred = true * 1.1
    m = twss.snapshot_metrics(pred, true, peak=4.0, cycle_norm=10.0)
    assert m["rel_l2"] == pytest.approx(0.1) and m["magnitude_rel_l2"] == pytest.approx(0.1)
    assert m["rel_l2_peak"] == pytest.approx(np.sqrt((0.09 + 0.16) / 2) / 4)
    assert m["rel_l2_cyclemax"] == pytest.approx(0.5 / 10)
    s = twss.scalar_metrics(np.array([1.0, 2.0, np.nan]), np.array([1.0, 1.0, 5.0]))
    assert s["nodes"] == 2 and s["rel_l2"] == pytest.approx(1 / np.sqrt(2)) and s["rel_l2_peak"] == pytest.approx(
        np.sqrt(0.5) / 1.0)


# --- the stage ---------------------------------------------------------------------------


def _wall_data(pos, T, perm=None, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(T, len(pos), 3)).astype(np.float32)
    p = pos if perm is None else pos[perm]
    wp = w if perm is None else w[:, perm]
    f = lambda a: torch.from_numpy(np.ascontiguousarray(a)[..., None])
    data = {f"{a}_coordinate": f(np.broadcast_to(p[:, j], (T, len(p)))) for j, a in enumerate("xyz")}
    data.update({f"{a}_wall_shear": f(wp[..., j]) for j, a in enumerate("xyz")})
    data["wall_shear"] = f(np.linalg.norm(wp, axis=-1))
    return data, w


def _carreau_blood(points, T, seed):
    """blood_data with gradients whose shear rate spans the Carreau range and the matching viscosity."""
    blood = blood_from_points(points, T=T, seed=seed)
    rng = np.random.default_rng(seed)
    N = len(points)
    rate = 10 ** rng.uniform(-1, 3.5, size=(T, N))
    # Simple shear along x in y: du_x/dy = rate.
    for a in "xyz":
        for b in "xyz":
            blood[f"d{a}_velocity_d{b}"] = torch.zeros(T, N, 1)
    blood["dx_velocity_dy"] = torch.from_numpy(rate.astype(np.float32)[..., None])
    mu = dwss.carreau(rate, **dwss.CARREAU_BLOOD).astype(np.float32)
    blood["viscosity_lam"] = torch.from_numpy(mu[..., None])
    return blood


@pytest.fixture
def wss_root(tmp_path):
    root = tmp_path / "aneug_flow"
    raw_dir = root / "transient_data"
    pos, faces, nt = tube()
    for i in range(3):
        d = write_case(raw_dir, f"stable_{i}", _carreau_blood(tube_volume(i), T=4, seed=i))
        write_wall_files(d, pos, faces, nt)
    assert cli.main(["convert", "--root", str(root), "--all"]) == 0
    assert cli.main(["features", "--root", str(root), "--all"]) == 0
    return root, pos


def test_wss_stage_matches_nodes_and_checks_viscosity(wss_root, caplog):
    root, pos = wss_root
    raw_dir, out = root / "transient_data", root / "processed_data"
    data0, w0 = _wall_data(pos, 4, seed=0)
    perm = np.random.default_rng(1).permutation(len(pos))
    data1, w1 = _wall_data(pos, 4, perm=perm, seed=1)
    torch.save(data0, raw_dir / "stable_0" / layout.WALL_DATA_FILE)
    torch.save(data1, raw_dir / "stable_1" / layout.WALL_DATA_FILE)
    other, _ = _wall_data(pos + np.float32(1e-4), 4)  # another mesh: must fail
    torch.save(other, raw_dir / "stable_2" / layout.WALL_DATA_FILE)

    assert cli.main(["wss", "--root", str(root), "--all"]) == 1  # stable_2 fails
    assert (out / "_failures" / "wss" / "stable_2.json").is_file()
    for cid, w, method in (("stable_0", w0, "same_order"), ("stable_1", w1, "nearest_node")):
        c = ProcessedCase(out / cid)
        assert c.has_wss and c.wss.shape == (4, len(pos), 3)
        assert np.array_equal(c.wss, w)  # back in the wall mesh's order
        meta = c.wss_metadata
        assert meta["checks"]["node_match"]["method"] == method
        assert meta["checks"]["magnitude_vs_wall_shear_rel"]["max"] < 1e-5
        v = meta["checks"]["viscosity"]
        assert v["carreau_blood"]["median_abs_rel_error"] < 1e-5
        for k, x in dwss.CARREAU_BLOOD.items():
            assert v["fit"]["params"][k] == pytest.approx(x, rel=0.02)
    assert not ProcessedCase(out / "stable_2").has_wss
    # Rerun: skipped; --overwrite redoes.
    caplog.clear()
    caplog.set_level(logging.INFO)
    assert cli.main(["wss", "--root", str(root), "stable_0", "stable_1", "--no-viscosity-check"]) == 0
    assert "skipped" in caplog.text
    assert cli.main(["wss", "--root", str(root), "stable_0", "--overwrite", "--no-viscosity-check"]) == 0
    assert "viscosity" not in ProcessedCase(out / "stable_0").wss_metadata["checks"]


def test_wss_stage_needs_geometry_and_raw_file(wss_root):
    root, pos = wss_root
    with pytest.raises(FileNotFoundError, match="purged"):
        dwss.wss_case(root / "processed_data" / "stable_0", root / "transient_data" / "stable_0")


# --- the command on trained runs ---------------------------------------------------------------


def test_wss_command_on_a_tiny_run(project, tmp_path):
    from test_analysis import _tiny_run

    pos, faces, nt = tube()
    for cid in ("stable_0", "stable_1", "stable_2"):
        data, _ = _wall_data(pos, 4, seed=int(cid[-1]))
        torch.save(data, project["root"] / "transient_data" / cid / layout.WALL_DATA_FILE)
    assert cli.main(["wss", "--root", str(project["root"]), "--all"]) == 0
    run = _tiny_run(project, "plain_wss", normalization_path(project["split"]))

    out = tmp_path / "wss"
    assert train_cli.main(["wss", str(run), "--part", "val", "--out", str(out), "--device", "cpu",
                           "--num-workers", "0", "--snapshot-stride", "2"]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["cases"] == 1 and s["snapshots"] == 2 and s["steps"] == {"plain_wss": 4}
    comps = {r["comparison"] for r in s["results"]}
    assert comps == {"cfd_velocity vs solver", "plain_wss vs solver", "plain_wss vs cfd_velocity"}
    quantities = {r["quantity"] for r in s["results"]}
    assert quantities == {"wss", "tawss", "osi", "rrt"}
    rows = list(csv.DictReader(open(out / "snapshots.csv")))
    assert {int(r["snapshot"]) for r in rows} == {0, 2}
    assert all(np.isfinite(float(r["rel_l2"])) for r in rows if r["region"] == "all")
    st = list(csv.DictReader(open(out / "stencils.csv")))
    assert int(st[0]["valid_nodes"]) > 0.5 * int(st[0]["nodes"])

    floor = tmp_path / "floor"
    assert train_cli.main(["wss", str(run), "--part", "val", "--out", str(floor), "--floor-only",
                           "--newtonian", "0.0035"]) == 0
    s = json.loads((floor / "summary.json").read_text())
    assert {r["comparison"] for r in s["results"]} == {"cfd_velocity vs solver"}
    assert s["viscosity"] == {"newtonian_pa_s": 0.0035}
