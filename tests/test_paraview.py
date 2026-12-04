"""Tests of the ParaView export (src/data/vtk.py, src/data/tetmesh.py, src/train/paraview.py).

The VTK writers are read back by the module's own reader. The fluid mesh is
built for two parallel tubes 0.2 mm apart: plain Delaunay joins them, the
culled mesh must not, and it must still fill both tubes (every point in a
tetrahedron, the volume of the triangulated wall). Seeds must stay in their
regions and the neck must not reach through a wall into a neighbouring
vessel. Finally ``paraview`` runs on a tiny direct and a tiny pair run (its
sac error must equal ``evaluate``'s for the same field) and
``paraview-cases`` ranks their evaluations.
"""

import csv
import json
import logging

import numpy as np
import pytest

from src.data import tetmesh, vtk
from src.data import geometry
from src.data.normalize import normalization_path
from src.data.processed import ProcessedCase
from src.data.splits import Split
from src.train import cli as train_cli
from src.train import paraview, trainer

from conftest import torch  # noqa: F401  (needs torch, as src.train does)
from test_analysis import _tiny_run
from test_directions import project  # noqa: F401  (the tube project with directional features)
from test_geometry import L, NT, R, tube, tube_volume
from test_pairs import _cfg

pytest.importorskip("scipy")


# --- VTK files -------------------------------------------------------------------------------


def test_vtk_files_read_back(tmp_path):
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(30, 3)).astype(np.float32)
    tets = rng.integers(0, 30, size=(12, 4))
    data = {"velocity": rng.normal(size=(30, 3)), "speed": rng.normal(size=30), "mask": rng.random(30) > 0.5,
            "kind": rng.integers(0, 5, 30).astype(np.int32)}
    out = vtk.read_vtk_xml(vtk.write_vtu(tmp_path / "a.vtu", pts, tets, data))
    assert np.array_equal(out["Points"], pts)
    assert np.array_equal(out["Cells/connectivity"], tets.ravel())
    assert np.array_equal(out["Cells/offsets"], 4 * np.arange(1, 13))
    assert (out["Cells/types"] == vtk.VTK_TETRA).all() and out["Cells/types"].dtype == np.uint8
    assert np.array_equal(out["PointData/velocity"], data["velocity"].astype(np.float32))
    assert np.array_equal(out["PointData/speed"], data["speed"].astype(np.float32))
    assert np.array_equal(out["PointData/mask"], data["mask"].astype(np.uint8))
    assert np.array_equal(out["PointData/kind"], data["kind"])
    assert out["_attrs"] == {"NumberOfPoints": "30", "NumberOfCells": "12"}
    head = (tmp_path / "a.vtu").read_bytes()[:2000]
    assert b'Vectors="velocity"' in head and b'Scalars="speed"' in head

    tri = rng.integers(0, 30, size=(7, 3))
    out = vtk.read_vtk_xml(vtk.write_vtp(tmp_path / "w.vtp", pts, triangles=tri, vertices=True,
                                         point_data={"node_type": np.arange(30)}))
    assert np.array_equal(out["Polys/connectivity"], tri.ravel())
    assert np.array_equal(out["Verts/connectivity"], np.arange(30))
    assert out["_attrs"]["NumberOfPolys"] == "7" and out["_attrs"]["NumberOfVerts"] == "30"
    with pytest.raises(ValueError, match="do not exist"):
        vtk.write_vtu(tmp_path / "b.vtu", pts, np.array([[0, 1, 2, 30]]))
    with pytest.raises(ValueError, match="point data"):
        vtk.write_vtu(tmp_path / "b.vtu", pts, tets, {"x": np.zeros(29)})

    import xml.etree.ElementTree as ET

    pvd = ET.parse(vtk.write_pvd(tmp_path / "s.pvd", [(12, "volume_t012.vtu"), (16, "volume_t016.vtu")]))
    assert [(d.get("timestep"), d.get("file")) for d in pvd.iter("DataSet")] == [("12", "volume_t012.vtu"),
                                                                              ("16", "volume_t016.vtu")]


# --- the fluid mesh --------------------------------------------------------------------------


def _two_tubes(gap=2e-4, n=2000):
    pos, faces, _ = tube()
    pos = pos[:-1].astype(np.float64)  # without the orphan node
    shift = np.array([2 * R + gap, 0, 0])
    both_pos = np.vstack([pos, pos + shift])
    both_faces = np.vstack([faces, faces + len(pos)])
    vol = tube_volume(5, n).astype(np.float64)
    pts = np.vstack([vol, vol + shift])
    d, f, b = geometry.project_to_surface(pts, both_pos, both_faces)
    _, vn, _ = geometry.fluid_normals(both_pos, both_faces, pts, d, f, b)
    return pts, d, both_pos, both_faces, vn, np.repeat([0, 1], len(vol))


def test_fluid_tetrahedra_fill_each_tube_and_never_join_them():
    from scipy.spatial import Delaunay

    pts, wd, pos, faces, vn, tube_id = _two_tubes()
    assert (tube_id[Delaunay(pts).simplices] != tube_id[Delaunay(pts).simplices[:, :1]]).any()  # plain Delaunay joins
    tets, info = tetmesh.fluid_tetrahedra(pts, wd, pos, faces, vn)
    assert (tube_id[tets] == tube_id[tets[:, :1]]).all()
    assert info["points_in_no_tetrahedron"] == 0
    assert info["removed_edge_through_or_outside_wall"] + info["removed_centroid_outside_wall"] > 0
    # Each tube's wall is a prism on a regular NT-gon. The kept tetrahedra never leave it, and fill all of it
    # but thin slivers at the facing walls, where the Delaunay tetrahedra ran across the 0.2 mm gap (it is
    # narrower than the wall nodes' spacing, 0.4 mm around and 1 mm along the tube).
    prism = 0.5 * NT * R**2 * np.sin(2 * np.pi / NT) * L
    assert info["wall_volume_m3"] == pytest.approx(2 * prism, rel=1e-6)
    assert 0.99 < info["volume_fraction"] <= 1 + 1e-6
    assert info["volume_m3"] == pytest.approx(info["volume_fraction"] * info["wall_volume_m3"])
    # Mirrored winding of one tube's triangles leaves the enclosed volume unchanged.
    flipped = faces.copy()
    flipped[: len(faces) // 2] = flipped[: len(faces) // 2][:, [0, 2, 1]]
    assert tetmesh.enclosed_volume(pos, flipped, vn) == pytest.approx(2 * prism, rel=1e-6)
    a = pts[tets[:, 0]]
    vol = np.abs(np.einsum("ij,ij->i", pts[tets[:, 1]] - a, np.cross(pts[tets[:, 2]] - a, pts[tets[:, 3]] - a))) / 6
    assert vol.min() > 0 and vol.sum() == pytest.approx(info["volume_m3"])


def test_seeds_stay_in_their_regions_and_the_neck_does_not_cross_a_wall():
    pts, wd, pos, faces, vn, tube_id = _two_tubes(gap=2e-4, n=4000)
    # The "sac": tube 0's points facing tube 1 in the middle third.
    sac = (tube_id == 0) & (pts[:, 0] > 0.3 * R) & (np.abs(pts[:, 2] - L / 2) < L / 6)
    band = 0.5e-3
    neck = paraview.neck_mask(pts, sac, band, pos, faces, vn)
    assert neck.any() and (tube_id[neck] == 0).all()  # tube 1 is 0.2 mm away, but behind two walls
    # Without the wall check tube 1 would be in the band.
    from scipy.spatial import cKDTree

    assert (cKDTree(pts[sac]).query(pts[tube_id == 1])[0] < band).any()
    idx, region, info = paraview.streamline_seeds(pts, sac, wd, pos, faces, vn, sac_seeds=12, neck_seeds=6,
                                                  neck_band=band, min_wall=0.2e-3)
    assert len(idx) == 18 and len(set(idx.tolist())) == 18
    assert (region == paraview.NECK).sum() == 6 and neck[idx[region == paraview.NECK]].all()
    assert (sac & ~neck)[idx[region == paraview.SAC]].all()
    assert (wd[idx] >= 0.2e-3).all()
    again, _, _ = paraview.streamline_seeds(pts, sac, wd, pos, faces, vn, sac_seeds=12, neck_seeds=6,
                                            neck_band=band, min_wall=0.2e-3)
    assert np.array_equal(idx, again)  # deterministic: the same seeds for every snapshot and field
    # Farthest-point sampling spreads them: no two seeds closer than a crowded random draw would put them.
    x = pts[idx[region == paraview.SAC]]
    d = np.linalg.norm(x[:, None] - x[None], axis=-1) + np.eye(len(x))
    assert d.min() > 0.5e-3


def test_field_errors_are_the_evaluation_metrics():
    rng = np.random.default_rng(1)
    true = rng.normal(size=(50, 4))
    pred = true + 0.1 * rng.normal(size=(50, 4))
    sac = np.arange(50) < 20
    m = paraview.field_errors(pred, true, sac)
    e = pred[:, :3] - true[:, :3]
    assert m["velocity_rel_l2"] == pytest.approx(np.linalg.norm(e) / np.linalg.norm(true[:, :3]))
    assert m["sac_velocity_rel_l2"] == pytest.approx(np.linalg.norm(e[sac]) / np.linalg.norm(true[sac, :3]))
    assert m["sac_velocity_mae"] == pytest.approx(np.linalg.norm(e[sac], axis=1).mean())
    assert m["sac_point_fraction"] == pytest.approx(0.4)
    assert m["sac_velocity_error_share"] == pytest.approx((e[sac] ** 2).sum() / (e**2).sum())


# --- the commands ----------------------------------------------------------------------------


def _runs(project):
    base = _tiny_run(project, "pv_base", normalization_path(project["split"]))
    cfg = _cfg(project, "pv_pair", steps=2, eval_every=2)
    trainer.train(cfg)
    trainer.evaluate_run(cfg.run_dir, part="val", device="cpu", num_workers=0)
    return base, cfg.run_dir


def test_paraview_export_and_case_ranking(project, tmp_path, caplog):
    base, pair = _runs(project)
    val = Split.load(project["split"]).ids("val")[0]
    case = ProcessedCase(project["out"] / val)
    out = tmp_path / "pv"
    argv = ["paraview", str(base), str(pair), "--case", val, "--snapshots", "2,1", "--labels", "baseline,pair",
            "--out", str(out), "--device", "cpu", "--num-workers", "0", "--sac-seeds", "8", "--neck-seeds", "4"]
    assert train_cli.main(argv) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["unseen"] and s["parts"] == {"baseline": "val", "pair": "val"} and s["snapshots"] == [1, 2]
    assert s["runs"]["pair"]["pair_source"] == 0 and s["runs"]["baseline"]["pair_source"] is None
    assert s["mesh"]["points_in_no_tetrahedron_off_wall"] == 0 and s["mesh"]["tetrahedra"] > case.num_points

    rows = list(csv.DictReader(open(out / "errors.csv")))
    assert [(r["label"], int(r["snapshot"])) for r in rows] == [
        ("baseline", 1), ("baseline", 2), ("pair", 1), ("pair", 2), ("persistence_src0", 1), ("persistence_src0", 2)]
    assert list(rows[0])[:10] == list(paraview.ROW_KEYS) + ["sac_velocity_rel_l2"]
    assert [r["lead"] for r in rows] == ["", "", "1", "2", "1", "2"]
    # The same numbers as `evaluate` for the same fields.
    for run, label in ((base, "baseline"), (pair, "pair")):
        ev = {int(r["snapshot"]): r for r in csv.DictReader(open(run / "eval_val_best.csv"))
              if r["case_id"] == val and r.get("source_snapshot", "0") == "0"}
        for r in rows:
            if r["label"] == label:
                e = ev[int(r["snapshot"])]
                for k in ("sac_velocity_rel_l2", "velocity_rel_l2", "pressure_centered_rel_l2"):
                    assert float(r[k]) == pytest.approx(float(e[k]), rel=1e-4, abs=1e-7), (label, k)

    vol = vtk.read_vtk_xml(out / "volume_t002.vtu")
    names = {k.split("/", 1)[1] for k in vol if k.startswith("PointData/")}
    assert names == {"velocity_cfd", "velocity_baseline", "velocity_pair", "velocity_error_baseline",
                     "velocity_error_pair", "pressure_cfd", "pressure_baseline", "pressure_pair",
                     "velocity_cfd_t000", "sac", "wall_distance"}
    assert np.array_equal(vol["Points"], np.asarray(case.coordinates))
    assert np.array_equal(vol["PointData/velocity_cfd"], np.asarray(case.solution[2, :, :3]))
    assert np.array_equal(vol["PointData/velocity_cfd_t000"], np.asarray(case.solution[0, :, :3]))
    assert np.array_equal(vol["PointData/sac"], case.sac_mask.astype(np.uint8))
    err = np.linalg.norm(vol["PointData/velocity_pair"] - vol["PointData/velocity_cfd"], axis=1)
    assert np.allclose(vol["PointData/velocity_error_pair"], err, atol=1e-6)
    sac = case.sac_mask
    e = vol["PointData/velocity_baseline"][sac].astype(np.float64) - vol["PointData/velocity_cfd"][sac]
    want = np.linalg.norm(e) / np.linalg.norm(vol["PointData/velocity_cfd"][sac].astype(np.float64))
    assert float(rows[1]["sac_velocity_rel_l2"]) == pytest.approx(want, rel=1e-5)
    tets = vol["Cells/connectivity"].reshape(-1, 4)
    assert len(tets) == s["mesh"]["tetrahedra"] and tets.max() < case.num_points

    seeds = list(csv.DictReader(open(out / "seeds.csv")))
    assert len(seeds) == 12 and s["seeds"]["seeds_in_no_tetrahedron"] == 0
    idx = np.array([int(r["point_index"]) for r in seeds])
    assert np.allclose([[float(r[c]) for c in "xyz"] for r in seeds], np.asarray(case.coordinates)[idx])
    assert sac[idx[[r["region"] == "0" for r in seeds]]].all()
    wall = vtk.read_vtk_xml(out / "wall.vtp")
    assert wall["Polys/connectivity"].size == 3 * len(case.wall_mesh()["faces"])
    assert "volume_t001.vtu" in (out / "volume.pvd").read_text()

    # A rerun reuses the mesh; --errors-only writes no ParaView files.
    caplog.set_level(logging.INFO)
    assert train_cli.main(argv + ["--snapshots", "3"]) == 0
    assert "tetrahedra from" in caplog.text and (out / "volume_t003.vtu").is_file()
    eo = tmp_path / "errors_only"
    assert train_cli.main(["paraview", str(base), str(pair), "--case", val, "--snapshots", "1", "--out", str(eo),
                           "--errors-only", "--device", "cpu", "--num-workers", "0"]) == 0
    assert (eo / "errors.csv").is_file() and not list(eo.glob("*.vtu")) and not (eo / "mesh.npz").exists()

    # Ranking from the evaluation CSVs.
    rank = tmp_path / "rank.csv"
    assert train_cli.main(["paraview-cases", str(base), str(pair), "--labels", "baseline,pair", "--out",
                           str(rank)]) == 0
    r = list(csv.DictReader(open(rank)))
    pairs_eval = {(x["case_id"], int(x["snapshot"])) for x in csv.DictReader(open(pair / "eval_val_best.csv"))}
    assert {(x["case_id"], int(x["snapshot"])) for x in r} == pairs_eval  # source 0 only, snapshot 0 not a target
    red = [float(x["reduction"]) for x in r]
    assert red == sorted(red, reverse=True) and [int(x["rank"]) for x in r] == list(range(1, len(r) + 1))
    x = r[0]
    assert float(x["reduction"]) == pytest.approx(float(x["baseline_sac_velocity_rel_l2"])
                                                  - float(x["pair_sac_velocity_rel_l2"]))
    assert train_cli.main(["paraview-cases", str(base), str(pair), "--snapshots", "2", "--out", str(rank)]) == 0
    assert {x["snapshot"] for x in csv.DictReader(open(rank))} == {"2"}


def test_paraview_refuses_bad_input(project, tmp_path):
    base = project["tmp"] / "runs" / "pv_base"
    if not base.is_dir():
        base = _tiny_run(project, "pv_base", normalization_path(project["split"]))
    val = Split.load(project["split"]).ids("val")[0]
    common = ["--device", "cpu", "--num-workers", "0", "--out", str(tmp_path / "x")]
    assert train_cli.main(["paraview", str(base), "--case", val, "--snapshots", "9"] + common) == 1
    assert train_cli.main(["paraview", str(base), "--case", val, "--labels", "a,b"] + common) == 1
    assert train_cli.main(["paraview", str(base), "--case", val, "--labels", "cfd"] + common) == 1
    assert train_cli.main(["paraview", str(base), "--case", "stable_99"] + common) == 1
    # A training case is exported, with a warning and unseen = false.
    train_id = Split.load(project["split"]).ids("train")[0]
    assert train_cli.main(["paraview", str(base), "--case", train_id, "--snapshots", "1",
                           "--errors-only"] + common) == 0
    assert json.loads((tmp_path / "x" / "summary.json").read_text())["unseen"] is False
