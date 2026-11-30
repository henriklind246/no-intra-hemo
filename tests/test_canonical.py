"""Tests of the canonical orientation (canonical.py, ``aneug normalization --canonical``).

The key test uses a twin: a tube case and an exact rotated copy of it (volume
points, wall mesh and velocity all turned by the same random rotation R0
about the origin). In the canonical frame the two must be the same case: the
same rotation into it up to R0, the same inputs and targets, and a trained
model's predictions for the copy must be R0 times those for the original.
Also: the frame on the plain tube, the fallbacks when the sac lies straight
ahead of the inlet, the normalization file, and vector inputs rotating too.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.data import cli, layout, splits
from src.data.canonical import MIN_ANGLE_DEG, canonical_rotation, rule_angles
from src.data.dataset import FullField
from src.data.normalize import Normalization, normalization_path
from src.data.processed import ProcessedCase
from src.train import trainer
from src.train.analysis import _Run
from src.train.config import TrainConfig

from conftest import torch, write_case
from test_geometry import L, blood_from_points, tube, tube_volume, write_wall_files

pytest.importorskip("scipy")

R0 = np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]])  # a rotation (det +1)


def _make_exact_twin(a, b):
    """Give the copy the original's scalar features and its vector features rotated by R0. The geometry
    stage itself differs at a handful of wall points between the copies (the sac seed test tips the other
    way under rounding), which has nothing to do with the canonical frame."""
    np.save(b / layout.GEOMETRY_FEATURES_FILE, np.load(a / layout.GEOMETRY_FEATURES_FILE))
    d = np.load(a / layout.DIRECTIONAL_FEATURES_FILE).astype(np.float64)
    d[:, 0:3], d[:, 3:6] = d[:, 0:3] @ R0.T, d[:, 3:6] @ R0.T
    np.save(b / layout.DIRECTIONAL_FEATURES_FILE, d.astype(np.float32))
    ma = json.loads((a / layout.DIRECTIONAL_METADATA_FILE).read_text())
    mb = json.loads((b / layout.DIRECTIONAL_METADATA_FILE).read_text())
    mb["inlet_normal"] = (R0 @ np.asarray(ma["inlet_normal"])).tolist()
    (b / layout.DIRECTIONAL_METADATA_FILE).write_text(json.dumps(mb))


def _rotated_blood(points, R, seed):
    blood = blood_from_points((points @ R.T).astype(np.float32), seed=seed)
    base = blood_from_points(points, seed=seed)
    u = np.concatenate([base[f"{a}_velocity"].numpy() for a in "xyz"], axis=-1) @ R.T
    for j, a in enumerate("xyz"):
        blood[f"{a}_velocity"] = torch.from_numpy(np.ascontiguousarray(u[..., j:j + 1], dtype=np.float32))
    blood["absolute_pressure"] = base["absolute_pressure"]
    return blood


@pytest.fixture(scope="module")
def twins(tmp_path_factory):
    """stable_0 a tube, stable_1 its exact copy rotated by R0, stable_2 another tube; all stages, 1/1/1 split,
    plain, canonical and directional + canonical normalizations."""
    assert np.allclose(R0 @ R0.T, np.eye(3)) and np.isclose(np.linalg.det(R0), 1)
    tmp = tmp_path_factory.mktemp("canonical")
    root = tmp / "aneug_flow"
    pos, faces, nt = tube()
    pts = tube_volume(0, n=3000)
    for i, (blood, wall) in enumerate([(blood_from_points(pts, seed=0), pos),
                                       (_rotated_blood(pts, R0, 0), (pos @ R0.T).astype(np.float32)),
                                       (blood_from_points(tube_volume(2, n=3000), seed=2), pos)]):
        d = write_case(root / "transient_data", f"stable_{i}", blood)
        write_wall_files(d, wall, faces, nt)
    for stage in ("convert", "features", "directions"):
        assert cli.main([stage, "--root", str(root), "--all"]) == 0
    out = root / "processed_data"
    _make_exact_twin(out / "stable_0", out / "stable_1")
    split_path = splits.create_split(out, val=1 / 3, test=1 / 3, seed=0)
    base = ["normalization", "--root", str(root), "--split", str(split_path), "--ignore-outlets"]
    assert cli.main(base) == 0
    assert cli.main(base + ["--canonical"]) == 0
    assert cli.main(base + ["--canonical", "--directional"]) == 0
    return {"root": root, "out": out, "split": split_path, "tmp": tmp}


def _case(t, i):
    return ProcessedCase(t["out"] / f"stable_{i}")


def test_canonical_frame_of_a_tube(twins):
    c = _case(twins, 0)
    # The sac is 10 mm downstream and 2 mm to the side: only about 11 degrees off the inlet axis, too close
    # to fix x reliably; the two outlets (side by side at the far end) are 90 degrees off it.
    angles = rule_angles(c)
    assert angles["sac"] < MIN_ANGLE_DEG and angles["outlets"] == pytest.approx(90, abs=1)
    R, info = canonical_rotation(c, "outlets")
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
    assert np.allclose(R @ [0, 0, 1], [0, 0, 1], atol=1e-6)  # the inlet normal is +z already
    b = c.geometry["checks"]["boundaries"]
    v = R @ (np.asarray(b["outlet3"]["centroid"]) - np.asarray(b["outlet4"]["centroid"]))
    assert v[0] > 0 and abs(v[1]) < 1e-6 * np.linalg.norm(v)  # outlet 3 lies towards +x of outlet 4
    assert info["x_axis_from"] == "outlets"
    # Asked for the sac, it falls back to the next rule, and says so.
    R2, info2 = canonical_rotation(c, "sac")
    assert info2["x_axis_from"] == "outlets" and info2["angle_deg"] < MIN_ANGLE_DEG and np.allclose(R2, R)


@pytest.mark.parametrize("rule", ["outlets", "sac"])
def test_the_rotated_twin_has_the_same_frame(twins, rule):
    Ra, _ = canonical_rotation(_case(twins, 0), rule)
    Rb, _ = canonical_rotation(_case(twins, 1), rule)
    assert np.allclose(Rb @ R0, Ra, atol=1e-5)


def _items(twins, norm_path, i):
    split = splits.Split.load(twins["split"])
    norm = Normalization.load(norm_path)
    cid = f"stable_{i}"
    part = next(p for p in ("train", "val", "test") if cid in split.ids(p))
    return FullField(split, part, twins["out"], norm, chunk=100_000, snapshots=[0, 2], cases=[cid])


@pytest.mark.parametrize("which", ["canonical", "directional_canonical"])
def test_twins_are_the_same_case_in_the_canonical_frame(twins, which):
    path = normalization_path(twins["split"], directional=which.startswith("directional"), canonical=True)
    a, b = _items(twins, path, 0), _items(twins, path, 1)
    for k in range(len(a)):
        x, y = a[k], b[k]
        assert np.allclose(x["inputs"], y["inputs"], atol=1e-5), k
        assert np.allclose(x["targets"], y["targets"], atol=1e-5), k
    # In their own frames they differ.
    a, b = _items(twins, normalization_path(twins["split"]), 0), _items(twins, normalization_path(twins["split"]), 1)
    assert not np.allclose(a[0]["inputs"][:, :3], b[0]["inputs"][:, :3], atol=1e-3)


def test_canonical_normalization_file(twins):
    path = normalization_path(twins["split"], canonical=True)
    assert path.name == f"{twins['split'].stem}.canonical.normalization.json"
    norm = Normalization.load(path)
    assert norm.canonical_frame and not Normalization.load(normalization_path(twins["split"])).canonical_frame
    assert norm.canonical_axis == "outlets"  # well-conditioned on the training case, unlike "sac"
    assert norm.source["canonical"]["x_axis_from_all_cases"] == {"outlets": 3}
    assert norm.source["canonical"]["fallback_cases"] == []
    rules = norm.source["canonical_axis_rules_on_training_cases"]
    assert rules["outlets"]["well_conditioned"] == 1 and rules["sac"]["well_conditioned"] == 0
    split = splits.Split.load(twins["split"])
    (train,) = split.ids("train")
    x = np.asarray(_case(twins, int(train.split("_")[1])).coordinates, dtype=np.float64)
    assert norm.coordinate_scale >= np.linalg.norm(x, axis=1).max() * (1 - 1e-6)
    for i in range(3):
        inputs = _items(twins, path, i)[0]["inputs"]
        assert np.abs(inputs[:, :3]).max() <= 1 + 1e-5
    both = Normalization.load(normalization_path(twins["split"], directional=True, canonical=True))
    assert both.canonical_frame and len(both.input_channels) == 18


def _fake_case(sac, outlet3, outlet4, normal=(0.0, 0.0, 1.0)):
    pos = np.array([sac, sac], dtype=np.float32)
    return SimpleNamespace(
        directional={"inlet_normal": list(normal)},
        geometry={"checks": {"boundaries": {"inlet": {"centroid": [0.0, 0.0, 0.0]},
                                            "outlet3": {"centroid": list(outlet3)},
                                            "outlet4": {"centroid": list(outlet4)}}}},
        wall_mesh=lambda: {"pos": pos, "node_type": np.array([1, 1])})


def test_rules_and_fallbacks():
    # Sac 5.7 deg off the axis: rule "sac" falls back to "outlets" (outlet 3 at +x of outlet 4).
    case = _fake_case([0.0, 0.1, 1.0], [1.0, 0.0, 3.0], [-1.0, 0.0, 3.0])
    R, info = canonical_rotation(case, "sac")
    assert info["x_axis_from"] == "outlets" and np.allclose(R[0], [1, 0, 0]) and np.allclose(R[2], [0, 0, 1])
    # Everything straight ahead: a coordinate axis, still a proper rotation.
    R, info = canonical_rotation(_fake_case([0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]), "outlets")
    assert info["x_axis_from"] == "axis" and np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
    # 45 deg: the sac decides.
    R, info = canonical_rotation(_fake_case([0.0, 1.0, 1.0], [1.0, 0.0, 3.0], [-1.0, 0.0, 3.0]), "sac")
    assert info["x_axis_from"] == "sac" and np.allclose(R[0], [0, 1, 0])
    with pytest.raises(ValueError):
        canonical_rotation(case, "neck")


def test_a_trained_model_predicts_the_twin_rotated(twins):
    cfg = TrainConfig(name="canon", out_dir=str(twins["tmp"] / "runs"), data_root=str(twins["out"]),
                      split=str(twins["split"]), normalization=str(normalization_path(twins["split"], canonical=True)),
                      model="linearno", width=16, depth=2, heads=4, scheduler="onecycle", lr=5e-4, time_harmonics=2,
                      points=64, batch_size=2, steps=4, eval_every=4, log_every=2, checkpoint_every=4,
                      num_workers=0, device="cpu", eval_chunk=1000)
    assert trainer.train(cfg)["status"] == "finished"
    run = _Run(cfg.run_dir, "last", torch.device("cpu"))
    pa = run.predict(twins["out"], "stable_0", [0, 2], torch.device("cpu"), chunk=1000, num_workers=0)
    pb = run.predict(twins["out"], "stable_1", [0, 2], torch.device("cpu"), chunk=1000, num_workers=0)
    rel = lambda d, ref: np.linalg.norm(d) / np.linalg.norm(ref)
    assert rel(pb[..., :3] - pa[..., :3] @ R0.T, pa[..., :3]) < 1e-4
    assert rel(pb[..., 3] - pa[..., 3], pa[..., 3]) < 1e-4
    # Evaluation in the canonical frame gives the twins the same errors.
    out = trainer.evaluate_run(cfg.run_dir, checkpoint="last", part="test", device="cpu", num_workers=0)
    assert np.isfinite(out["velocity_rel_l2"])
