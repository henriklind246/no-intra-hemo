"""Tests of the directional features (directions.py, ``aneug directions``) and their use as inputs.

On the synthetic straight tube (test_geometry), along z with the inlet at
z = 0 and radius R, the true values are known: the wall-distance gradient
points radially inwards, the inlet geodesic's gradient is +z, the inlet
normal is +z, and the local diameter is about 2R (the wall is a 32-gon, so a
little less). The tests check those, the stage's files and rerun skipping,
the normalization and datasets with directional inputs, that rotation
augmentation turns the vector inputs with the coordinates, and training,
evaluation and rotated evaluation with them.
"""

import json

import numpy as np
import pytest

from src.data import cli, directions, layout, splits
from src.data.dataset import FullField, SampledPoints
from src.data.normalize import Normalization, normalization_path
from src.data.processed import ProcessedCase
from src.train import trainer
from src.train.config import TrainConfig
from src.train.symmetry import input_vectors, random_orthogonal, transform_inputs

from conftest import torch, write_case
from test_geometry import L, R, blood_from_points, tube, tube_volume, write_wall_files

pytest.importorskip("scipy")


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """Three tube cases with geometry and directional features, a 1/1/1 split, both normalizations."""
    tmp = tmp_path_factory.mktemp("directions")
    root = tmp / "aneug_flow"
    pos, faces, nt = tube()
    for i, fs in enumerate([(0.4, 0.6), (0.3, 0.7), (0.55, 0.45)]):
        d = write_case(root / "transient_data", f"stable_{i}", blood_from_points(tube_volume(i, n=6000), seed=i),
                       flow_split=f"{fs[0]} {fs[1]}\n")
        write_wall_files(d, pos, faces, nt, flow_split=fs)
    assert cli.main(["convert", "--root", str(root), "--all"]) == 0
    assert cli.main(["features", "--root", str(root), "--all"]) == 0
    assert cli.main(["directions", "--root", str(root), "--all"]) == 0
    out = root / "processed_data"
    split_path = splits.create_split(out, val=1 / 3, test=1 / 3, seed=0)
    args = ["normalization", "--root", str(root), "--split", str(split_path), "--ignore-outlets"]
    assert cli.main(args) == 0
    assert cli.main(args + ["--directional"]) == 0
    return {"root": root, "out": out, "split": split_path, "tmp": tmp}


def test_directional_features_on_a_tube(project):
    c = ProcessedCase(project["out"] / "stable_0")
    assert c.has_directions and layout.has_directions(c.path)
    f = np.asarray(c.directional_features, dtype=np.float64)
    assert f.shape == (c.num_points, 7) and np.isfinite(f).all()
    x = np.asarray(c.coordinates, dtype=np.float64)
    r = np.linalg.norm(x[:, :2], axis=1)
    mid = (x[:, 2] > 0.2 * L) & (x[:, 2] < 0.8 * L)
    inner = mid & (r > 0.2 * R) & (r < 0.85 * R)
    # Wall normal: unit length, radially inwards (also on the wall nodes, from the wall normals).
    assert np.allclose(np.linalg.norm(f[:, :3], axis=1), 1, atol=1e-5)
    inward = -x[:, :2] / np.maximum(r, 1e-30)[:, None]
    assert np.median((f[inner, :2] * inward[inner]).sum(1)) > 0.99
    on_wall = mid & (r > 0.99 * R)
    assert on_wall.any() and np.median((f[on_wall, :2] * inward[on_wall]).sum(1)) > 0.95
    # Inlet direction: +z with length about 1 along the tube (within a few degrees: graph distances
    # through a sparse random point cloud zig-zag; the real meshes are about 20 times denser).
    g = f[mid & (r < 0.85 * R), 3:6]
    angle = np.degrees(np.arccos(np.clip(g[:, 2] / np.linalg.norm(g, axis=1), -1, 1)))
    assert np.median(np.linalg.norm(g, axis=1)) == pytest.approx(1, abs=0.05)
    assert np.median(angle) < 5 and np.percentile(angle, 90) < 10
    # Local diameter: about the tube's, everywhere in the middle (the wall nodes too).
    q = f[mid, 6] / (2 * R)
    assert 0.9 < np.median(q) <= 1.0 and np.percentile(q, 5) > 0.6
    # Inlet normal: +z, into the fluid, given to every point.
    meta = c.directional
    assert np.allclose(meta["inlet_normal"], [0, 0, 1], atol=1e-6)
    d = c.directional_inputs(["local_diameter", "inlet_normal_z", "wall_normal_x"], np.arange(5))
    assert d.shape == (5, 3) and (d[:, 1] == 1).all() and np.array_equal(d[:, 0], f[:5, 6].astype(np.float32))
    with pytest.raises(KeyError):
        c.directional_inputs(["nope"])
    assert meta["checks"]["inlet_direction"]["points_without_fit"] == 0


def test_directions_rerun_skips_and_needs_geometry(project, caplog):
    root = project["root"]
    before = (project["out"] / "stable_0" / layout.DIRECTIONAL_METADATA_FILE).stat().st_mtime_ns
    assert cli.main(["directions", "--root", str(root), "stable_0"]) == 0
    assert (project["out"] / "stable_0" / layout.DIRECTIONAL_METADATA_FILE).stat().st_mtime_ns == before
    with pytest.raises(FileNotFoundError, match="geometry"):
        directions.directions_case(project["tmp"] / "nothing_here")
    assert directions.channels_for(["all"]) == list(directions.POINT_CHANNELS[:6]) + list(
        directions.CASE_CHANNELS) + ["local_diameter"]
    assert directions.channels_for(["local_diameter", "wall_normal"]) == ["wall_normal_x", "wall_normal_y",
                                                                          "wall_normal_z", "local_diameter"]
    with pytest.raises(ValueError):
        directions.channels_for(["sac"])


def test_normalization_and_datasets_with_directional_inputs(project):
    split = splits.Split.load(project["split"])
    plain = Normalization.load(normalization_path(project["split"]))
    path = normalization_path(project["split"], directional=True)
    assert path.name == f"{project['split'].stem}.directional.normalization.json"
    norm = Normalization.load(path)
    assert plain.directional_channels == [] and len(plain.input_channels) == 8
    assert len(norm.input_channels) == 18 and norm.input_channels[:8] == plain.input_channels
    assert norm.directional_scale[:9] == [1.0] * 9
    (train,) = split.ids("train")
    c = ProcessedCase(project["out"] / train)
    diam = np.asarray(c.directional_features[:, 6], dtype=np.float64)
    assert norm.directional_scale[9] == pytest.approx(np.sqrt((diam**2).mean()), rel=1e-5)
    item = SampledPoints(split, "train", project["out"], norm, points=50)[0]
    assert item["inputs"].shape == (50, 18)
    pts = item["points"]
    assert np.allclose(item["inputs"][:, 8:11], c.directional_features[pts, :3])
    assert np.allclose(item["inputs"][:, 17], c.directional_features[pts, 6] / norm.directional_scale[9])
    assert np.allclose(item["inputs"][:, :8], SampledPoints(split, "train", project["out"], plain, points=50)[0]["inputs"])
    full = FullField(split, "test", project["out"], norm, chunk=10_000)[0]
    assert full["inputs"].shape[1] == 18
    with pytest.raises(ValueError, match="directional"):
        norm.point_inputs(np.zeros((2, 3)), np.zeros((2, 5)))
    assert input_vectors(norm) == (0, 8, 11, 14)


def test_rotation_turns_the_vector_inputs(project):
    split = splits.Split.load(project["split"])
    norm = Normalization.load(normalization_path(project["split"], directional=True))
    x = torch.tensor(SampledPoints(split, "train", project["out"], norm, points=64)[0]["inputs"][None])
    R = torch.tensor(random_orthogonal(np.random.default_rng(0), 1, reflections=True), dtype=torch.float32)
    y = transform_inputs(x, R, input_vectors(norm))
    for i in (0, 8, 11, 14):
        assert torch.allclose(y[0, :, i:i + 3], x[0, :, i:i + 3] @ R[0].T, atol=1e-6)
    for i in (3, 4, 5, 6, 7, 17):  # distances and the local diameter do not change
        assert torch.equal(y[..., i], x[..., i])


class _InflowModel(torch.nn.Module):
    """Velocity = the inlet normal input: equivariant only if the inputs' vectors are rotated."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(()))

    def forward(self, inputs, flow_split, time):
        out = torch.cat([inputs[..., 14:17], inputs[..., 3:4]], -1)
        return out[:, None].expand(-1, time.shape[1], -1, -1) + self.dummy


def test_rotated_evaluation_with_vector_inputs_is_exact_for_an_equivariant_model(project):
    split = splits.Split.load(project["split"])
    norm = Normalization.load(normalization_path(project["split"], directional=True))
    ds = FullField(split, "test", project["out"], norm, chunk=700, snapshots=[1])
    R = random_orthogonal(np.random.default_rng(2), 2, reflections=True)
    _, _, sums = trainer.evaluate_transformed(_InflowModel(), ds, torch.device("cpu"), R, amp=False, num_workers=0)
    for dv2, v2, dp2, p2 in sums.values():
        assert dv2 <= 1e-10 * v2 and dp2 <= 1e-10 * p2


def test_training_with_directional_inputs_and_augmentation(project):
    cfg = TrainConfig(name="dir", out_dir=str(project["tmp"] / "runs"), data_root=str(project["out"]),
                      split=str(project["split"]),
                      normalization=str(normalization_path(project["split"], directional=True)),
                      model="linearno", width=16, depth=2, heads=4, scheduler="onecycle", lr=5e-4,
                      time_harmonics=2, points=64, batch_size=2, steps=4, eval_every=4, log_every=2,
                      checkpoint_every=4, num_workers=0, device="cpu", eval_chunk=500,
                      augment="rotation_reflection")
    res = trainer.train(cfg)
    assert res["status"] == "finished"
    ckpt = trainer.load_checkpoint(cfg.run_dir / "last.pt", torch.device("cpu"))
    assert ckpt["model_config"]["num_point_inputs"] == 18
    saved = json.loads((cfg.run_dir / "normalization.json").read_text())
    assert len(saved["directional_channels"]) == 10
    out = trainer.evaluate_run(cfg.run_dir, checkpoint="last", part="test", device="cpu", num_workers=0,
                               snapshot_stride=2, rotations=2)
    assert np.isfinite(out["equivariance"]["velocity_mean"]) and out["original"]["num_fields"] == 2


# --- local diameter near the wall ------------------------------------------------


def _diameter_setup(pos, faces, pts):
    from src.data import geometry

    d, f, b = geometry.project_to_surface(pts, pos, faces)
    _, vn, _ = geometry.fluid_normals(pos, faces, pts, d, f, b)
    wn, _ = directions.wall_normal(pts, pos, faces, f, b, vn)
    return d, wn


def _boundary_layer(rng, n, depths):
    """Points at the given depths below the middle of the tube's wall faces (exact wall distances)."""
    from test_geometry import NT

    j = rng.integers(0, NT, n)
    th = 2 * np.pi * (j + 0.5) / NT
    depth = rng.choice(depths, n)
    rr = R * np.cos(np.pi / NT) - depth
    z = rng.uniform(0.2 * L, 0.8 * L, n)
    return np.stack([rr * np.cos(th), rr * np.sin(th), z], -1), depth


def test_local_diameter_reaches_the_boundary_layer(monkeypatch):
    """CFD meshes stack points micrometres from the wall; their local diameter is still the vessel's."""
    pos, faces, _ = tube()
    pos = pos[:-1].astype(np.float64)
    rng = np.random.default_rng(0)
    bl, depth = _boundary_layer(rng, 1500, [2e-6, 1e-5, 3e-5, 1e-4])
    pts = np.vstack([tube_volume(0, n=20000).astype(np.float64), bl])
    is_bl = np.arange(len(pts)) >= len(pts) - len(bl)
    d, wn = _diameter_setup(pos, faces, pts)
    assert np.allclose(d[is_bl], depth, rtol=0, atol=1e-8)  # float32 wall vertices
    diam, info = directions.local_diameter(pts, d, wn)
    assert np.percentile(diam[is_bl], 1) > 0.93 * 2 * R and diam.max() <= 2 * R
    assert info["points_in_no_ball"] < 0.005 * len(pts) and info["margin_memberships_per_point"] > 0
    # Without the margin, the thinned balls miss much of the boundary layer (what the margin is for).
    monkeypatch.setattr(directions, "BALL_MARGIN", 0.0)
    _, bare = directions.local_diameter(pts, d, wn)
    assert bare["points_in_no_ball"] > 10 * max(info["points_in_no_ball"], 1) and bare["points_in_no_ball"] > 0.5 * is_bl.sum()


def test_local_diameter_does_not_leak_across_a_thin_wall():
    """A narrow tube 0.05 mm from a wide one, closer than the wide balls' margin (0.2 mm): its points
    must keep their own diameter."""
    pos, faces, _ = tube()
    pos, faces = pos[:-1].astype(np.float64), faces
    small = np.array([0.5, 0.5, 1.0])
    shift = np.array([R + R / 2 + 5e-5, 0, 0])
    both_pos = np.vstack([pos, pos * small + shift])
    both_faces = np.vstack([faces, faces + len(pos)])
    vol = tube_volume(3, n=4000).astype(np.float64)
    pts = np.vstack([vol, vol * small + shift])
    narrow = np.arange(len(pts)) >= len(vol)
    d, wn = _diameter_setup(both_pos, both_faces, pts)
    diam, info = directions.local_diameter(pts, d, wn)
    assert diam[narrow].max() <= 2 * (R / 2) * 1.001
    assert np.median(diam[~narrow]) > 0.9 * 2 * R
    # The cheap neighbour edges never join the tubes, although plain nearest neighbours would.
    edges, einfo = directions.wall_side_edges(pts, d, wn)
    assert (narrow[edges[:, 0]] == narrow[edges[:, 1]]).all() and einfo["edges_removed_behind_wall"] > 0
    from scipy.spatial import cKDTree

    _, nn = cKDTree(pts).query(pts, k=17)
    assert (narrow[nn] != narrow[:, None]).any()


def test_diameter_only_patch_equals_a_full_recompute(project):
    """A case from version 1 (stale diameters): --diameter-only fixes it in place, exactly as a full
    recompute would, and leaves the other channels alone."""
    case_dir = project["out"] / "stable_1"
    path, marker = case_dir / layout.DIRECTIONAL_FEATURES_FILE, case_dir / layout.DIRECTIONAL_METADATA_FILE
    full = np.load(path).copy()
    meta = json.loads(marker.read_text())
    stale = full.copy()
    stale[:, 6] = 1e-5
    np.save(path, stale)
    marker.write_text(json.dumps({**meta, "directions_version": 1}))
    assert not layout.has_directions(case_dir)
    root = project["root"]
    assert cli.main(["directions", "--root", str(root), "--diameter-only", "stable_1"]) == 0
    patched = np.load(path)
    assert np.array_equal(patched, full)
    new = json.loads(marker.read_text())
    assert layout.has_directions(case_dir) and new["local_diameter_patched"]["from_version"] == 1
    assert new["feature_stats"] == meta["feature_stats"] and new["inlet_normal"] == meta["inlet_normal"]
    # Current cases are skipped; a case without directional features cannot be patched.
    before = marker.stat().st_mtime_ns
    assert cli.main(["directions", "--root", str(root), "--diameter-only", "stable_1"]) == 0
    assert marker.stat().st_mtime_ns == before
    with pytest.raises(FileNotFoundError, match="no directional features"):
        directions.patch_local_diameter(project["tmp"] / "nothing_here")
