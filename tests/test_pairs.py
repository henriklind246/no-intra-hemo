"""Tests of the source-target pair formulation: the pair sets and rollout
chains (src/data/pairs.py), the pair model (src/models/pair_linearno.py:
exact chunked evaluation, permutation equivariance, the residual output,
conditioning on both phases), the datasets (the source is the field at the
source snapshot at the same points), ``PairMetrics``, and end to end on the
synthetic tube cases: training, exact resumption with rotation augmentation
(the source velocity rotates with the target's), one-step and rollout
evaluation with the persistence reference, and ``analyze`` / ``wss`` of a
pair run, whose source snapshot is the given CFD field. The lead-time
curriculum: its stages, its keys, and exact resumption of a run trained
with it.
"""

import csv
import itertools
import json
import os
import signal

import numpy as np
import pytest

from src.data import cli, layout
from src.data.normalize import Normalization, normalization_path
from src.data.pairs import (CurriculumSampler, PairField, SampledPairs, curriculum_key, eval_pairs, lead, pair_list,
                             pair_valid, rollout_pairs)
from src.data.processed import ProcessedCase
from src.data.splits import Split
from src.models import build_model, is_pair_model, predict_pair_field
from src.train import cli as train_cli
from src.train import trainer
from src.train.config import TrainConfig
from src.train.metrics import PairMetrics

from conftest import torch
from test_directions import project  # noqa: F401  (three tube cases, 1/1/1 split, plain and directional)
from test_geometry import tube

pytest.importorskip("scipy")


def _cfg(project, name, **kw):
    d = dict(name=name, out_dir=str(project["tmp"] / "runs"), data_root=str(project["out"]),
             split=str(project["split"]), model="pair_linearno", width=16, depth=2, heads=4, time_harmonics=2,
             points=48, batch_size=2, steps=6, warmup_steps=2, eval_every=3, log_every=2, checkpoint_every=2,
             num_workers=0, device="cpu", eval_chunk=700)
    d.update(kw)
    return TrainConfig(**d)


# --- pair sets -------------------------------------------------------------------


def test_pair_sets_and_rollout_chains():
    assert len(pair_list(80, "forward")) == 3160 and len(pair_list(80, "all")) == 6320
    p = pair_list(4, "forward")
    assert p.tolist() == [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    assert (pair_list(4, "all")[:, 0] != pair_list(4, "all")[:, 1]).all()
    assert pair_valid(3, 1, "all") and not pair_valid(3, 1, "forward") and not pair_valid(2, 2, "all")
    assert eval_pairs([0, 2], [0, 1, 2, 3], 4, "forward") == [(0, 1), (0, 2), (0, 3), (2, 3)]
    assert eval_pairs([2], [0, 2], 4, "all") == [(2, 0)]
    assert rollout_pairs(0, 20, 80, "forward") == [(0, 20), (20, 40), (40, 60)]
    assert rollout_pairs(70, 20, 80, "all") == [(70, 10), (10, 30), (30, 50)]
    assert rollout_pairs(1, 1, 4, "all") == [(1, 2), (2, 3), (3, 0)]
    with pytest.raises(ValueError, match="no valid"):
        eval_pairs([3], [0, 1, 2], 4, "forward")
    with pytest.raises(ValueError, match="outside"):
        eval_pairs([4], [0], 4, "all")
    with pytest.raises(ValueError, match="no forward rollout"):
        rollout_pairs(3, 1, 4, "forward")
    with pytest.raises(ValueError):
        pair_list(4, "backward")
    with pytest.raises(ValueError, match="pair_mode"):
        TrainConfig(pair_mode="cyclic")
    with pytest.raises(ValueError, match="pair_eval_sources"):
        TrainConfig(pair_eval_sources="a,b")


# --- model -----------------------------------------------------------------------


def _randomize(m):
    g = torch.Generator().manual_seed(1)
    params = list(m.modulation.parameters()) + list(m.final_modulation.parameters())
    params += list(m.geometry_encoder[-1].parameters()) + [b.modulation_table for b in m.blocks]
    for p in params:
        p.data = torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.1


def test_pair_linearno_is_exact_in_chunks_equivariant_and_residual():
    torch.manual_seed(0)
    m = build_model("pair_linearno", n_hidden=32, n_layers=3, n_head=4).double().eval()
    assert is_pair_model("pair_linearno") and not is_pair_model("linearno")
    _randomize(m)
    d = dict(dtype=torch.float64)
    x, fs, src = torch.randn(2, 60, 8, **d), torch.randn(2, 2, **d), torch.randn(2, 60, 4, **d)
    t, ts = torch.rand(2, 3, **d), torch.rand(2, **d)
    y = m(x, fs, t, src, ts)
    assert y.shape == (2, 3, 60, 4)
    cuts = [(0, 7), (7, 41), (41, 60)]
    chunks = predict_pair_field(m, [x[:, a:b] for a, b in cuts], fs, t, [src[:, a:b] for a, b in cuts], ts)
    assert torch.allclose(torch.cat(chunks, 2), y, atol=1e-12)  # global attention over all chunks
    perm = torch.randperm(60)
    assert torch.allclose(m(x[:, perm], fs, t, src[:, perm], ts), y[:, :, perm], atol=1e-12)
    assert torch.allclose(m(x, fs, t + 1.0, src, ts + 1.0), y, atol=1e-10)  # periodic phases
    assert not torch.allclose(m(x, fs, t, src, ts + 0.3), y, atol=1e-6)  # the source phase matters
    assert not torch.allclose(m(x, fs, t, src * 1.1, ts), y, atol=1e-6)  # the source field matters
    # Each target time of an item is the same as on its own.
    assert torch.allclose(m(x, fs, t[:, 1:2], src, ts), y[:, 1:2], atol=1e-12)
    again = build_model("pair_linearno", **m.config)
    again.load_state_dict(m.state_dict())
    assert torch.allclose(again.double().eval()(x, fs, t, src, ts), y)
    # Residual: a zero output layer predicts persistence; without the residual, zero.
    out = m.blocks[-1].out
    torch.nn.init.zeros_(out.weight), torch.nn.init.zeros_(out.bias)
    assert torch.equal(m(x, fs, t, src, ts), src[:, None].expand(-1, 3, -1, -1))
    plain = build_model("pair_linearno", **{**m.config, "residual": False}).double()
    torch.nn.init.zeros_(plain.blocks[-1].out.weight), torch.nn.init.zeros_(plain.blocks[-1].out.bias)
    assert torch.equal(plain(x, fs, t, src, ts), torch.zeros_like(y))


def test_pair_linearno_checkpointing_is_exact():
    torch.manual_seed(0)
    m = build_model("pair_linearno", n_hidden=16, n_layers=2, n_head=4)
    _randomize(m)
    m.train()
    x, fs, t, src, ts = torch.randn(1, 20, 8), torch.randn(1, 2), torch.rand(1, 2), torch.randn(1, 20, 4), torch.rand(1)
    grads = []
    for ckpt in (True, False):
        m.zero_grad()
        m.checkpoint_blocks = ckpt
        m(x, fs, t, src, ts).square().sum().backward()
        grads.append([p.grad.clone() for p in m.parameters()])
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*grads))


# --- datasets --------------------------------------------------------------------


def _norm(project, directional=False):
    return Normalization.load(normalization_path(project["split"], directional=directional))


def test_sampled_pairs_items(project):
    split = Split.load(project["split"])
    ds = SampledPairs(split, "train", project["out"], _norm(project), points=40, seed=3)
    T = ds.num_snapshots
    assert T == 4 and len(ds) == 6 and ds.pairs_per_case == 6
    assert len(SampledPairs(split, "train", project["out"], _norm(project), mode="all", points=8)) == 12
    case = ProcessedCase(project["out"] / ds.case_ids[0])
    norm = _norm(project)
    for j, (s, t) in enumerate(ds.pairs):
        item = ds[(0, j)]
        pts = item["points"]
        assert item["source_snapshot"] == s and item["snapshots"].tolist() == [t]
        assert item["inputs"].shape == (40, 8) and item["targets"].shape == (1, 40, 4)
        assert np.allclose(item["source"], norm.targets(np.asarray(case.solution[s])[pts]))
        assert np.allclose(item["targets"][0], norm.targets(np.asarray(case.solution[t])[pts]))
        assert item["source_time"] == pytest.approx(s / T) and item["time"][0] == pytest.approx(t / T)
    a, b = ds[(0, 2)], ds[(0, 2)]
    assert all(np.array_equal(a[k], b[k]) for k in a)  # depends only on (seed, epoch, index)
    assert not np.array_equal(ds[(1, 2)]["points"], a["points"])
    # Several targets of the same source: the pair's, then other valid ones (or itself again).
    many = SampledPairs(split, "train", project["out"], norm, points=16, snapshots=3, seed=0)
    for j, (s, t) in enumerate(many.pairs):
        item = many[(0, j)]
        assert item["snapshots"][0] == t and len(item["snapshots"]) == 3
        assert all(pair_valid(s, int(u), "forward") for u in item["snapshots"])
    batch = torch.utils.data.default_collate([ds[(0, 0)], ds[(0, 1)]])
    assert batch["source"].shape == (2, 40, 4) and batch["source_time"].shape == (2,)


def test_pair_field_chunks_and_origins(project):
    split = Split.load(project["split"])
    norm = _norm(project)
    ds = PairField(split, "val", project["out"], norm, pairs=[(0, 2), (2, 3)], origins=[0, 0], chunk=1000)
    case = ProcessedCase(project["out"] / ds.case_ids[0])
    n = case.num_points
    per_pair = -(-n // 1000)
    assert len(ds) == 2 * per_pair
    first = [ds[i] for i in range(per_pair)]
    assert np.allclose(np.concatenate([c["source"] for c in first]), norm.targets(np.asarray(case.solution[0])))
    assert np.allclose(np.concatenate([c["targets"][0] for c in first]), norm.targets(np.asarray(case.solution[2])))
    assert all(int(c["origin"]) == 0 and c["sac"].shape == (len(c["points"]),) for c in first)
    assert int(ds[per_pair]["origin"]) == 0 and int(ds[per_pair]["source_snapshot"]) == 2
    assert int(PairField(split, "val", project["out"], norm, pairs=[(2, 3)])[0]["origin"]) == 2
    with pytest.raises(ValueError, match="outside"):
        PairField(split, "val", project["out"], norm, pairs=[(0, 4)])


def test_pair_metrics_keep_sources_apart():
    m = PairMetrics(["a"], [1.0, 1.0, 1.0, 1.0], num_snapshots=4)
    target = torch.ones(1, 1, 5, 4)
    target[..., 3] = torch.arange(5.0)  # a pressure that varies, so the centered pressure error is defined
    for source, err in ((0, 0.1), (1, 0.3)):
        m.update(target + err, target, torch.tensor([0]), torch.tensor([[2]]), source=torch.tensor([source]))
    rows = m.fields()
    assert [(r["source_snapshot"], r["snapshot"], r["lead"]) for r in rows] == [(0, 2, 2), (1, 2, 1)]
    assert rows[0]["velocity_rel_l2"] == pytest.approx(0.1) and rows[1]["velocity_rel_l2"] == pytest.approx(0.3)
    s = m.summary()
    assert s["num_fields"] == 2 and set(s["per_lead"]) == {1, 2} and set(s["per_source"]) == {0, 1}
    assert s["per_lead"][1]["velocity_rel_l2"] == pytest.approx(0.3)
    with pytest.raises(ValueError):
        m.update(target, target, torch.tensor([0]), torch.tensor([[2]]))


# --- training and evaluation -------------------------------------------------------


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_train_and_evaluate_a_pair_run(project):
    cfg = _cfg(project, "pair_basic")
    res = trainer.train(cfg)
    run = cfg.run_dir
    assert res["status"] == "finished" and res["step"] == 6
    evals = [r for r in read_jsonl(run / "metrics.jsonl") if "val" in r]
    assert [r["step"] for r in evals] == [3, 6]
    assert all(r["val"]["num_fields"] == 1 and np.isfinite(r["val"]["score"]) for r in evals)  # (0, 2)
    ckpt = trainer.load_checkpoint(run / "best.pt", torch.device("cpu"))
    assert ckpt["model_name"] == "pair_linearno" and ckpt["model_config"]["residual"] is True

    one = trainer.evaluate_run(run, part="test", device="cpu", num_workers=0)
    assert one["formulation"] == "pair" and one["sources"] == [0] and one["num_fields"] == 3
    assert set(one["per_lead"]) == {1, 2, 3} and set(one["persistence"]["per_lead"]) == {1, 2, 3}
    assert 0 < one["persistence"]["velocity_rel_l2"] and np.isfinite(one["velocity_rel_l2"])
    rows = list(csv.DictReader(open(run / "eval_test_best.csv")))
    assert [(r["source_snapshot"], r["snapshot"], r["lead"]) for r in rows] == [("0", "1", "1"), ("0", "2", "2"),
                                                                                  ("0", "3", "3")]
    two = trainer.evaluate_run(run, part="test", device="cpu", num_workers=0, sources=[0, 1], chunk=97)
    assert two["num_fields"] == 5 and (run / "eval_test_best_src0-1.json").is_file()
    assert two["per_source"][0]["velocity_rel_l2"] == pytest.approx(one["velocity_rel_l2"], rel=1e-4)  # chunking

    roll = trainer.evaluate_run(run, part="test", device="cpu", num_workers=0, rollout=1)
    assert (run / "eval_test_best_rollout1_src0.json").is_file() and roll["num_fields"] == 3
    # The first step is the one-step prediction; later steps start from the model's own prediction.
    assert roll["per_lead"][1]["velocity_rel_l2"] == pytest.approx(one["per_lead"][1]["velocity_rel_l2"], rel=1e-5)
    assert roll["per_lead"][3]["velocity_rel_l2"] != pytest.approx(one["per_lead"][3]["velocity_rel_l2"], rel=1e-6)
    # Persistence of a rollout is the origin's field, the last true one: the one-step persistence from it.
    for k in (1, 2, 3):
        assert roll["persistence"]["per_lead"][k]["velocity_rel_l2"] == pytest.approx(
            one["persistence"]["per_lead"][k]["velocity_rel_l2"], rel=1e-6)
    roll97 = trainer.evaluate_run(run, part="test", device="cpu", num_workers=0, rollout=1, chunk=97)
    assert roll97["per_lead"][3]["velocity_rel_l2"] == pytest.approx(roll["per_lead"][3]["velocity_rel_l2"],
                                                                      rel=1e-4)
    assert train_cli.main(["evaluate", str(run), "--part", "val", "--device", "cpu", "--num-workers", "0",
                           "--rollout", "2", "--sources", "0,1"]) == 0
    assert (run / "eval_val_best_rollout2_src0-1.json").is_file()
    with pytest.raises(ValueError, match="rotations"):
        trainer.evaluate_run(run, part="test", device="cpu", num_workers=0, rotations=2)

    direct = _cfg(project, "direct_for_pairs", model="linearno", steps=2, eval_every=2)
    trainer.train(direct)
    with pytest.raises(ValueError, match="not a pair run"):
        trainer.evaluate_run(direct.run_dir, part="test", device="cpu", num_workers=0, rollout=1)


def test_all_mode_and_several_targets_per_item(project):
    cfg = _cfg(project, "pair_all", pair_mode="all", snapshots_per_item=2, residual=False, pair_eval_sources="3",
               steps=2, eval_every=2)
    assert trainer.train(cfg)["status"] == "finished"
    out = trainer.evaluate_run(cfg.run_dir, part="test", device="cpu", num_workers=0)
    assert out["sources"] == [3] and out["num_fields"] == 3 and set(out["per_lead"]) == {1, 2, 3}  # 3 -> 0, 1, 2


@pytest.mark.parametrize("variant", ["augmented", "curriculum"])
def test_interrupted_pair_run_resumes_exactly(project, monkeypatch, variant):
    norm = str(normalization_path(project["split"], directional=True))
    extra = dict(augment="rotation_reflection", normalization=norm, steps=8, eval_every=100)
    if variant == "curriculum":
        extra = dict(steps=8, eval_every=100, curriculum_steps=4, curriculum_stages=2)
    straight = _cfg(project, f"pair_straight_{variant}", **extra)
    assert trainer.train(straight)["step"] == 8
    if variant == "curriculum":
        # Stage 0 (steps 1-2) draws lead 1 only (of leads 1-3), stage 1 (steps 3-4) up to 3, then all.
        recs = [r for r in read_jsonl(straight.run_dir / "metrics.jsonl") if "loss" in r]
        assert [(r["step"], r["max_lead"]) for r in recs] == [(2, 1), (4, 3), (6, 3), (8, 3)]

    real = trainer.loss_fn

    def interrupting(cfg, device):
        f, calls = real(cfg, device), [0]

        def g(pred, target):
            calls[0] += 1
            if calls[0] == 3:
                os.kill(os.getpid(), signal.SIGTERM)
            return f(pred, target)
        return g

    monkeypatch.setattr(trainer, "loss_fn", interrupting)
    cfg = _cfg(project, f"pair_interrupted_{variant}", **extra)
    cfg_file = project["tmp"] / f"cfg_pair_{variant}.json"
    cfg_file.write_text(json.dumps(cfg.to_dict()))
    assert train_cli.main(["train", "--config", str(cfg_file)]) == train_cli.EXIT_INTERRUPTED
    monkeypatch.setattr(trainer, "loss_fn", real)
    assert train_cli.main(["resume", str(cfg.run_dir)]) == 0
    a = trainer.load_checkpoint(straight.run_dir / "last.pt", torch.device("cpu"))["model"]
    b = trainer.load_checkpoint(cfg.run_dir / "last.pt", torch.device("cpu"))["model"]
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_curriculum_sampler_stages_keys_and_resumption(project):
    split = Split.load(project["split"])
    ds = SampledPairs(split, "train", project["out"], _norm(project), points=8)
    T = ds.num_snapshots
    assert curriculum_key(ds.pairs, T).tolist() == [1, 2, 3, 1, 2, 1]
    assert curriculum_key(pair_list(4, "all"), T, "cycle_distance").max() == 2
    cs = CurriculumSampler(ds, steps=6, stages=3, batch_size=2, seed=4)
    assert cs.active == [3, 5, 6] and cs.max_keys == [1, 2, 3] and cs.bounds == [0, 2, 4, 6]
    assert [cs.max_key(k) for k in range(8)] == [1, 1, 2, 2, 3, 3, 3, 3]
    keys = list(itertools.islice(iter(cs), 40))
    leads = [int(lead(*ds.pairs[i % len(ds.pairs)], T)) for _, i in keys]
    assert max(leads[:4]) == 1 and max(leads[4:8]) <= 2 and 2 in leads[4:8] and 3 in leads[12:18]
    assert sorted(i for _, i in keys[:3]) == [0, 3, 5]  # stage 0: a shuffled epoch of its 3 items
    assert sorted(i for _, i in keys[12:18]) == list(range(6))  # then epochs over every item
    assert len({e for e, _ in keys[:12]} & {e for e, _ in keys[12:]}) == 0  # distinct point draws
    for start in (1, 3, 5, 9, 13, 21):  # resuming at any key continues the same sequence
        again = CurriculumSampler(ds, steps=6, stages=3, batch_size=2, seed=4, start=start)
        assert list(itertools.islice(iter(again), 40 - start)) == keys[start:]
    assert ds[keys[0]]["snapshots"].tolist() == [int(ds.pairs[keys[0][1]][1])]
    by_phase = CurriculumSampler(ds, steps=4, stages=2, batch_size=1, by="cycle_distance")
    assert by_phase.max_keys == [1, 2] and by_phase.active == [4, 6]
    with pytest.raises(ValueError):
        CurriculumSampler(ds, steps=2, stages=3, batch_size=1)
    with pytest.raises(ValueError, match="pair models"):
        TrainConfig(model="linearno", curriculum_steps=10)
    with pytest.raises(ValueError, match="snapshots_per_item"):
        TrainConfig(model="pair_linearno", curriculum_steps=10, curriculum_stages=2, snapshots_per_item=2)
    with pytest.raises(ValueError, match="curriculum_stages"):
        TrainConfig(model="pair_linearno", curriculum_steps=10, curriculum_stages=20)
    with pytest.raises(ValueError, match="curriculum_by"):
        TrainConfig(model="pair_linearno", curriculum_by="target")


def test_augmentation_rotates_the_source_with_the_targets(project):
    split = Split.load(project["split"])
    ds = SampledPairs(split, "train", project["out"], _norm(project, directional=True), points=16)
    b = torch.utils.data.default_collate([ds[(0, 0)], ds[(0, 3)]])
    b["source"] = b["targets"][:, 0].clone()  # a source equal to the target must stay equal
    cfg = _cfg(project, "unused", augment="rotation_reflection")
    out = trainer.augment_batch(b, cfg, step=5, vectors=(0, 8))
    assert torch.allclose(out["source"], out["targets"][:, 0], atol=1e-6)
    assert not torch.allclose(out["source"], b["source"], atol=1e-3)
    assert torch.allclose(out["source"][..., 3], b["source"][..., 3])  # pressure unchanged
    assert torch.allclose(out["source"][..., :3].norm(dim=-1), b["source"][..., :3].norm(dim=-1), atol=1e-5)


# --- analyze and wss of a pair run ---------------------------------------------------


def test_analyze_and_wss_of_a_pair_run(project, tmp_path):
    from src.train import analysis
    from test_wss import _wall_data

    pos, _, _ = tube()
    for cid in ("stable_0", "stable_1", "stable_2"):
        f = project["root"] / "transient_data" / cid / layout.WALL_DATA_FILE
        if not f.exists():
            torch.save(_wall_data(pos, 4, seed=int(cid[-1]))[0], f)
    assert cli.main(["wss", "--root", str(project["root"]), "--all"]) == 0
    cfg = _cfg(project, "pair_wss", steps=2, eval_every=2)
    trainer.train(cfg)
    run = cfg.run_dir
    split = Split.load(project["split"])
    val = split.ids("val")[0]

    r = analysis._Run(run, "best", torch.device("cpu"))
    assert r.pair and r.pair_source == 0
    pred = r.predict(project["out"], val, [0, 1, 2, 3], torch.device("cpu"), chunk=500, num_workers=0)
    truth = np.array(ProcessedCase(project["out"] / val).solution[0], dtype=np.float32)
    truth[:, 3] -= r.norm.pressure_reference
    assert np.array_equal(pred[0], truth) and np.isfinite(pred).all() and not np.allclose(pred[1], pred[0])
    with pytest.raises(ValueError, match="pair-source 0"):
        analysis._Run(run, "best", torch.device("cpu"), pair_source=2).predict(
            project["out"], val, [0, 2], torch.device("cpu"), chunk=500, num_workers=0)

    out = tmp_path / "wss"
    assert train_cli.main(["wss", str(run), "--part", "val", "--out", str(out), "--device", "cpu", "--num-workers",
                           "0", "--snapshot-stride", "2"]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["pair_sources"] == {"pair_wss": 0} and s["snapshots"] == 2
    rows = [r for r in csv.DictReader(open(out / "snapshots.csv"))
            if r["comparison"] == "pair_wss vs cfd_velocity" and r["region"] == "all"]
    by_snap = {int(r["snapshot"]): float(r["rel_l2"]) for r in rows}
    assert by_snap[0] == pytest.approx(0, abs=1e-6) and by_snap[2] > 0  # snapshot 0 is the given field

    a = tmp_path / "analysis"
    assert train_cli.main(["analyze", str(run), "--cases", val, "--out", str(a), "--device", "cpu",
                           "--num-workers", "0", "--snapshot-stride", "2"]) == 0
    assert json.loads((a / "summary.json").read_text())["pair_sources"] == {"pair_wss": 0}
