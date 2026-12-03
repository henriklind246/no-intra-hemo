"""Training loop, checkpoints and evaluation for the flow-field operators.

``train(cfg)`` creates ``<out_dir>/<name>/`` and trains for ``cfg.steps``
optimizer steps; ``resume(run_dir)`` continues an interrupted run from its
``last.pt``. A run directory is self-contained:

    config.json          the resolved TrainConfig
    split.json           copy of the split it was trained on
    normalization.json   copy of the normalization it used
    metrics.jsonl        one line per log interval and per evaluation
    train.log            the console log
    last.pt, best.pt     checkpoints (best = lowest validation score)
    status.json          finished / interrupted, step, best score
    eval_<part>_<ckpt>.json / .csv   from ``evaluate_run``

Training draws batches of ``batch_size`` (case, snapshot) items with
``points`` random points each (``SampledPoints`` + ``EpochSampler``), so a
step sees ``batch_size * points`` points from as many different fields. The
loss is the MSE (or Huber loss) of the normalized outputs, with
``pressure_weight`` on the pressure channel. Optimizer: AdamW; learning rate
per step from ``make_optimizer`` (linear warmup + cosine decay, or OneCycleLR).

Validation runs every ``eval_every`` steps on full fields of the validation
cases at every ``eval_snapshot_stride``-th snapshot (``FullField``), and the
checkpoint with the lowest ``score`` (see metrics.py) is kept as best.pt.
Each field is predicted as a whole (``predict_field``): for LinearNO every
point attends to all points of its field, accumulated chunk by chunk.

Pair formulation (model ``pair_linearno``, src/data/pairs.py): items are
(case, source snapshot, target snapshot) triples instead (``SampledPairs``,
all-to-all over ``pair_mode``), the model also gets the source field and
its phase, and validation predicts every validation snapshot from each of
``pair_eval_sources`` (``PairField``, ``evaluate_pairs``), so with the
default source 0 it costs about as much as the direct formulation's.
With ``curriculum_steps`` > 0 the pairs come from a ``CurriculumSampler``:
short leads first, longer ones in stages, as in the heat-conduction
project; the log lines then show the largest lead drawn (``max_lead``).
``evaluate_run`` of a pair run evaluates one step from given sources, or an
autoregressive rollout (``rollout`` > 0), and also scores persistence (the
target predicted as the source) as the trivial reference.

On SIGTERM (Slurm sends it before the time limit, given ``--signal``) or
Ctrl-C the loop stops after the current step, saves last.pt and returns
status "interrupted"; ``resume`` then continues at exactly the next batch.
"""

from __future__ import annotations

import contextlib
import csv
import json
import logging
import math
import shutil
import signal
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data import layout
from ..data.dataset import EpochSampler, FullField, SampledPoints
from ..data.normalize import Normalization, normalization_path
from ..data.pairs import CurriculumSampler, PairField, SampledPairs, eval_pairs, rollout_pairs
from ..data.processed import ProcessedCase
from ..data.provenance import provenance
from ..data.splits import Split
from ..models import build_model, is_pair_model, predict_field, predict_pair_field
from .config import TrainConfig
from .metrics import SAC_METRICS, METRICS, FieldMetrics, PairMetrics
from .symmetry import input_vectors, random_orthogonal, transform_inputs, transform_targets, untransform_outputs

log = logging.getLogger("aneug.train")


# --- setup -------------------------------------------------------------------


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def make_optimizer(model: torch.nn.Module, cfg: TrainConfig):
    """AdamW on every parameter, and the per-step learning-rate schedule.

    warmup_cosine: linear warmup over ``warmup_steps`` to ``lr``, then cosine
    decay to ``min_lr`` at ``steps``.
    onecycle: OneCycleLR with ``max_lr = lr`` over ``steps`` steps, warmup for
    ``warmup_fraction`` of them from ``lr / onecycle_div_factor``, cosine
    annealing down to that divided by ``onecycle_final_div_factor``, and no
    momentum cycling.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
                            weight_decay=cfg.weight_decay)
    if cfg.scheduler == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=cfg.warmup_fraction, anneal_strategy="cos",
            cycle_momentum=False, div_factor=cfg.onecycle_div_factor,
            final_div_factor=cfg.onecycle_final_div_factor)
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_factor(s, cfg))
    return opt, sched


def _lr_factor(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return (step + 1) / cfg.warmup_steps
    span = max(cfg.steps - cfg.warmup_steps, 1)
    progress = min((step - cfg.warmup_steps) / span, 1.0)
    floor = cfg.min_lr / cfg.lr
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def _ignore_sigterm(_worker_id: int) -> None:
    # Only the main process handles SIGTERM, so workers survive until it has saved.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def _loader_kwargs(num_workers: int, device: torch.device) -> dict:
    kw = dict(num_workers=num_workers, pin_memory=device.type == "cuda")
    if num_workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=4, worker_init_fn=_ignore_sigterm)
    return kw


def _to(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def make_model(name: str, model_config: dict, norm: Normalization) -> torch.nn.Module:
    return build_model(name, num_point_inputs=len(norm.input_channels), num_flow_split=norm.num_flow_split,
                       **model_config)


def augment_batch(b: dict, cfg: TrainConfig, step: int, vectors=(0,)) -> dict:
    """Rotate (and maybe mirror) each item of a training batch: coordinates, the other vector inputs
    (first indices ``vectors``, from ``input_vectors``) and the velocity (also the source's, for pairs).

    The matrices depend only on (seed, step), so a resumed run sees the same ones.
    """
    rng = np.random.default_rng([cfg.seed, step, 7])
    R = random_orthogonal(rng, b["inputs"].shape[0], reflections=cfg.augment == "rotation_reflection",
                          max_angle=cfg.augment_max_angle)
    R = torch.as_tensor(R, dtype=torch.float32, device=b["inputs"].device)
    out = {**b, "inputs": transform_inputs(b["inputs"], R, vectors), "targets": transform_targets(b["targets"], R)}
    if "source" in b:
        out["source"] = transform_targets(b["source"][:, None], R)[:, 0]
    return out


def _model_args(b: dict) -> tuple:
    """The model's arguments from a batch: (inputs, flow_split, time), and the source field and its phase
    for pair batches."""
    args = (b["inputs"], b["flow_split"], b["time"])
    return args + (b["source"], b["source_time"]) if "source" in b else args


def loss_fn(cfg: TrainConfig, device: torch.device):
    w = torch.tensor([1.0, 1.0, 1.0, cfg.pressure_weight], device=device)
    w = w / w.mean()

    def f(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if cfg.loss == "huber":
            e = torch.nn.functional.huber_loss(pred, target, reduction="none", delta=cfg.huber_delta)
        else:
            e = (pred - target) ** 2
        return (e * w).mean()

    return f


# --- evaluation ----------------------------------------------------------------


def _fields(dataset: FullField, device: torch.device, num_workers: int):
    """Yield each (case, snapshot) field of ``dataset`` as the list of its chunks, on ``device``."""
    loader = DataLoader(dataset, batch_size=None, **{k: v for k, v in _loader_kwargs(num_workers, device).items()
                                                      if k != "persistent_workers"})
    field, key = [], None
    # FullField yields the chunks of each (case, snapshot) consecutively; PairField those of each
    # (case, source, target) of a rollout chain.
    for item in loader:
        k = (int(item["case"]), tuple(item["snapshots"].tolist()),
             *(int(item[n]) for n in ("source_snapshot", "origin") if n in item))
        if field and k != key:
            yield field
            field = []
        field.append(_to(item, device))
        key = k
    if field:
        yield field


def _predict(model, field, device, amp, R: Optional[torch.Tensor] = None, vectors=(0,)):
    """Predictions (1, s, K_i, 4) per chunk of one whole field, optionally of the field transformed by
    ``R`` (3, 3) (vector inputs at first indices ``vectors``) with the velocity turned back into the
    original frame."""
    inputs = [c["inputs"][None] for c in field]
    if R is not None:
        inputs = [transform_inputs(x, R[None], vectors) for x in inputs]
    # One whole field: models with attention see all of its chunks at once.
    with _autocast(device, amp):
        preds = predict_field(model, inputs, field[0]["flow_split"][None], field[0]["time"][None])
    preds = [p.float() for p in preds]
    if R is not None:
        preds = [untransform_outputs(p, R[None]) for p in preds]
    return preds


def _update(metrics: FieldMetrics, c: dict, pred: torch.Tensor, device: torch.device) -> None:
    target = c["targets"][None]
    if device.type == "mps":  # no float64 on MPS
        pred, target = pred.cpu(), target.cpu()
    metrics.update(pred, target, c["case"][None], c["snapshots"][None], sac=c["sac"][None])


@torch.no_grad()
def evaluate(model: torch.nn.Module, dataset: FullField, device: torch.device, *, amp: bool = True,
             num_workers: int = 4) -> FieldMetrics:
    """Predict every chunk of ``dataset`` and accumulate the metrics per field."""
    metrics = FieldMetrics(dataset.case_ids, dataset.normalization.target_scale)
    was_training = model.training
    model.eval()
    for field in _fields(dataset, device, num_workers):
        for c, pred in zip(field, _predict(model, field, device, amp)):
            _update(metrics, c, pred, device)
    model.train(was_training)
    return metrics


def _predict_pair(model, field, device, amp, sources=None):
    """Predictions (1, s, K_i, 4) per chunk of one whole pair field, from its true source field, or from
    ``sources`` (1, K_i, 4) per chunk (a rollout's previous prediction)."""
    inputs = [c["inputs"][None] for c in field]
    if sources is None:
        sources = [c["source"][None] for c in field]
    with _autocast(device, amp):
        preds = predict_pair_field(model, inputs, field[0]["flow_split"][None], field[0]["time"][None], sources,
                                   field[0]["source_time"][None])
    return [p.float() for p in preds]


def _update_pair(metrics: PairMetrics, c: dict, pred: torch.Tensor, device: torch.device) -> None:
    target = c["targets"][None]
    if device.type == "mps":  # no float64 on MPS
        pred, target = pred.cpu(), target.cpu()
    metrics.update(pred, target, c["case"][None], c["snapshots"][None], sac=c["sac"][None], source=c["origin"][None])


@torch.no_grad()
def evaluate_pairs(model: torch.nn.Module, dataset: PairField, device: torch.device, *, amp: bool = True,
                   num_workers: int = 4, rollout: bool = False, persistence: bool = False):
    """Predict every (case, pair) field of ``dataset`` and accumulate the metrics per field.

    One step (default): every field from its true source. ``rollout``: a
    field whose source is not its chain's origin starts from the model's
    prediction of the previous field instead (``PairField`` lists each
    chain's pairs in order). Returns the ``PairMetrics``, and with
    ``persistence`` also those of predicting each target as the last true
    field: its source, or for a rollout, its chain's origin.
    """
    T = dataset.cases[0].num_snapshots
    metrics = PairMetrics(dataset.case_ids, dataset.normalization.target_scale, T)
    still = PairMetrics(dataset.case_ids, dataset.normalization.target_scale, T) if persistence else None
    was_training = model.training
    model.eval()
    prev = None  # (case, origin, target, predicted chunks) of the last field
    origin_field = None  # the true field at the current chain's origin, per chunk
    for field in _fields(dataset, device, num_workers):
        c0 = field[0]
        case, source, origin = int(c0["case"]), int(c0["source_snapshot"]), int(c0["origin"])
        if source == origin:
            origin_field = [c["source"] for c in field]
        sources = None
        if rollout and source != origin:
            if prev is None or prev[:3] != (case, origin, source):
                raise ValueError(f"rollout field {source} -> {int(c0['snapshots'][0])} of case {case} does not "
                                 f"follow its chain's previous field")
            sources = prev[3]
        preds = _predict_pair(model, field, device, amp, sources)
        for c, pred, ref in zip(field, preds, origin_field):
            _update_pair(metrics, c, pred, device)
            if still is not None:
                _update_pair(still, c, ref[None, None].float(), device)
        prev = (case, origin, int(c0["snapshots"][0]), [p[:, 0] for p in preds]) if rollout else None
    model.train(was_training)
    return (metrics, still) if persistence else metrics


EQUIVARIANCE_SUMS = ("dv2", "v2", "dp2", "p2")


@torch.no_grad()
def evaluate_transformed(model: torch.nn.Module, dataset: FullField, device: torch.device, transforms: np.ndarray,
                         *, amp: bool = True, num_workers: int = 4):
    """Every field in its original orientation and transformed by each of ``transforms`` (M, 3, 3).

    Returns the metrics of the original predictions, the metrics of each
    transformed prediction (velocity turned back into the original frame, so
    the targets are the original ones), and per (transform, case, snapshot)
    the sums of the equivariance error: dv2 = sum |R^T u(R x) - u(x)|^2,
    v2 = sum |u(x)|^2, and dp2, p2 the same for the gauge pressure, all of
    the predictions (m/s, Pa). An equivariant model has dv2 = dp2 = 0.
    """
    scale = torch.as_tensor(np.asarray(dataset.normalization.target_scale, dtype=np.float64))
    original = FieldMetrics(dataset.case_ids, dataset.normalization.target_scale)
    transformed = [FieldMetrics(dataset.case_ids, dataset.normalization.target_scale) for _ in transforms]
    sums = {}
    Rs = torch.as_tensor(np.asarray(transforms), dtype=torch.float32, device=device)
    vectors = input_vectors(dataset.normalization)
    was_training = model.training
    model.eval()
    for field in _fields(dataset, device, num_workers):
        base = _predict(model, field, device, amp)
        for c, pred in zip(field, base):
            _update(original, c, pred, device)
        key = (int(field[0]["case"]), int(field[0]["snapshots"][0]))
        for m, R in enumerate(Rs):
            acc = np.zeros(len(EQUIVARIANCE_SUMS))
            for c, pred, ref in zip(field, _predict(model, field, device, amp, R, vectors), base):
                _update(transformed[m], c, pred, device)
                a, b = pred.cpu().double() * scale, ref.cpu().double() * scale
                d = a - b
                acc += [float((d[..., :3] ** 2).sum()), float((b[..., :3] ** 2).sum()),
                        float((d[..., 3] ** 2).sum()), float((b[..., 3] ** 2).sum())]
            sums[(m, *key)] = acc
    model.train(was_training)
    return original, transformed, sums


# --- checkpoints -----------------------------------------------------------------


def _save(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def load_checkpoint(path: Path, device: torch.device) -> dict:
    return torch.load(path, map_location=device, weights_only=True)


class _StopFlag:
    def __init__(self):
        self.requested = False
        self._previous = None

    def __enter__(self):
        def handler(signum, frame):
            log.warning("signal %d: stopping after this step", signum)
            self.requested = True
        try:
            self._previous = signal.signal(signal.SIGTERM, handler)
        except ValueError:  # not the main thread
            self._previous = None
        return self

    def __exit__(self, *exc):
        if self._previous is not None:
            signal.signal(signal.SIGTERM, self._previous)
        return False


def _duration(seconds: float) -> str:
    m = int(round(seconds / 60))
    return f"{m // 60}h{m % 60:02d}m"


def _add_file_log(run_dir: Path) -> logging.Handler:
    h = logging.FileHandler(run_dir / "train.log")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    logging.getLogger("aneug").addHandler(h)
    return h


# --- training -----------------------------------------------------------------


def train(cfg: TrainConfig) -> dict:
    """Start a new run in ``cfg.run_dir``."""
    run_dir = cfg.run_dir
    if (run_dir / "config.json").exists():
        raise FileExistsError(f"{run_dir} already holds a run; resume it, or choose another --name")
    data_root = Path(cfg.data_root) if cfg.data_root else layout.default_root() / layout.PROCESSED_SUBDIR
    split_file = Path(cfg.split)
    norm_file = Path(cfg.normalization) if cfg.normalization else normalization_path(split_file)
    Split.load(split_file)  # validate before creating anything
    Normalization.load(norm_file)
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(split_file, run_dir / "split.json")
    shutil.copyfile(norm_file, run_dir / "normalization.json")
    cfg.data_root = str(data_root.resolve())
    cfg.save(run_dir / "config.json")
    return _run(run_dir, cfg, resume=False)


def resume(run_dir: Path, *, steps: Optional[int] = None) -> dict:
    """Continue the run in ``run_dir`` from last.pt (optionally with a new total ``steps``)."""
    run_dir = Path(run_dir)
    cfg = TrainConfig.load(run_dir / "config.json")
    if steps is not None and steps != cfg.steps:
        if cfg.scheduler == "onecycle":
            raise ValueError("OneCycleLR has a fixed length: start a new run to train for a different number "
                             "of steps")
        cfg.steps = steps
        cfg.save(run_dir / "config.json")
    if not (run_dir / "last.pt").exists():
        log.warning("%s has no last.pt; starting it from step 0", run_dir)
        return _run(run_dir, cfg, resume=False)
    return _run(run_dir, cfg, resume=True)


def _run(run_dir: Path, cfg: TrainConfig, *, resume: bool) -> dict:
    handler = _add_file_log(run_dir)
    try:
        return _loop(run_dir, cfg, resume=resume)
    finally:
        logging.getLogger("aneug").removeHandler(handler)
        handler.close()


def _loop(run_dir: Path, cfg: TrainConfig, *, resume: bool) -> dict:
    device = resolve_device(cfg.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    split = Split.load(run_dir / "split.json")
    norm = Normalization.load(run_dir / "normalization.json")
    root = Path(cfg.data_root)

    vectors = input_vectors(norm) if cfg.augment != "none" else (0,)
    model = make_model(cfg.model, cfg.model_config(), norm).to(device)
    opt, sched = make_optimizer(model, cfg)
    step, best = 0, {"score": float("inf"), "step": None}
    if resume:
        ckpt = load_checkpoint(run_dir / "last.pt", device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        step, best = int(ckpt["step"]), dict(ckpt["best"])
        log.info("resumed %s at step %d (best score %.4g at step %s)", run_dir, step, best["score"], best["step"])
    n_params = sum(p.numel() for p in model.parameters())
    log.info("model %s with %d parameters on %s", cfg.model, n_params, device)

    if cfg.pair:
        train_ds = SampledPairs(split, "train", root, norm, mode=cfg.pair_mode, points=cfg.points,
                                snapshots=cfg.snapshots_per_item, seed=cfg.seed, max_open_cases=cfg.max_open_cases)
    else:
        train_ds = SampledPoints(split, "train", root, norm, points=cfg.points, snapshots=cfg.snapshots_per_item,
                                 seed=cfg.seed, max_open_cases=cfg.max_open_cases)
    curriculum = None
    if cfg.pair and cfg.curriculum_steps:
        curriculum = CurriculumSampler(train_ds, steps=cfg.curriculum_steps, stages=cfg.curriculum_stages,
                                       batch_size=cfg.batch_size, by=cfg.curriculum_by, seed=cfg.seed,
                                       start=step * cfg.batch_size)
        log.info("lead-time curriculum by %s over the first %d steps in %d stages: largest %s %s, then all "
                 "pairs (up to %d)", cfg.curriculum_by, cfg.curriculum_steps, cfg.curriculum_stages,
                 cfg.curriculum_by.replace("_", " "), ", ".join(map(str, curriculum.max_keys)),
                 curriculum.largest_key)
    sampler = curriculum or EpochSampler(len(train_ds), seed=cfg.seed, start=step * cfg.batch_size)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, drop_last=True, sampler=sampler,
                        **_loader_kwargs(cfg.num_workers, device))
    val_ds = None
    if split.ids("val"):
        val_ids = split.ids("val")[: cfg.eval_max_cases] if cfg.eval_max_cases else None
        if cfg.pair:
            T = train_ds.num_snapshots
            val_pairs = eval_pairs(cfg.eval_sources(), cfg.eval_snapshots(T), T, cfg.pair_mode)
            val_ds = PairField(split, "val", root, norm, pairs=val_pairs, chunk=cfg.eval_chunk, cases=val_ids)
            log.info("validation: %d cases x %d (source, target) pairs from source snapshot(s) %s, full fields",
                     len(val_ds.case_ids), len(val_pairs), cfg.pair_eval_sources)
        else:
            val_ds = FullField(split, "val", root, norm, chunk=cfg.eval_chunk, cases=val_ids,
                               snapshots=cfg.eval_snapshots(train_ds.num_snapshots))
            log.info("validation: %d cases x %d snapshots, full fields", len(val_ds.case_ids),
                     len(cfg.eval_snapshots(train_ds.num_snapshots)))
    else:
        log.warning("the split has no validation cases: no evaluation, best.pt is not written")
    if cfg.pair:
        log.info("training: %d cases x %d %s (source, target) pairs, %d items of %d points per step, %d steps",
                 len(train_ds.case_ids), train_ds.pairs_per_case, cfg.pair_mode, cfg.batch_size, cfg.points,
                 cfg.steps)
    else:
        log.info("training: %d cases x %d snapshots, %d items of %d points per step, %d steps",
                 len(train_ds.case_ids), train_ds.num_snapshots, cfg.batch_size, cfg.points, cfg.steps)

    loss_of = loss_fn(cfg, device)
    metrics_log = open(run_dir / "metrics.jsonl", "a")

    def record(obj):
        metrics_log.write(json.dumps(obj) + "\n")
        metrics_log.flush()

    def checkpoint(name: str):
        _save(run_dir / name, {
            "model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
            "step": step, "best": best, "model_name": cfg.model, "model_config": model.config,
            "config": cfg.to_dict(),
        })

    eval_seconds = [0.0]  # duration of the last evaluation, for the ETA

    def evals_left() -> int:  # evaluations after the current step, up to and including the last step
        if val_ds is None:
            return 0
        e = cfg.eval_every
        return cfg.steps // e - step // e + (1 if cfg.steps % e else 0)

    def run_eval():
        t = time.time()
        run = evaluate_pairs if cfg.pair else evaluate
        summary = run(model, val_ds, device, amp=cfg.amp, num_workers=min(cfg.num_workers, 4)).summary()
        for k in ("per_snapshot", "per_lead", "per_source"):
            summary.pop(k, None)
        eval_seconds[0] = time.time() - t
        record({"step": step, "val": summary, "eval_seconds": eval_seconds[0]})
        log.info("step %d val: score %.4f, velocity rel L2 %.4f, pressure rel L2 %.4f (centered %.4f), "
                 "sac velocity rel L2 %.4f, %.0f s", step, summary["score"], summary["velocity_rel_l2"],
                 summary["pressure_rel_l2"], summary["pressure_centered_rel_l2"], summary["sac_velocity_rel_l2"],
                 time.time() - t)
        if summary["score"] < best["score"]:
            best.update(score=float(summary["score"]), step=step)
            checkpoint("best.pt")

    status = "finished"
    it = iter(loader)
    loss_sum = torch.zeros((), device=device)
    n_loss, t_data, t_last = 0, 0.0, time.perf_counter()
    points_per_step = cfg.batch_size * cfg.points * cfg.snapshots_per_item
    model.train()
    try:
        with _StopFlag() as stop:
            while step < cfg.steps:
                if stop.requested:
                    status = "interrupted"
                    break
                t0 = time.perf_counter()
                b = _to(next(it), device)
                t_data += time.perf_counter() - t0
                if cfg.augment != "none":
                    b = augment_batch(b, cfg, step, vectors)
                with _autocast(device, cfg.amp):
                    pred = model(*_model_args(b))
                loss = loss_of(pred.float(), b["targets"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
                sched.step()
                step += 1
                loss_sum += loss.detach()
                n_loss += 1

                if step % cfg.log_every == 0 or step == cfg.steps:
                    mean_loss = float(loss_sum) / n_loss
                    if not math.isfinite(mean_loss):
                        raise FloatingPointError(f"loss is {mean_loss} at step {step}")
                    elapsed = time.perf_counter() - t_last
                    # remaining training steps at the recent rate, plus the evaluations still due
                    eta = (cfg.steps - step) * elapsed / n_loss + evals_left() * eval_seconds[0]
                    rec = {"step": step, "loss": mean_loss, "lr": sched.get_last_lr()[0],
                           "points_per_s": n_loss * points_per_step / elapsed, "data_wait": t_data / elapsed,
                           "epoch": step * cfg.batch_size / len(train_ds), "eta_s": eta}
                    if curriculum is not None:
                        rec["max_lead"] = curriculum.max_key(step - 1)  # of the step just taken
                    mem = ""
                    if device.type == "cuda":
                        rec["gpu_mem_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
                        mem = f"  peak mem {rec['gpu_mem_gb']:.1f} GB"
                    record(rec)
                    lead_info = (f"  max {cfg.curriculum_by.replace('_', ' ')} {rec['max_lead']}"
                                 if "max_lead" in rec else "")
                    log.info("step %d/%d loss %.4g lr %.2e  %.2fM points/s  data wait %.0f%%  epoch %.2f%s%s  eta %s",
                             step, cfg.steps, mean_loss, rec["lr"], rec["points_per_s"] / 1e6,
                             100 * rec["data_wait"], rec["epoch"], lead_info, mem, _duration(eta))
                    loss_sum.zero_()
                    n_loss, t_data, t_last = 0, 0.0, time.perf_counter()
                if val_ds is not None and (step % cfg.eval_every == 0 or step == cfg.steps):
                    run_eval()
                    t_last = time.perf_counter()
                if step % cfg.checkpoint_every == 0:
                    checkpoint("last.pt")
    except KeyboardInterrupt:
        log.warning("interrupted: saving last.pt")
        status = "interrupted"
    except BaseException:
        metrics_log.close()  # no checkpoint: the state may be broken (e.g. a non-finite loss)
        raise
    checkpoint("last.pt")
    metrics_log.close()
    result = {"status": status, "step": step, "steps": cfg.steps, "best_score": best["score"],
              "best_step": best["step"], "run_dir": str(run_dir), "provenance": provenance()}
    _write_json(run_dir / "status.json", result)
    log.info("%s at step %d; best validation score %.4g at step %s", status, step, best["score"], best["step"])
    return result


# --- evaluation of a finished run ---------------------------------------------


def evaluate_run(run_dir: Path, *, checkpoint: str = "best", part: str = "test", snapshot_stride: int = 1,
                 max_cases: Optional[int] = None, data_root: Optional[str] = None, device: str = "auto",
                 num_workers: int = 4, chunk: Optional[int] = None, rotations: int = 0, rotation_seed: int = 0,
                 reflections: bool = False, max_angle: float = 180.0, sources: Optional[Sequence[int]] = None,
                 rollout: int = 0) -> dict:
    """Evaluate a run's checkpoint on full fields of one split part; writes eval_<part>_<checkpoint>.json/.csv.

    With ``rotations`` > 0, also evaluates every field transformed by that
    many random orthogonal matrices (see ``evaluate_transformed``) and writes
    eval_<part>_<checkpoint>_<transforms>.json/.csv instead.

    Pair runs (``pair_linearno``) are evaluated by ``evaluate_pair_run``, with
    ``sources`` and ``rollout``; those two are for pair runs only.
    """
    run_dir = Path(run_dir)
    if TrainConfig.load(run_dir / "config.json").pair:
        if rotations > 0:
            raise ValueError("--rotations is not implemented for pair runs")
        return evaluate_pair_run(run_dir, checkpoint=checkpoint, part=part, snapshot_stride=snapshot_stride,
                                 max_cases=max_cases, data_root=data_root, device=device, num_workers=num_workers,
                                 chunk=chunk, sources=sources, rollout=rollout)
    if sources is not None or rollout:
        raise ValueError(f"{run_dir} is not a pair run: --sources and --rollout are for pair_linearno runs")
    if rotations > 0:
        return _evaluate_run_transformed(run_dir, checkpoint=checkpoint, part=part,
                                         snapshot_stride=snapshot_stride, max_cases=max_cases,
                                         data_root=data_root, device=device, num_workers=num_workers, chunk=chunk,
                                         rotations=rotations, rotation_seed=rotation_seed, reflections=reflections,
                                         max_angle=max_angle)
    run_dir = Path(run_dir)
    cfg, ckpt, model, ds, dev = _eval_setup(run_dir, checkpoint, part, snapshot_stride, max_cases, data_root,
                                            device, chunk)
    t = time.time()
    metrics = evaluate(model, ds, dev, amp=cfg.amp, num_workers=num_workers)
    summary = metrics.summary(worst=10)
    out = {"checkpoint": checkpoint, "step": int(ckpt["step"]), "part": part, "snapshot_stride": snapshot_stride,
           "seconds": time.time() - t, **summary, "provenance": provenance()}
    stem = run_dir / f"eval_{part}_{checkpoint}"
    _write_json(stem.with_suffix(".json"), out)
    metrics.write_csv(stem.with_suffix(".csv"))
    log.info("%s %s: score %.4f, velocity rel L2 %.4f, pressure centered rel L2 %.4f, sac velocity rel L2 "
             "%.4f (sac %.1f%% of the points, %.1f%% of the squared velocity error) -> %s",
             part, checkpoint, summary["score"], summary["velocity_rel_l2"], summary["pressure_centered_rel_l2"],
             summary["sac_velocity_rel_l2"], 100 * summary["sac_point_fraction"],
             100 * summary["sac_velocity_error_share"], stem.with_suffix(".json"))
    return out


def _eval_setup(run_dir: Path, checkpoint: str, part: str, snapshot_stride: int, max_cases: Optional[int],
                data_root: Optional[str], device: str, chunk: Optional[int]):
    cfg = TrainConfig.load(run_dir / "config.json")
    split = Split.load(run_dir / "split.json")
    norm = Normalization.load(run_dir / "normalization.json")
    dev = resolve_device(device)
    ckpt = load_checkpoint(run_dir / f"{checkpoint}.pt", dev)
    model = build_model(ckpt["model_name"], **ckpt["model_config"]).to(dev)
    model.load_state_dict(ckpt["model"])
    root = Path(data_root or cfg.data_root)
    ids = split.ids(part)[:max_cases] if max_cases else None
    T = ProcessedCase(root / (ids or split.ids(part))[0]).num_snapshots
    ds = FullField(split, part, root, norm, chunk=chunk or cfg.eval_chunk, cases=ids,
                   snapshots=list(range(0, T, snapshot_stride)))
    log.info("evaluating %s (step %d) on %d %s cases x %d snapshots", checkpoint, ckpt["step"],
             len(ds.case_ids), part, len(range(0, T, snapshot_stride)))
    return cfg, ckpt, model, ds, dev


def evaluate_pair_run(run_dir: Path, *, checkpoint: str = "best", part: str = "test", snapshot_stride: int = 1,
                      max_cases: Optional[int] = None, data_root: Optional[str] = None, device: str = "auto",
                      num_workers: int = 4, chunk: Optional[int] = None, sources: Optional[Sequence[int]] = None,
                      rollout: int = 0) -> dict:
    """Evaluate a pair run's checkpoint on full fields of one split part.

    One step (default): from each source snapshot (default: the run's
    ``pair_eval_sources``) to every ``snapshot_stride``-th snapshot that is a
    valid pair; writes eval_<part>_<checkpoint>.json/.csv, or with sources
    other than the run's, eval_<part>_<checkpoint>_src<sources>.json/.csv.
    ``rollout`` = k > 0: from each source, an autoregressive chain in steps
    of k snapshots over the cycle (``rollout_pairs``), each step from the
    previous prediction; writes eval_<part>_<checkpoint>_rollout<k>_src<sources>.
    Both also score persistence (each target predicted as its true source:
    for a rollout, the chain's origin) under "persistence", the trivial
    reference a pair model has to beat.
    """
    run_dir = Path(run_dir)
    cfg = TrainConfig.load(run_dir / "config.json")
    split = Split.load(run_dir / "split.json")
    norm = Normalization.load(run_dir / "normalization.json")
    dev = resolve_device(device)
    ckpt = load_checkpoint(run_dir / f"{checkpoint}.pt", dev)
    if not is_pair_model(ckpt["model_name"]):
        raise ValueError(f"{run_dir}/{checkpoint}.pt is not a pair model")
    model = build_model(ckpt["model_name"], **ckpt["model_config"]).to(dev)
    model.load_state_dict(ckpt["model"])
    root = Path(data_root or cfg.data_root)
    ids = split.ids(part)[:max_cases] if max_cases else None
    T = ProcessedCase(root / (ids or split.ids(part))[0]).num_snapshots
    srcs = [int(v) for v in sources] if sources is not None else cfg.eval_sources()
    if rollout:
        pairs, origins = [], []
        for o in srcs:
            chain = rollout_pairs(o, rollout, T, cfg.pair_mode)
            pairs += chain
            origins += [o] * len(chain)
    else:
        pairs = eval_pairs(srcs, range(0, T, snapshot_stride), T, cfg.pair_mode)
        origins = None
    ds = PairField(split, part, root, norm, pairs=pairs, origins=origins, chunk=chunk or cfg.eval_chunk, cases=ids)
    what = f"rollout in steps of {rollout}" if rollout else "one step"
    log.info("evaluating %s (step %d) on %d %s cases x %d (source, target) pairs: %s from source snapshot(s) %s",
             checkpoint, ckpt["step"], len(ds.case_ids), part, len(pairs), what, srcs)
    t = time.time()
    metrics, still = evaluate_pairs(model, ds, dev, amp=cfg.amp, num_workers=num_workers, rollout=bool(rollout),
                                    persistence=True)
    summary = metrics.summary(worst=10)
    base = still.summary(worst=0)
    out = {"checkpoint": checkpoint, "step": int(ckpt["step"]), "part": part, "formulation": "pair",
           "pair_mode": cfg.pair_mode, "sources": srcs, "rollout_step": rollout or None,
           "snapshot_stride": None if rollout else snapshot_stride, "seconds": time.time() - t, **summary,
           "persistence": {k: base[k] for k in ("velocity_rel_l2", "pressure_rel_l2", "pressure_centered_rel_l2",
                                                  "sac_velocity_rel_l2", "score", "per_lead")},
           "provenance": provenance()}
    tag = "" if (sources is None or srcs == cfg.eval_sources()) and not rollout else \
        f"{f'_rollout{rollout}' if rollout else ''}_src{'-'.join(map(str, srcs))}"
    stem = run_dir / f"eval_{part}_{checkpoint}{tag}"
    _write_json(stem.with_suffix(".json"), out)
    metrics.write_csv(stem.with_suffix(".csv"))
    log.info("%s %s (%s): score %.4f, velocity rel L2 %.4f (persistence %.4f), pressure centered rel L2 %.4f "
             "(persistence %.4f), sac velocity rel L2 %.4f -> %s", part, checkpoint, what, summary["score"],
             summary["velocity_rel_l2"], base["velocity_rel_l2"], summary["pressure_centered_rel_l2"],
             base["pressure_centered_rel_l2"], summary["sac_velocity_rel_l2"], stem.with_suffix(".json"))
    leads = sorted(summary["per_lead"])
    for k in sorted({leads[0], *leads[len(leads) // 4::max(len(leads) // 4, 1)], leads[-1]}):
        log.info("    lead %2d snapshots: velocity rel L2 %.4f (persistence %.4f)", k,
                 summary["per_lead"][k]["velocity_rel_l2"], base["per_lead"][k]["velocity_rel_l2"])
    return out


def _rotation_angle(R: np.ndarray) -> float:
    """Angle in degrees of the rotation part of R (R itself, or R with the x mirror undone)."""
    rot = R if np.linalg.det(R) > 0 else R @ np.diag([-1.0, 1.0, 1.0])
    return float(np.degrees(np.arccos(np.clip((np.trace(rot) - 1) / 2, -1, 1))))


def _equivariance(s: np.ndarray) -> dict:
    dv2, v2, dp2, p2 = s
    r = lambda a, b: float(np.sqrt(a / b)) if b > 0 else float("nan")
    return {"velocity_equivariance": r(dv2, v2), "pressure_equivariance": r(dp2, p2)}


def _evaluate_run_transformed(run_dir: Path, *, checkpoint: str, part: str, snapshot_stride: int,
                              max_cases: Optional[int], data_root: Optional[str], device: str, num_workers: int,
                              chunk: Optional[int], rotations: int, rotation_seed: int, reflections: bool,
                              max_angle: float) -> dict:
    run_dir = Path(run_dir)
    cfg, ckpt, model, ds, dev = _eval_setup(run_dir, checkpoint, part, snapshot_stride, max_cases, data_root,
                                            device, chunk)
    input_vectors(ds.normalization)  # fails early for inputs it cannot transform
    transforms = random_orthogonal(np.random.default_rng([rotation_seed, 11]), rotations, reflections=reflections,
                                   max_angle=max_angle)
    log.info("and under %d random %s (seed %d, max angle %g degrees)", rotations,
             "rotations/reflections" if reflections else "rotations", rotation_seed, max_angle)
    t = time.time()
    original, transformed, sums = evaluate_transformed(model, ds, dev, transforms, amp=cfg.amp,
                                                       num_workers=num_workers)
    base = original.summary(worst=10)
    per = [m.summary(worst=10) for m in transformed]
    keys = (*METRICS, *SAC_METRICS)
    mean_over = lambda k: float(np.nanmean([p[k] for p in per]))

    rows = [{"transform": "none", "det": 1, "angle_deg": 0.0, **r, "velocity_equivariance": 0.0,
             "pressure_equivariance": 0.0} for r in original.fields()]
    eq_rows = []
    for m, (R, metrics) in enumerate(zip(transforms, transformed)):
        for r in metrics.fields():
            c = ds.case_ids.index(r["case_id"])
            eq = _equivariance(sums[(m, c, r["snapshot"])])
            eq_rows.append({"transform": m, "case_id": r["case_id"], **eq})
            rows.append({"transform": m, "det": int(round(np.linalg.det(R))), "angle_deg": _rotation_angle(R),
                         **r, **eq})
    by_case = {}
    for r in eq_rows:
        by_case.setdefault(r["case_id"], []).append(r["velocity_equivariance"])
    case_eq = sorted(((c, float(np.mean(v))) for c, v in by_case.items()), key=lambda kv: -kv[1])
    v_eq = np.array([r["velocity_equivariance"] for r in eq_rows])
    p_eq = np.array([r["pressure_equivariance"] for r in eq_rows])
    per_transform = []
    for m, (R, p) in enumerate(zip(transforms, per)):
        e = [r for r in eq_rows if r["transform"] == m]
        per_transform.append({
            "transform": m, "det": int(round(np.linalg.det(R))), "angle_deg": _rotation_angle(R),
            "matrix": R.tolist(), **{k: p[k] for k in ("velocity_rel_l2", "pressure_centered_rel_l2", "score",
                                                         "sac_velocity_rel_l2")},
            "velocity_equivariance": float(np.mean([r["velocity_equivariance"] for r in e])),
            "pressure_equivariance": float(np.mean([r["pressure_equivariance"] for r in e])),
        })
    out = {
        "checkpoint": checkpoint, "step": int(ckpt["step"]), "part": part, "snapshot_stride": snapshot_stride,
        "transforms": {"count": rotations, "seed": rotation_seed, "reflections": reflections,
                       "max_angle": max_angle},
        "seconds": time.time() - t,
        "original": base,
        "transformed_mean": {k: mean_over(k) for k in keys},
        "equivariance": {"velocity_mean": float(v_eq.mean()), "velocity_median": float(np.median(v_eq)),
                         "velocity_p90": float(np.percentile(v_eq, 90)), "velocity_max": float(v_eq.max()),
                         "pressure_mean": float(p_eq.mean()), "pressure_median": float(np.median(p_eq)),
                         "worst_cases": [{"case_id": c, "velocity_equivariance": v} for c, v in case_eq[:10]]},
        "per_transform": per_transform,
        "provenance": provenance(),
    }
    tag = f"rot{rotations}" + ("r" if reflections else "") + ("" if max_angle >= 180 else f"_a{max_angle:g}")
    stem = run_dir / f"eval_{part}_{checkpoint}_{tag}"
    _write_json(stem.with_suffix(".json"), out)
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["transform", "det", "angle_deg", "case_id", "snapshot", "num_points",
                                          *keys, "velocity_equivariance", "pressure_equivariance"])
        w.writeheader()
        w.writerows(rows)
    log.info("%s %s: velocity rel L2 %.4f original, %.4f transformed; sac %.4f -> %.4f; velocity equivariance "
             "error %.4f (median %.4f), pressure %.4f -> %s", part, checkpoint, base["velocity_rel_l2"],
             out["transformed_mean"]["velocity_rel_l2"], base["sac_velocity_rel_l2"],
             out["transformed_mean"]["sac_velocity_rel_l2"], out["equivariance"]["velocity_mean"],
             out["equivariance"]["velocity_median"], out["equivariance"]["pressure_mean"], stem.with_suffix(".json"))
    return out
