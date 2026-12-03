"""Training configuration: one flat dataclass, settable from JSON and the command line.

``TrainConfig.from_args`` reads ``--config file.json`` (if given) for
defaults, then every field as a ``--flag`` (``--batch-size 8``,
``--amp/--no-amp``). The resolved config is saved as ``config.json`` in the
run directory, and a run is resumed from that file.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import typing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class TrainConfig:
    # --- run and data ---
    name: str = "mlp_baseline"
    out_dir: str = "runs"
    data_root: Optional[str] = None  # processed_data; default: $ANEUG_ROOT/processed_data
    split: str = "splits/default.json"
    normalization: Optional[str] = None  # default: next to the split
    # --- model (mlp, linearno or pair_linearno; width/depth/activation/time_harmonics are shared) ---
    model: str = "mlp"
    width: int = 256
    depth: int = 6
    activation: str = "gelu"
    time_harmonics: int = 4
    fourier_features: int = 0  # mlp only
    fourier_scale: float = 1.0  # mlp only
    heads: int = 8  # linearno only, from here
    mlp_ratio: int = 2
    key_ratio: int = 1
    dropout: float = 0.0
    geometry_injection: bool = True  # early FiLM geometry memory injection
    injection_blocks: Optional[int] = None  # inject after the first n blocks; default: half of depth
    checkpoint_blocks: bool = True
    # --- source-target pair formulation (model pair_linearno; see src/data/pairs.py) ---
    # Training pairs of each case's snapshots: forward = every t_t > t_s (T (T - 1) / 2, 3160 for T = 80),
    # all = every t_t != t_s (across the end of the periodic cycle too).
    pair_mode: str = "forward"
    residual: bool = True  # predict target = source + change
    # Validation: from these source snapshots (comma-separated) to every validation snapshot.
    pair_eval_sources: str = "0"
    # Lead-time curriculum, as in the heat-conduction project (src/data/pairs.py, CurriculumSampler): over
    # the first curriculum_steps steps, in curriculum_stages equal stages, stage s draws only pairs whose
    # lead is at most (s + 1) / curriculum_stages of the largest; then every pair. 0 = no curriculum.
    curriculum_steps: int = 0
    curriculum_stages: int = 25
    curriculum_by: str = "lead"  # lead: t_t - t_s (mod T); cycle_distance: min(lead, T - lead)
    # --- training data ---
    points: int = 32768  # points per (case, snapshot) item (pair models: per (case, source, target) item)
    batch_size: int = 8  # items per step
    snapshots_per_item: int = 1
    num_workers: int = 8
    max_open_cases: int = 32  # per worker
    # Random orthogonal transform of every training item (coordinates and velocity; see symmetry.py):
    # none, rotation, or rotation_reflection. Validation stays in the original orientation.
    augment: str = "none"
    augment_max_angle: float = 180.0  # degrees; 180 = uniform over all rotations
    # --- optimization: AdamW, then warmup_cosine or onecycle ---
    steps: int = 50000
    lr: float = 1e-3  # peak learning rate (OneCycleLR's max_lr)
    beta1: float = 0.9
    beta2: float = 0.999
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    scheduler: str = "warmup_cosine"
    min_lr: float = 1e-5  # warmup_cosine: final learning rate
    warmup_steps: int = 1000  # warmup_cosine
    warmup_fraction: float = 0.05  # onecycle: pct_start
    onecycle_div_factor: float = 25.0  # onecycle: initial lr = lr / div_factor
    onecycle_final_div_factor: float = 1e4  # onecycle: final lr = initial lr / final_div_factor
    loss: str = "mse"  # mse or huber, on the normalized outputs
    huber_delta: float = 1.0
    pressure_weight: float = 1.0
    # --- evaluation and logging ---
    eval_every: int = 2500
    eval_snapshot_stride: int = 10
    eval_snapshot_offset: int = 2  # with stride 10: snapshots 2, 12 (peak inflow), 22, ...
    eval_max_cases: Optional[int] = None
    eval_chunk: int = 262144
    log_every: int = 50
    checkpoint_every: int = 1000
    # --- system ---
    seed: int = 0
    device: str = "auto"  # auto, cpu, cuda, cuda:1, mps
    amp: bool = True  # bfloat16 autocast on CUDA

    def __post_init__(self):
        if self.loss not in ("mse", "huber"):
            raise ValueError(f"loss must be mse or huber, not {self.loss!r}")
        if self.scheduler not in ("warmup_cosine", "onecycle"):
            raise ValueError(f"scheduler must be warmup_cosine or onecycle, not {self.scheduler!r}")
        if self.model not in ("mlp", "linearno", "pair_linearno"):
            raise ValueError(f"model must be mlp, linearno or pair_linearno, not {self.model!r}")
        if self.pair_mode not in ("forward", "all"):
            raise ValueError(f"pair_mode must be forward or all, not {self.pair_mode!r}")
        try:
            sources = self.eval_sources()
        except ValueError:
            sources = []
        if not sources or min(sources) < 0:
            raise ValueError(f"pair_eval_sources must be comma-separated snapshot indices, not "
                             f"{self.pair_eval_sources!r}")
        if self.curriculum_by not in ("lead", "cycle_distance"):
            raise ValueError(f"curriculum_by must be lead or cycle_distance, not {self.curriculum_by!r}")
        if self.curriculum_steps < 0:
            raise ValueError("curriculum_steps must be at least 0 (0: no curriculum)")
        if self.curriculum_steps:
            if not self.pair:
                raise ValueError("the lead-time curriculum is for pair models (pair_linearno) only")
            if not 1 <= self.curriculum_stages <= self.curriculum_steps:
                raise ValueError("curriculum_stages must be between 1 and curriculum_steps")
            if self.snapshots_per_item != 1:
                raise ValueError("the curriculum draws one target per item: use snapshots_per_item 1")
        if self.augment not in ("none", "rotation", "rotation_reflection"):
            raise ValueError(f"augment must be none, rotation or rotation_reflection, not {self.augment!r}")
        if not 0 < self.augment_max_angle <= 180:
            raise ValueError("augment_max_angle must be in (0, 180] degrees")
        if not 0 < self.warmup_fraction < 1:
            raise ValueError("warmup_fraction must be in (0, 1)")
        for k in ("points", "batch_size", "snapshots_per_item", "steps", "eval_every", "log_every",
                  "checkpoint_every", "eval_snapshot_stride", "eval_chunk"):
            if getattr(self, k) < 1:
                raise ValueError(f"{k} must be at least 1")

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.name

    @property
    def pair(self) -> bool:
        """Whether the model is of the source-target pair formulation."""
        return self.model == "pair_linearno"

    def model_config(self) -> dict:
        if self.model in ("linearno", "pair_linearno"):
            d = dict(n_hidden=self.width, n_layers=self.depth, n_head=self.heads, mlp_ratio=self.mlp_ratio,
                     key_ratio=self.key_ratio, act=self.activation, dropout=self.dropout,
                     time_harmonics=self.time_harmonics, geometry_injection=self.geometry_injection,
                     injection_blocks=self.injection_blocks, checkpoint_blocks=self.checkpoint_blocks)
            if self.pair:
                d["residual"] = self.residual
            return d
        return dict(width=self.width, depth=self.depth, activation=self.activation,
                    time_harmonics=self.time_harmonics, fourier_features=self.fourier_features,
                    fourier_scale=self.fourier_scale, fourier_seed=self.seed)

    def eval_snapshots(self, num_snapshots: int) -> List[int]:
        return list(range(self.eval_snapshot_offset % self.eval_snapshot_stride, num_snapshots,
                          self.eval_snapshot_stride))

    def eval_sources(self) -> List[int]:
        """The source snapshots of the pair formulation's validation, from ``pair_eval_sources``."""
        return [int(v) for v in str(self.pair_eval_sources).split(",") if v.strip()]

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> "TrainConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            raise ValueError(f"unknown config keys: {unknown}")
        return cls(**d)

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        hints = typing.get_type_hints(cls)
        for f in dataclasses.fields(cls):
            flag = "--" + f.name.replace("_", "-")
            tp = hints[f.name]
            if typing.get_origin(tp) is typing.Union:  # Optional[X]
                tp = next(a for a in typing.get_args(tp) if a is not type(None))
            if tp is bool:
                parser.add_argument(flag, dest=f.name, action=argparse.BooleanOptionalAction, default=None)
            else:
                parser.add_argument(flag, dest=f.name, type=tp, default=None, metavar=tp.__name__.upper())

    @classmethod
    def from_namespace(cls, args: argparse.Namespace, base: Optional[dict] = None) -> "TrainConfig":
        d = dict(base or {})
        for f in dataclasses.fields(cls):
            v = getattr(args, f.name, None)
            if v is not None:
                d[f.name] = v
        return cls.from_dict(d)
