"""Models mapping a geometry, flow split and time to the flow field.

All models take normalized inputs from ``src.data.dataset`` and return
normalized outputs:
    forward(inputs (B, K, 8), flow_split (B, 2), time (B, s)) -> (B, s, K, 4)

    mlp       PointwiseMLP, the baseline: every point on its own (mlp.py)
    linearno  TimeConditionedLinearNO: linear attention over the whole point
              cloud, conditioned on time and flow split (linearno.py)

Pair models (the source-target formulation, ``is_pair_model``) also take
the field at a source time and predict the field at the target times:
    forward(inputs, flow_split, time, source (B, K, 4), source_time (B,)) -> (B, s, K, 4)

    pair_linearno  PairLinearNO: the LinearNO above with the source field in
                   its lifting and the source phase and lead in its
                   conditioning, residual output (pair_linearno.py)

Models whose output at a point depends on other points (attention) also
define ``forward_field(chunks, flow_split, time)``, which evaluates a whole
field given as a list of point chunks exactly. ``predict_field`` uses it when
it exists and otherwise predicts each chunk on its own.

``build_model(name, **config)`` creates one; checkpoints store the name and
the model's ``config`` so ``build_model`` can rebuild it.
"""

from __future__ import annotations

from typing import List

from .linearno import TimeConditionedLinearNO
from .mlp import PointwiseMLP
from .pair_linearno import PairLinearNO

MODELS = {"mlp": PointwiseMLP, "linearno": TimeConditionedLinearNO, "pair_linearno": PairLinearNO}
# Models of the source-target pair formulation (trained on SampledPairs, evaluated on PairField).
PAIR_MODELS = frozenset({"pair_linearno"})


def is_pair_model(name: str) -> bool:
    return name in PAIR_MODELS


def build_model(name: str, **config):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; available: {sorted(MODELS)}")
    return MODELS[name](**config)


def predict_field(model, chunks: List, flow_split, time) -> List:
    """Predict one field given as a list of (B, K_i, P) point chunks; returns (B, s, K_i, out) per chunk."""
    if hasattr(model, "forward_field"):
        return model.forward_field(chunks, flow_split, time)
    return [model(c, flow_split, time) for c in chunks]


def predict_pair_field(model, chunks: List, flow_split, time, sources: List, source_time) -> List:
    """``predict_field`` for pair models: ``sources`` (B, K_i, 4) are the source field at the chunks' points."""
    if hasattr(model, "forward_field"):
        return model.forward_field(chunks, flow_split, time, sources, source_time)
    return [model(c, flow_split, time, src, source_time) for c, src in zip(chunks, sources)]


__all__ = ["MODELS", "PAIR_MODELS", "PairLinearNO", "PointwiseMLP", "TimeConditionedLinearNO", "build_model",
           "is_pair_model", "predict_field", "predict_pair_field"]
