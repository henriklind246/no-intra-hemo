"""Source-target pair LinearNO: the flow at one time from the flow at another.

The direct formulation (``linearno``) maps the geometry, flow split and a
time to the flow field. The pair formulation maps a known field of the same
case at a source time to the field at a target time:

    G(geometry, flow split, u_s, p_s, t_s, t_t)(x) -> u_t(x), p_t(x),

with the residual output u_t = u_s + delta_u, p_t = p_s + delta_p
(``residual=True``), trained all-to-all on every pair of snapshots of each
training case (``src.data.pairs``).

The network is TimeConditionedLinearNO (linearno.py) with two changes:

* The lifting MLP takes the point inputs and the normalized source field
  (u, v, w, gauge pressure at the point), so the source enters every
  point's initial hidden state and the attention mixes it over the field.
  The FiLM geometry encoder still sees only the point inputs (the geometry
  is static).
* The condition vector, one per (item, target time), comes from the flow
  split and the sin/cos harmonics of the target phase, the source phase and
  the lead (t_t - t_s mod 1). The absolute phases stay in, not only the
  lead, because the inflow waveform depends on time: the same lead from
  systole and from diastole are different maps.

The output layer gives the change from the source; with ``residual`` the
source is added back in float32 (also under bfloat16 autocast), so a network
that outputs zero predicts persistence (the target equals the source).
Everything else, including the zero-initialized conditioning, the early
geometry injection and the exact chunked evaluation, is as in linearno.py.

Interface:
    forward(inputs (B, K, P), flow_split (B, S), time (B, s), source (B, K, 4), source_time (B,))
        -> (B, s, K, 4): s target times from one source each
    forward_field(chunks, flow_split, time, sources, source_time): ``chunks`` and ``sources`` are
        lists of (B, K_i, P) and (B, K_i, 4) for the same points -> list of (B, s, K_i, 4)
"""

from __future__ import annotations

from typing import List

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .linearno import ACTIVATIONS, TimeConditionedLinearNO, _mlp
from .mlp import time_features


class PairLinearNO(TimeConditionedLinearNO):
    def __init__(self, num_point_inputs: int = 8, num_flow_split: int = 2, num_outputs: int = 4, *,
                 residual: bool = True, **kwargs):
        super().__init__(num_point_inputs, num_flow_split, num_outputs, **kwargs)
        self.residual = residual
        self.config["residual"] = residual
        h, act = self.n_hidden, self.config["act"]
        # Lifting of the point inputs and the source field; condition on target, source and lead phases.
        self.preprocess = _mlp(num_point_inputs + num_outputs, 2 * h, h, act)
        self.condition = nn.Sequential(nn.Linear(num_flow_split + 6 * self.time_harmonics, h), ACTIVATIONS[act](),
                                       nn.Linear(h, h), nn.SiLU())
        self.preprocess.apply(self._init_weights)
        self.condition.apply(self._init_weights)

    def _pair_cond(self, flow_split: torch.Tensor, time: torch.Tensor, source_time: torch.Tensor):
        """(B, S), (B, s), (B,) -> shared block modulation (B * s, 6, H) and final modulation (B * s, 2, H)."""
        s, h = time.shape[1], self.time_harmonics
        ts = source_time.to(time.dtype)[:, None].expand(-1, s)
        lead = torch.remainder(time - ts, 1.0)
        g = torch.cat([flow_split[:, None, :].expand(-1, s, -1), time_features(time, h), time_features(ts, h),
                       time_features(lead, h)], -1)
        c = self.condition(g).reshape(-1, self.n_hidden)
        return (self.modulation(c).view(-1, 6, self.n_hidden),
                self.final_modulation(c).view(-1, 2, self.n_hidden))

    def _lift(self, inputs: torch.Tensor, source: torch.Tensor, s: int) -> torch.Tensor:
        return self._per_time(self.preprocess(torch.cat([inputs, source.to(inputs.dtype)], -1)), s) + self.placeholder

    def _output(self, delta: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        if not self.residual:
            return delta
        dtype = torch.promote_types(source.dtype, delta.dtype)  # float32 under bfloat16 autocast
        return source[:, None].to(dtype) + delta.to(dtype)

    def forward(self, inputs: torch.Tensor, flow_split: torch.Tensor, time: torch.Tensor, source: torch.Tensor,
                source_time: torch.Tensor) -> torch.Tensor:
        b, k, _ = inputs.shape
        s = time.shape[1]
        shared, final = self._pair_cond(flow_split, time, source_time)
        film = self._film(inputs, s)
        fx = self._lift(inputs, source, s)
        use_ckpt = self.checkpoint_blocks and self.training and torch.is_grad_enabled()
        for i, block in enumerate(self.blocks):
            fx = checkpoint(block, fx, shared, final, use_reentrant=False) if use_ckpt else block(fx, shared, final)
            if i in self.inject_after:
                fx = film[0] * fx + film[1]
        return self._output(fx.reshape(b, s, k, self.num_outputs), source)

    def forward_field(self, chunks: List[torch.Tensor], flow_split: torch.Tensor, time: torch.Tensor,
                      sources: List[torch.Tensor], source_time: torch.Tensor) -> List[torch.Tensor]:
        """The whole field given as chunks of points and the source at the same points (exact)."""
        if len(sources) != len(chunks):
            raise ValueError("give the source field in the same chunks as the inputs")
        b, s = flow_split.shape[0], time.shape[1]
        shared, final = self._pair_cond(flow_split, time, source_time)
        fx = [self._lift(x, src, s) for x, src in zip(chunks, sources)]
        for i, block in enumerate(self.blocks):
            fx = block.forward_chunks(fx, shared, final)
            if i in self.inject_after:
                fx = [self._apply_film(f, x, s) for f, x in zip(fx, chunks)]
        return [self._output(f.reshape(b, s, x.shape[1], self.num_outputs), src)
                for f, x, src in zip(fx, chunks, sources)]
