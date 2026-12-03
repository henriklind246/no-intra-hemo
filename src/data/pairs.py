"""All-to-all source-target pairs of snapshots, for the pair formulation (model ``pair_linearno``).

The pair operator predicts the field of a case at a target snapshot t_t from
its field at a source snapshot t_s,

    G(geometry, flow split, u_s, p_s, t_s, t_t)(x) -> u_t(x), p_t(x),

and is trained on every pair of a training case's snapshots ("all-to-all",
as in the all2all training of Poseidon, Herde et al. 2024). With T snapshots
per case the pair set (``mode``) is

    forward   every t_t > t_s: T (T - 1) / 2 pairs (3160 for T = 80)
    all       every t_t != t_s: T (T - 1) pairs (6320). The snapshots are one
              periodic cycle, so a pair with t_t < t_s is the prediction
              forward across the end of the cycle; the lead is taken mod T.

Identity pairs (t_t = t_s) are left out: with the residual output they only
teach the model to output zero. An epoch of ``SampledPairs`` visits every
(case, pair) once, each with a fresh random point subset.

    pair_valid(s, t, mode)                     is (s, t) in the pair set
    pair_list(T, mode)                         (n, 2) array of every (source, target)
    eval_pairs(sources, targets, T, mode)      the valid pairs from the given sources to the given targets
    rollout_pairs(origin, step, T, mode)       the chain origin -> origin + step -> ... over the cycle

Datasets: items as in ``dataset.py`` (``targets``, ``time`` and ``snapshots``
are the target's), plus the source at the same points:

    source           (K, 4)  u, v, w, gauge pressure at the source snapshot, normalized like the targets
                             (and in the canonical frame, if the normalization uses one)
    source_time      ()      its phase in [0, 1)
    source_snapshot  ()      its snapshot index
    origin           ()      ``PairField`` only: the true snapshot a rollout started from
                             (equal to source_snapshot for one-step pairs)

``SampledPairs`` (training) is ``SampledPoints`` over (case, pair) items;
with ``snapshots > 1`` an item has that many targets of the same source (the
pair's target and random other valid targets), which reads the source and
the geometry once for several targets. ``PairField`` (evaluation) is
``FullField`` over (case, pair): every point, in chunks.

Lead-time curriculum (``CurriculumSampler``, as in the heat-conduction
project's ``set_curriculum_fraction``): the pairs are ranked by their lead
(or, ``by="cycle_distance"``, by how far apart the two phases are on the
periodic cycle, min(lead, T - lead)), and over the first ``steps`` training
steps, in ``stages`` equal stages, stage s draws only the pairs whose lead is
at most (s + 1) / stages of the largest; after that, every pair. The heat
project grew the allowed lead once per epoch; an epoch of all pairs here is
far longer than a run, so the stages are counted in steps instead. Every
case is in every stage.
"""

from __future__ import annotations

import bisect
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .dataset import SampledPoints, _CaseDataset
from .normalize import Normalization

PAIR_MODES = ("forward", "all")
CURRICULUM_KEYS = ("lead", "cycle_distance")
# Epoch numbers of the curriculum's keys (their point draws), apart from those of the later full epochs.
_CURRICULUM_EPOCH = 1_000_000


def check_mode(mode: str) -> str:
    if mode not in PAIR_MODES:
        raise ValueError(f"pair mode must be one of {PAIR_MODES}, not {mode!r}")
    return mode


def pair_valid(source: int, target: int, mode: str) -> bool:
    return target > source if check_mode(mode) == "forward" else target != source


def pair_list(num_snapshots: int, mode: str) -> np.ndarray:
    """(n, 2) int64 array of every (source, target) pair of ``mode``, sorted by source then target."""
    T = num_snapshots
    pairs = [(s, t) for s in range(T) for t in range(T) if pair_valid(s, t, mode)]
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def lead(source, target, num_snapshots: int):
    """Snapshots from source to target, forward over the periodic cycle: (target - source) mod T."""
    return (np.asarray(target) - np.asarray(source)) % num_snapshots


def _check_snapshots(snapshots: Sequence[int], T: int, what: str) -> None:
    bad = [int(s) for s in snapshots if not 0 <= int(s) < T]
    if bad:
        raise ValueError(f"{what} {bad[:5]} outside the {T} snapshots")


def eval_pairs(sources: Sequence[int], targets: Sequence[int], num_snapshots: int, mode: str) -> List[Tuple[int, int]]:
    """Every valid (source, target) pair from ``sources`` to ``targets`` (a target equal to its source,
    or before it in forward mode, is skipped)."""
    _check_snapshots(sources, num_snapshots, "source snapshots")
    _check_snapshots(targets, num_snapshots, "target snapshots")
    pairs = [(int(s), int(t)) for s in sources for t in targets if pair_valid(int(s), int(t), mode)]
    if not pairs:
        raise ValueError(f"no valid {mode} pairs from sources {list(sources)} to targets {list(targets)[:10]}")
    return pairs


def rollout_pairs(origin: int, step: int, num_snapshots: int, mode: str) -> List[Tuple[int, int]]:
    """The autoregressive chain from snapshot ``origin`` in steps of ``step`` snapshots: (origin,
    origin + step), (origin + step, origin + 2 step), ... In forward mode it stops at the end of the
    cycle; in ``all`` mode it wraps around and covers one cycle (leads up to T - 1)."""
    T = num_snapshots
    _check_snapshots([origin], T, "rollout origin")
    if not 1 <= step < T:
        raise ValueError(f"rollout step must be in [1, {T - 1}], not {step}")
    if check_mode(mode) == "forward":
        chain = list(range(origin, T, step))
    else:
        chain = [(origin + n * step) % T for n in range((T - 1) // step + 1)]
    if len(chain) < 2:
        raise ValueError(f"no forward rollout from snapshot {origin} in steps of {step} within {T} snapshots")
    return list(zip(chain[:-1], chain[1:]))


def _with_source(item: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """An item read at snapshots [source, targets...] -> the targets, with the source split off."""
    out = dict(item)
    out["source"] = item["targets"][0]
    out["source_time"] = np.asarray(item["time"][0])
    out["source_snapshot"] = np.asarray(item["snapshots"][0])
    out["targets"], out["time"], out["snapshots"] = item["targets"][1:], item["time"][1:], item["snapshots"][1:]
    return out


class SampledPairs(SampledPoints):
    """Random point subsets of every (case, source, target) triple; for training the pair operator."""

    def __init__(self, split, part: str, out_root: Path, normalization: Normalization, *, mode: str = "forward",
                 points: int = 16384, snapshots: int = 1, seed: int = 0, max_open_cases: int = 32,
                 cases: Optional[Sequence[str]] = None):
        super().__init__(split, part, out_root, normalization, points=points, snapshots=snapshots, seed=seed,
                         max_open_cases=max_open_cases, cases=cases)
        self.mode = check_mode(mode)
        self.pairs = pair_list(self.num_snapshots, mode)
        if not len(self.pairs):
            raise ValueError("pairs need cases with at least 2 snapshots")
        self._targets = [self.pairs[self.pairs[:, 0] == s, 1] for s in range(self.num_snapshots)]

    @property
    def pairs_per_case(self) -> int:
        return len(self.pairs)

    def __len__(self) -> int:
        return len(self.cases) * len(self.pairs)

    def __getitem__(self, key) -> Dict[str, np.ndarray]:
        """``key`` is an index, or an (epoch, index) pair as made by ``EpochSampler``."""
        epoch, index = (int(key[0]), int(key[1])) if isinstance(key, (tuple, list)) else (self.epoch, key)
        if not 0 <= index < len(self):
            raise IndexError(index)
        i, j = divmod(index, len(self.pairs))
        source, target = (int(v) for v in self.pairs[j])
        rng = np.random.default_rng([self.seed, epoch, index])
        n = self.cases[i].num_points
        pts = np.sort(rng.choice(n, self.points, replace=self.points > n))
        ts = np.array([target])
        if self.snapshots > 1:
            others = self._targets[source][self._targets[source] != target]
            extra = (rng.choice(others, self.snapshots - 1, replace=len(others) < self.snapshots - 1)
                     if len(others) else np.full(self.snapshots - 1, target))
            ts = np.concatenate([ts, extra])
        return _with_source(self._item(i, np.concatenate([[source], ts]), pts))


class PairField(_CaseDataset):
    """Every point of every (case, pair) field, in contiguous chunks; for evaluating the pair operator.

    ``pairs``: (source, target) snapshot pairs, the same for every case, in
    the order they are read (each case's pairs in turn). ``origins``: per
    pair, the true snapshot its chain starts from, for rollouts (default:
    the pair's source, i.e. one-step pairs).
    """

    def __init__(self, split, part: str, out_root: Path, normalization: Normalization, *,
                 pairs: Sequence[Tuple[int, int]], origins: Optional[Sequence[int]] = None, chunk: int = 65536,
                 max_open_cases: int = 4, cases: Optional[Sequence[str]] = None):
        super().__init__(split, part, out_root, normalization, max_open_cases=max_open_cases, cases=cases)
        if chunk < 1:
            raise ValueError("chunk must be at least 1")
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        if not len(pairs):
            raise ValueError("no pairs to evaluate")
        origins = pairs[:, 0] if origins is None else np.asarray(origins, dtype=np.int64).reshape(-1)
        if len(origins) != len(pairs):
            raise ValueError("give one origin per pair")
        self.pairs, self.origins, self.chunk = pairs, origins, chunk
        self._index = []  # (case, source, target, origin, start)
        for i, c in enumerate(self.cases):
            _check_snapshots(pairs.ravel(), c.num_snapshots, f"{c.case_id}: snapshots")
            for (s, t), o in zip(pairs, origins):
                self._index.extend((i, int(s), int(t), int(o), start) for start in range(0, c.num_points, chunk))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        i, s, t, o, start = self._index[index]
        pts = slice(start, min(start + self.chunk, self.cases[i].num_points))
        item = _with_source(self._item(i, np.array([s, t]), pts))
        item["origin"] = np.asarray(o, dtype=np.int64)
        item["sac"] = self._case(i).sac_mask[pts]
        return item


def curriculum_key(pairs: np.ndarray, num_snapshots: int, by: str = "lead") -> np.ndarray:
    """The curriculum's difficulty of each (source, target) pair, in snapshots: its lead (target - source
    mod T), or with ``by="cycle_distance"`` the distance of the two phases on the cycle, min(lead, T - lead)."""
    if by not in CURRICULUM_KEYS:
        raise ValueError(f"curriculum key must be one of {CURRICULUM_KEYS}, not {by!r}")
    d = lead(np.asarray(pairs)[:, 0], np.asarray(pairs)[:, 1], num_snapshots)
    return np.minimum(d, num_snapshots - d) if by == "cycle_distance" else d


class CurriculumSampler:
    """Endless (epoch, index) keys for ``SampledPairs`` with a lead-time curriculum; use instead of
    ``EpochSampler`` (same keys, so the same resumption: ``start = step * batch_size``).

    Training step ``k`` (keys ``k * batch_size`` to ``(k + 1) * batch_size - 1``) is
    in stage ``s`` while ``bounds[s] <= k < bounds[s + 1]``, with ``stages``
    equal stages over the first ``steps`` steps. Stage s draws from the items
    of every case whose pair has key at most (s + 1) / stages of the largest
    key, as shuffled epochs over those items (from seed, stage and epoch);
    from step ``steps`` on, shuffled epochs over all items as ``EpochSampler``.
    """

    def __init__(self, dataset: SampledPairs, *, steps: int, stages: int, batch_size: int, by: str = "lead",
                 seed: int = 0, start: int = 0):
        if steps < 1 or not 1 <= stages <= steps:
            raise ValueError("the curriculum needs at least 1 step and between 1 and that many stages")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        key = curriculum_key(dataset.pairs, dataset.num_snapshots, by)
        self.order = np.argsort(key, kind="stable")  # pair indices, smallest key first
        ranked = key[self.order]
        self.active = [max(1, int(np.searchsorted(ranked, (s + 1) / stages * ranked[-1], side="right")))
                       for s in range(stages)]
        self.max_keys = [int(ranked[a - 1]) for a in self.active]
        self.largest_key = int(ranked[-1])
        self.bounds = [s * steps // stages for s in range(stages + 1)]
        self.steps, self.stages, self.batch_size, self.by = steps, stages, batch_size, by
        self.num_cases, self.num_pairs = len(dataset.cases), len(dataset.pairs)
        self.seed, self.start = seed, start

    def stage(self, step: int) -> Optional[int]:
        """The stage of training step ``step``, or None once the curriculum is over."""
        if step >= self.steps:
            return None
        return bisect.bisect_right(self.bounds, step) - 1

    def max_key(self, step: int) -> int:
        """The largest key (lead or cycle distance, in snapshots) drawn at training step ``step``."""
        s = self.stage(step)
        return self.largest_key if s is None else self.max_keys[s]

    def __iter__(self) -> Iterator[Tuple[int, int]]:
        n, B = self.start, self.batch_size
        total = self.num_cases * self.num_pairs
        while True:
            s = self.stage(n // B)
            if s is not None:
                k = self.active[s]
                size = self.num_cases * k
                epoch, offset = divmod(n - self.bounds[s] * B, size)
                perm = np.random.default_rng([self.seed, 2, s, epoch]).permutation(size)
                end = self.bounds[s + 1] * B
                while n < end and offset < size:
                    case, a = divmod(int(perm[offset]), k)
                    yield (_CURRICULUM_EPOCH + 10_000 * s + epoch, case * self.num_pairs + int(self.order[a]))
                    n, offset = n + 1, offset + 1
            else:
                epoch, offset = divmod(n - self.steps * B, total)
                for i in np.random.default_rng([self.seed, epoch, 1]).permutation(total)[offset:]:
                    yield (epoch, int(i))
                    n += 1
