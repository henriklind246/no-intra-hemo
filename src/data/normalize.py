"""Normalization of the operator's inputs and outputs (``aneug normalization``).

The operator maps, for one geometry,

    per point   x, y, z, wall_distance, geodesic_inlet, geodesic_outlet3,
                geodesic_outlet4, geodesic_aneurysm             (N, 8)
    per case    the outlet flow split                           (S,)
    per query   the prediction time, as a phase of the cycle    scalar
        ->
    per point   u, v, w, gauge pressure                         (N, 4)

``Normalization`` holds the constants, all taken from the training cases of a
split only, and converts both ways. The rules:

* Outputs and distances are only scaled, never shifted, so their physical
  zeros stay at zero: no-slip velocity at the wall, zero distance on the wall
  or a cap, and zero gauge pressure at the reference point.
* Velocity: one scale shared by u, v and w (the RMS velocity component), so a
  velocity vector keeps its direction.
* Pressure: the solver pins the pressure level at the coordinate origin to the
  operating pressure, 101325 Pa (checked on MSI: the volume point nearest the
  origin stays within 15 Pa of it in every snapshot). The target is gauge
  pressure ``p - 101325`` divided by its RMS. So only pressure differences
  carry physics; the offset is a convention the model can learn, because the
  origin is always inside the fluid.
* Distances: each geometry channel divided by its own RMS (wall distances are
  about 50 times smaller than geodesics).
* Directional inputs (optional, ``--directional``; see directions.py): the
  wall normal, inlet direction and inlet normal are dimensionless vectors of
  about unit length and keep scale 1, so they keep their direction and
  rotate like the coordinates; the local diameter is divided by its RMS.
* Coordinates: divided by one length, the largest absolute coordinate of any
  training case, so the frame is kept (no rotation, no per-axis stretch) and
  the origin, the pressure reference, stays at zero. Values lie in [-1, 1].
* Canonical frame (optional, ``--canonical``; see canonical.py): each case
  is first rotated about the origin into its own frame (inlet normal along
  z, a reference direction towards x), with its velocity and vector
  inputs; the reference is the rule best conditioned on the training cases
  (``canonical_axis``). The coordinate
  scale is then the largest distance from the origin over the training
  cases, so the rotated coordinates stay in [-1, 1].
* Flow split: each value standardized over the training cases (z-score); the
  raw fractions vary over a narrow range.
* Time: snapshot ``k`` of ``T`` is phase ``k / T`` in [0, 1). The physical
  snapshot times are not in the dataset, so the phase assumes evenly spaced
  snapshots over one cycle. ``periodic_time_features`` turns phases into
  sin/cos pairs for models that need the periodicity built in.

Flow-split order: the operator needs the values in outlet order (node type 3,
node type 4), the order of the geodesic_outlet3/4 channels. flowsplit_ratio.txt
is in that order for most cases but reversed for some: ``aneug outlets``
measures the flow leaving each outlet, and the cases it confidently finds
reversed are stored here (``flow_split_swapped``) and reversed by
``case_flow_split``, both for the statistics and in the datasets. Cases whose
measurement failed are listed in ``flow_split_unreliable`` and keep the file
order.

Inflow: the inlet flow differs between cases (15% spread), but the mean inlet
velocity does not (2.5%; flow and inlet area correlate 0.99), so the inlet
condition is one velocity waveform for every case and the inflow follows from
the geometry. It is therefore not a separate input.

The constants are saved as JSON next to the split (``aneug normalization``)
and should be committed with it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np

from .layout import natural_key
from .provenance import provenance

PRESSURE_REFERENCE_PA = 101325.0
VELOCITY_CHANNELS = ("x_velocity", "y_velocity", "z_velocity")
PRESSURE_CHANNEL = "absolute_pressure"
TARGET_CHANNELS = ("u", "v", "w", "gauge_pressure")
COORDINATE_INPUTS = ("x", "y", "z")
NORMALIZATION_VERSION = 2


def _ordered(values: Optional[Sequence[float]], swap: bool) -> Optional[List[float]]:
    if values is None:
        return None
    return list(values)[::-1] if swap else list(values)


def _rms(stats: dict, offset: float = 0.0) -> float:
    """Root mean square of a channel about ``offset``, from its mean and std."""
    return float(np.sqrt(stats["std"] ** 2 + (stats["mean"] - offset) ** 2))


def periodic_time_features(phase: np.ndarray, harmonics: int = 1) -> np.ndarray:
    """(..., 2 * harmonics): sin and cos of 2 pi k phase for k = 1..harmonics."""
    phase = np.asarray(phase, dtype=np.float64)[..., None]
    k = np.arange(1, harmonics + 1)
    a = 2 * np.pi * k * phase
    return np.concatenate([np.sin(a), np.cos(a)], axis=-1).astype(np.float32)


@dataclass
class Normalization:
    """Constants and conversions for the operator's inputs and outputs."""

    coordinate_scale: float
    geometry_channels: List[str]
    geometry_scale: List[float]
    velocity_scale: float
    pressure_scale: float
    flow_split_mean: List[float]
    flow_split_std: List[float]
    pressure_reference: float = PRESSURE_REFERENCE_PA
    flow_split_swapped: List[str] = field(default_factory=list)
    flow_split_unreliable: List[str] = field(default_factory=list)
    # Directional inputs after the geometry channels (``aneug directions``); none by default.
    directional_channels: List[str] = field(default_factory=list)
    directional_scale: List[float] = field(default_factory=list)
    # Rotate every case into its canonical frame (canonical.py) before normalizing, x axis by this rule.
    canonical_frame: bool = False
    canonical_axis: str = "sac"
    source: dict = field(default_factory=dict)

    # --- construction ------------------------------------------------------

    @classmethod
    def from_split(cls, split, out_root: Path, *, swapped: Iterable[str] = (),
                   unreliable: Iterable[str] = (), directional: Sequence[str] = (), canonical: bool = False,
                   source: Optional[dict] = None) -> "Normalization":
        """Constants from the training cases of ``split`` (a ``Split``).

        ``swapped``: cases whose flowsplit_ratio.txt lists the outlets in the
        reverse order (from ``outlets.flow_split_order``); ``unreliable``:
        cases where that could not be measured. Both are kept in the result.
        ``directional``: groups of directional inputs to add (``["all"]`` or
        names from ``directions.GROUPS``); every training case needs them.
        ``canonical``: rotate each case into its canonical frame (needs the
        directional stage for the inlet normal); the coordinate scale is then
        the largest distance from the origin, which rotations keep, so the
        rotated coordinates stay in [-1, 1].
        """
        swapped = sorted(set(swapped), key=natural_key)
        cases = split.cases(out_root, "train")
        stats = split.train_stats
        sol, geo = stats["solution"], stats["geometry"]

        if canonical:
            missing = [c.case_id for c in cases if not c.has_directions]
            if missing:
                raise ValueError(f"the canonical frame needs the inlet normal of `aneug directions`; "
                                 f"{len(missing)} training case(s) lack it, e.g. {missing[:3]}")
            coord = max(_largest_corner_norm(c.metadata["coordinate_bbox"]) for c in cases)
            from .canonical import choose_axis_rule

            axis_rule, axis_stats = choose_axis_rule(cases)
        else:
            coord = max(float(np.abs(np.r_[c.metadata["coordinate_bbox"]["min"],
                                           c.metadata["coordinate_bbox"]["max"]]).max()) for c in cases)
        splits = [_ordered(c.flow_split, c.case_id in swapped) for c in cases]
        if any(s is None for s in splits):
            missing = [c.case_id for c, s in zip(cases, splits) if s is None]
            raise ValueError(f"{len(missing)} training case(s) have no flow split, e.g. {missing[:3]}")
        lengths = {len(s) for s in splits}
        if len(lengths) != 1:
            raise ValueError(f"flow splits have different lengths across training cases: {sorted(lengths)}")
        fs = np.asarray(splits, dtype=np.float64)
        fs_std = fs.std(axis=0)

        channels = list(geo)
        dir_channels, dir_scale = _directional_constants(cases, directional)
        return cls(
            coordinate_scale=coord,
            geometry_channels=channels,
            geometry_scale=[_rms(geo[c]) for c in channels],
            velocity_scale=float(np.sqrt(np.mean([_rms(sol[c]) ** 2 for c in VELOCITY_CHANNELS]))),
            pressure_scale=_rms(sol[PRESSURE_CHANNEL], PRESSURE_REFERENCE_PA),
            flow_split_mean=fs.mean(axis=0).tolist(),
            # A split that never varies would divide by zero; leave it unscaled.
            flow_split_std=np.where(fs_std > 1e-12, fs_std, 1.0).tolist(),
            flow_split_swapped=swapped,
            flow_split_unreliable=sorted(set(unreliable), key=natural_key),
            directional_channels=dir_channels,
            directional_scale=dir_scale,
            canonical_frame=bool(canonical),
            canonical_axis=axis_rule if canonical else "sac",
            source={"split": split.name, "eligible_sha256": split.document.get("eligible_sha256"),
                    "num_train_cases": len(cases),
                    **({"canonical_axis_rules_on_training_cases": axis_stats} if canonical else {}),
                    **(source or {})},
        )

    # --- inputs ------------------------------------------------------------

    @property
    def input_channels(self) -> List[str]:
        return list(COORDINATE_INPUTS) + list(self.geometry_channels) + list(self.directional_channels)

    @property
    def num_flow_split(self) -> int:
        return len(self.flow_split_mean)

    def point_inputs(self, coordinates: np.ndarray, geometry_features: np.ndarray,
                     directional: Optional[np.ndarray] = None) -> np.ndarray:
        """(K, 3) coordinates in m, (K, G) geometry features in m and, if this normalization has
        directional channels, (K, D) directional inputs (``ProcessedCase.directional_inputs``)
        -> (K, 3 + G + D) float32."""
        x = np.asarray(coordinates, dtype=np.float32) / np.float32(self.coordinate_scale)
        g = np.asarray(geometry_features, dtype=np.float32) / np.asarray(self.geometry_scale, dtype=np.float32)
        parts = [x, g]
        if self.directional_channels:
            if directional is None or directional.shape[-1] != len(self.directional_channels):
                raise ValueError(f"expected the {len(self.directional_channels)} directional inputs "
                                 f"{self.directional_channels}")
            parts.append(np.asarray(directional, dtype=np.float32)
                         / np.asarray(self.directional_scale, dtype=np.float32))
        return np.concatenate(parts, axis=-1)

    def case_flow_split(self, case) -> Optional[List[float]]:
        """A case's flow split in outlet order (node type 3, node type 4), not normalized."""
        return _ordered(case.flow_split, case.case_id in self.flow_split_swapped)

    def flow_split(self, values: Sequence[float]) -> np.ndarray:
        v = np.asarray(values, dtype=np.float64)
        if v.shape[-1] != self.num_flow_split:
            raise ValueError(f"expected {self.num_flow_split} flow-split values, got {v.shape[-1]}")
        return ((v - self.flow_split_mean) / self.flow_split_std).astype(np.float32)

    @staticmethod
    def phase(snapshot: np.ndarray, num_snapshots: int) -> np.ndarray:
        """Snapshot index -> phase in [0, 1), assuming evenly spaced snapshots over one cycle."""
        return (np.asarray(snapshot, dtype=np.float64) / num_snapshots).astype(np.float32)

    # --- outputs -----------------------------------------------------------

    @property
    def target_scale(self) -> np.ndarray:
        v = np.float32(self.velocity_scale)
        return np.array([v, v, v, self.pressure_scale], dtype=np.float32)

    def targets(self, solution: np.ndarray) -> np.ndarray:
        """(..., 4) u, v, w in m/s and absolute pressure in Pa -> normalized (..., 4) float32."""
        y = np.array(solution, dtype=np.float32)
        y[..., 3] -= np.float32(self.pressure_reference)
        return y / self.target_scale

    def physical(self, normalized: np.ndarray, *, absolute_pressure: bool = False) -> np.ndarray:
        """Normalized outputs -> u, v, w in m/s and gauge pressure in Pa (or absolute, if asked)."""
        y = np.asarray(normalized, dtype=np.float32) * self.target_scale
        if absolute_pressure:
            y = y.copy()
            y[..., 3] += np.float32(self.pressure_reference)
        return y

    # --- storage -----------------------------------------------------------

    def to_dict(self) -> dict:
        return {"normalization_version": NORMALIZATION_VERSION, "input_channels": self.input_channels,
                "target_channels": list(TARGET_CHANNELS), **asdict(self)}

    @classmethod
    def from_dict(cls, d: dict) -> "Normalization":
        if d.get("normalization_version") != NORMALIZATION_VERSION:
            raise ValueError(f"normalization version {d.get('normalization_version')}, "
                             f"expected {NORMALIZATION_VERSION}")
        names = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in names})

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = self.to_dict()
        doc["provenance"] = provenance()
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(doc, indent=2) + "\n")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> "Normalization":
        return cls.from_dict(json.loads(Path(path).read_text()))


def normalization_path(split_path: Path, *, directional: bool = False, canonical: bool = False) -> Path:
    """splits/default.json -> splits/default[.directional][.canonical].normalization.json"""
    split_path = Path(split_path)
    tags = ".directional" * bool(directional) + ".canonical" * bool(canonical)
    return split_path.with_name(f"{split_path.stem}{tags}.normalization.json")


def _largest_corner_norm(bbox: dict) -> float:
    """The largest distance from the origin of any point in the box: a bound that rotations keep."""
    lo, hi = np.asarray(bbox["min"], dtype=np.float64), np.asarray(bbox["max"], dtype=np.float64)
    return float(np.linalg.norm(np.maximum(np.abs(lo), np.abs(hi))))


def _directional_constants(cases, groups: Sequence[str]):
    """Channel names and scales of the directional inputs: vectors are dimensionless (about unit
    length) and keep scale 1, so they keep their direction and rotate like the coordinates;
    the local diameter is divided by its RMS over the training cases."""
    from .directions import SCALAR_CHANNELS, channels_for
    from .stats import ChannelStats, pool

    if not groups:
        return [], []
    channels = channels_for(groups)
    missing = [c.case_id for c in cases if not c.has_directions]
    if missing:
        raise ValueError(f"{len(missing)} training case(s) have no directional features (run `aneug "
                         f"directions`), e.g. {missing[:3]}")
    scale = []
    for ch in channels:
        if ch in SCALAR_CHANNELS:
            point = cases[0].directional["point_channels"]
            st = pool((ChannelStats.from_dict(c.directional["feature_stats"], point) for c in cases),
                      len(point)).to_dict(point)[ch]
            scale.append(_rms(st))
        else:
            scale.append(1.0)
    return channels, scale
