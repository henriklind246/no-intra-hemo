"""Rotations and reflections of the flow problem: training augmentation and equivariance tests.

For an orthogonal matrix R about the origin (a rotation, det +1, or a rotation
with a reflection, det -1), the rotated geometry with the rotated boundary
conditions has the rotated flow:

    x' = R x,    u'(R x, t) = R u(x, t),    p'(R x, t) = p(x, t),

and every other input is unchanged: the wall distance, the geodesic
distances and the local diameter (scalars of the geometry), the outlet flow
split (the outlets keep their identities) and the time. Vector inputs (the
directional features: wall normal, inlet direction, inlet normal) rotate
like the coordinates. The origin stays where it is, and so does the
point where the solver pins the pressure, so gauge pressure is unchanged too.

The normalization divides the coordinates by one scale, the three velocity
components by one scale, and leaves the vector inputs unscaled, so R applies
to the normalized values unchanged; nothing has to be done in physical units.

    random_orthogonal(rng, n, reflections=..., max_angle=...)   (n, 3, 3) matrices
    transform_inputs(inputs, R, vectors)   every 3-vector input v -> R v (inputs (B, K, P); ``vectors``
                                     are the first indices of the vectors, (0,) = the coordinates)
    transform_targets(y, R)          velocity u -> R u     (y (B, s, K, 4), u = y[..., :3])
    untransform_outputs(y, R)        velocity u -> R^T u   (back to the original frame)
    input_vectors(norm)              those first indices for a normalization's inputs; refuses
                                     channels it does not know how to transform
"""

from __future__ import annotations

import numpy as np
import torch

from ..data.directions import GROUPS, SCALAR_CHANNELS, VECTOR_GROUPS
from ..data.geometry import FEATURE_CHANNELS

AUGMENT_MODES = ("none", "rotation", "rotation_reflection")
# Input channels that are scalars (unchanged by R), and vector channels (x, y, z, rotated with the
# coordinates). Augmentation refuses inputs in neither, rather than transform them wrongly.
INVARIANT_CHANNELS = frozenset(FEATURE_CHANNELS) | frozenset(SCALAR_CHANNELS)
VECTOR_CHANNELS = {GROUPS[g]: g for g in VECTOR_GROUPS}


def random_orthogonal(rng: np.random.Generator, n: int, *, reflections: bool = False,
                      max_angle: float = 180.0) -> np.ndarray:
    """``n`` random orthogonal 3 x 3 matrices, float64 (n, 3, 3).

    With ``max_angle`` 180 (degrees) the rotations are uniform over all
    rotations (Haar measure); below that, a rotation by an angle uniform in
    [-max_angle, max_angle] about a uniformly random axis. With
    ``reflections`` half of them, at random, also mirror the x axis first
    (det -1); with uniform rotations that is uniform over all orthogonal
    matrices.
    """
    if not 0 < max_angle <= 180:
        raise ValueError("max_angle must be in (0, 180] degrees")
    if max_angle >= 180:
        q, r = np.linalg.qr(rng.standard_normal((n, 3, 3)))
        q = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]  # Haar on O(3)
        q[np.linalg.det(q) < 0, :, 0] *= -1  # -> Haar on SO(3)
    else:
        axis = rng.standard_normal((n, 3))
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        angle = np.deg2rad(rng.uniform(-max_angle, max_angle, n))
        k = np.zeros((n, 3, 3))
        k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
        k -= k.transpose(0, 2, 1)
        s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
        q = np.eye(3) + s * k + (1 - c) * (k @ k)  # Rodrigues
    if reflections:
        mirror = rng.random(n) < 0.5
        q[mirror] = q[mirror] @ np.diag([-1.0, 1.0, 1.0])
    return q


def _rows(v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Row vectors v (B, ..., 3) times m (B, 3, 3), for each batch item."""
    shape = v.shape
    return (v.reshape(shape[0], -1, 3) @ m.to(v.dtype)).reshape(shape)


def transform_inputs(inputs: torch.Tensor, R: torch.Tensor, vectors=(0,)) -> torch.Tensor:
    """inputs (B, K, P); R (B, 3, 3); ``vectors``: the first index of each 3-vector input (the
    coordinates are at 0). Returns a new tensor."""
    out = inputs.clone()
    for i in vectors:
        out[..., i:i + 3] = _rows(inputs[..., i:i + 3], R.transpose(1, 2))
    return out


def transform_targets(y: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """y (B, s, K, 4) with the velocity first; R (B, 3, 3). Returns a new tensor."""
    out = y.clone()
    out[..., :3] = _rows(y[..., :3], R.transpose(1, 2))
    return out


def untransform_outputs(y: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """The inverse of ``transform_targets``: velocity back to the original frame (R^T u)."""
    out = y.clone()
    out[..., :3] = _rows(y[..., :3], R)
    return out


def input_vectors(norm) -> tuple:
    """First indices of the 3-vector inputs of ``norm.input_channels``: the coordinates (0) and any
    vector directional group. Raises for a channel that is neither a known scalar nor in a known vector."""
    names = list(norm.input_channels)
    vectors, i = [0], 3
    while i < len(names):
        group = tuple(names[i:i + 3])
        if group in VECTOR_CHANNELS:
            vectors.append(i)
            i += 3
        elif names[i] in INVARIANT_CHANNELS:
            i += 1
        else:
            raise ValueError(f"rotating the inputs needs to know how input {names[i]!r} transforms: it is "
                             f"neither a known scalar nor part of a known x, y, z vector")
    return tuple(vectors)
