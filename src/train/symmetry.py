"""Rotations and reflections of the flow problem: training augmentation and equivariance tests.

For an orthogonal matrix R about the origin (a rotation, det +1, or a rotation
with a reflection, det -1), the rotated geometry with the rotated boundary
conditions has the rotated flow:

    x' = R x,    u'(R x, t) = R u(x, t),    p'(R x, t) = p(x, t),

and every other input is unchanged: the wall distance and the geodesic
distances (scalars of the geometry), the outlet flow split (the outlets keep
their identities) and the time. The origin stays where it is, and so does the
point where the solver pins the pressure, so gauge pressure is unchanged too.

The normalization divides the coordinates by one scale and the three velocity
components by one scale, so R applies to the normalized values unchanged;
nothing has to be done in physical units.

    random_orthogonal(rng, n, reflections=..., max_angle=...)   (n, 3, 3) matrices
    transform_inputs(inputs, R)      coordinates x -> R x  (inputs (B, K, P), x = inputs[..., :3])
    transform_targets(y, R)          velocity u -> R u     (y (B, s, K, 4), u = y[..., :3])
    untransform_outputs(y, R)        velocity u -> R^T u   (back to the original frame)
    check_invariant_inputs(norm)     refuses geometry channels that would have to rotate
"""

from __future__ import annotations

import numpy as np
import torch

from ..data.geometry import FEATURE_CHANNELS

AUGMENT_MODES = ("none", "rotation", "rotation_reflection")
# Geometry channels that are scalars (unchanged by R). A vector channel (a gradient or a normal) would
# have to rotate with the coordinates, so augmentation refuses channels it does not know.
INVARIANT_GEOMETRY_CHANNELS = frozenset(FEATURE_CHANNELS)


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


def transform_inputs(inputs: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """inputs (B, K, P) with the coordinates first; R (B, 3, 3). Returns a new tensor."""
    out = inputs.clone()
    out[..., :3] = _rows(inputs[..., :3], R.transpose(1, 2))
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


def check_invariant_inputs(norm) -> None:
    other = [c for c in norm.geometry_channels if c not in INVARIANT_GEOMETRY_CHANNELS]
    if other:
        raise ValueError(f"rotating the inputs needs every geometry channel to be a scalar; not known to be: "
                         f"{other} (vector channels must be rotated too)")
