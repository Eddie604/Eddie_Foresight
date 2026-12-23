"""Learned prior over eight regressors, using only the current support set."""

from functools import lru_cache
from importlib.resources import files
from io import BytesIO

import numpy as np

NAMES = (
    "linear",
    "poly2",
    "poly3",
    "rbf_half",
    "rbf_one",
    "rbf_two",
    "matern32",
    "laplace",
)
RIDGE = 1e-3


def _matrix(x):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a finite nonempty matrix")
    return x


def _batch_kernels(x, z):
    # Inputs [batch, points, coordinates]. No centering or scaling here.
    dot = x @ z.swapaxes(-1, -2)
    r2 = np.maximum(
        0.0, (x * x).sum(-1)[:, :, None] + (z * z).sum(-1)[:, None, :] - 2 * dot
    )
    r = np.sqrt(r2)
    t = np.sqrt(3.0) * r
    return np.stack(
        (
            dot,
            (1 + dot) ** 2,
            (1 + dot) ** 3,
            np.exp(-2 * r2),
            np.exp(-0.5 * r2),
            np.exp(-0.125 * r2),
            (1 + t) * np.exp(-t),
            np.exp(-r),
        ),
        axis=1,
    )


def kernels(X, Z):
    """Raw [8,n,m] kernels. Pass X and Z in the same normalized coordinates."""
    x, z = _matrix(X), _matrix(Z)
    if x.shape[1] != z.shape[1]:
        raise ValueError("Coordinate count mismatch")
    return _batch_kernels(x[None], z[None])[0]


def _normalize(X, y):
    center = X.mean(1, keepdims=True)
    sd = X.std(1, keepdims=True)
    scale = np.where(sd > 0, sd, 1.0) * np.sqrt(X.shape[-1])
    ys = np.maximum(y.std(1, keepdims=True), 1e-12)
    return (X - center) / scale, (y - y.mean(1, keepdims=True)) / ys, center, scale, ys


def _evidence(x, y):
    # Closed-form leave-one-row-out residuals hold normalization and kernel fixed.
    k = _batch_kernels(x, x)
    n = x.shape[1]
    s = np.maximum(k.diagonal(axis1=-2, axis2=-1).mean(-1), 1e-12)[:, :, None, None]
    k /= s
    precision = np.linalg.inv(k + RIDGE * np.eye(n))
    alpha = (precision @ y[:, None, :, None])[..., 0]
    diag = precision.diagonal(axis1=-2, axis2=-1)
    err = alpha / diag
    loss = (err**2).mean(-1)
    # Profiled GP likelihood proxies and label alignment. All are scalar per kernel.
    quadratic = np.maximum((alpha * y[:, None]).mean(-1), 0.0)
    logdet = -np.linalg.slogdet(precision)[1] / n
    align = ((k @ y[:, None, :, None])[..., 0] * y[:, None]).mean(-1) / n
    f = np.concatenate(
        [
            np.column_stack((np.full(len(x), x.shape[-1]), np.max(np.abs(y), axis=1))),
            np.log(loss + 1e-10),
            np.log(np.abs(err).mean(-1) + 1e-6),
            np.log(quadratic + 1e-8),
            logdet,
            align,
        ],
        axis=1,
    )
    return f, k, s, alpha, loss


def _forward(p, f):
    a = np.clip((f - p["mean"]) / p["scale"], -6, 6)
    h = np.tanh(a @ p["w"] + p["b"])
    logits = h @ p["v"] + p["d"]
    scores = np.exp(logits - logits.max(-1, keepdims=True))
    return a, h, scores / scores.sum(-1, keepdims=True)


@lru_cache(maxsize=1)
def _params():
    with np.load(
        BytesIO(files("rinko").joinpath("prior.npz").read_bytes()), allow_pickle=False
    ) as obj:
        return dict(obj)


def weights(X, y):
    """Predict eight nonnegative mixture coefficients for already fitted regressors.

    Re-standardizes features and responses from the support set. Training uses 12
    observations in 1--4 dimensions. Other shapes have no transfer guarantee.
    """
    x, y = _matrix(X), np.asarray(y, dtype=float)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("Expected one finite label per observation")
    if len(x) < 3 or np.ptp(y) == 0.0 or np.max(np.ptp(x, axis=0)) == 0.0:
        return np.full(8, 1 / 8)
    xn, yn, *_ = _normalize(x[None], y[None])
    f, *_ = _evidence(xn, yn)
    return _forward(_params(), f)[2][0]
