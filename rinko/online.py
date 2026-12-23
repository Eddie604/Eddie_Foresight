"""Train an adapter on the stream itself, without offline labels or a prior checkpoint."""

import random

import numpy as np

from .evolution import (
    BUDGET,
    Prediction,
    _features,
    _gram,
    _mix,
    _population,
    _soft,
    _tree,
    _update,
    leaves,
)
from .induction import propose
from .prior import kernels


def _solve(k, t):
    # Fit three noise scales per kernel and average their predictions.
    n = len(t)
    penalties = np.array([1e-6, 0.001, 0.05])
    mat = k[:, None] + penalties[None, :, None, None] * np.eye(n)
    a = np.linalg.inv(mat)
    u = a.sum(-1)
    total = u.sum(-1)
    bias = (u @ t) / total
    a -= u[..., None] * u[..., None, :] / total[..., None, None]
    alpha = a @ t
    res = alpha / np.maximum(a.diagonal(axis1=-2, axis2=-1), 1e-12)
    risk = np.log(1e-8 + np.mean(res**2, -1))
    w = np.exp(-2 * (risk - risk.min(1, keepdims=True)))
    w /= w.sum(1, keepdims=True)
    return (
        np.sum(bias * w, 1),
        np.sum(alpha * w[..., None], 1),
        np.sum(res * w[..., None], 1),
    )


def _hidden(errors):
    # Tanh evidence layer recognizes relative fitness, irrespective of output units.
    h = np.log(errors + 1e-8)
    return _soft(2 * np.tanh(np.median(h) - h))


def _retrieve(bank, p):
    # Preserve the chronology within similar contexts. No task identifiers.
    selected = sorted(
        range(len(bank)), key=lambda i: float(np.sum((p - bank[i][0]) ** 2))
    )[:4]
    return [(_tree(t), r) for i in sorted(selected) for t, r in bank[i][1]]


def learn(X, y, state=None, *, seed=None, policy="online"):
    """Update on labeled support only. Each returned snapshot owns its predictions."""
    old = state or {}
    x = _features(X)
    y = np.asarray(y, float)
    n = len(x)
    if policy not in ("online", "constant", "frozen", "random", "base", "single"):
        raise ValueError("Unknown policy")
    if old.get("policy", policy) != policy:
        raise ValueError("Snapshot policy mismatch")
    if (
        not 3 <= n <= 128
        or y.shape != (n,)
        or not np.isfinite(y).all()
        or np.max(abs(y)) > 1e12
    ):
        raise ValueError("Expected 3 to 128 finite observations")
    tick = old.get("tick", 0)
    seed = 17 + tick if seed is None else seed
    sd = x.std(0)
    scale = np.where(sd > 0, sd, 1.0) * np.sqrt(x.shape[1])
    center = x.mean(0)
    sx = (x - center) / scale
    sy = max(float(y.std()), 1.0e-12)
    t = (y - y.mean()) / sy
    raw = kernels(sx, sx)
    programs = list(range(8))
    gram, scales = _gram(raw, programs)
    bias, alpha, res = _solve(gram, t)
    base_loss = np.mean(res**2, axis=1)
    p = _hidden(base_loss)
    bank = old.get("bank", [])
    rules = []
    adaptive = policy in ("constant", "online")
    pop = (
        _population(old.get("pop"), policy == "online", random.Random(seed))
        if adaptive
        else []
    )
    if policy not in ("base", "single"):
        candidates, rules = propose(_retrieve(bank, p), seed, 2 * BUDGET)
        guide = np.log(p + 0.01)
        if pop:
            guide += np.asarray(pop[0]["w"]) @ p

        def rank(tree):
            return float(guide[leaves(tree)].mean())

        new = (
            candidates[:2]
            + sorted(candidates[2:], key=rank, reverse=True)[: BUDGET - 2]
        )
        programs.extend(new)
        extra, extra_scales = _gram(raw, new)
        scales.update(extra_scales)
        b, a, r = _solve(extra, t)
        bias = np.r_[bias, b]
        alpha = np.vstack((alpha, a))
        res = np.vstack((res, r))
    loss = np.mean(res**2, axis=1)
    share = np.array(
        [np.bincount(leaves(tree), minlength=8) for tree in programs], float
    )
    share /= share.sum(1, keepdims=True)
    shadows = len(pop)
    expr = pop[0]["expr"] if pop else None
    changed = False
    if adaptive:
        mix, pop, changed = _update(pop, p, loss, share, res)
    elif policy == "single":
        mix = np.eye(8)[np.argmin(loss)]
    else:
        mix = _mix(p, np.zeros((8, 8)), loss, share)
    if policy in ("constant", "online", "frozen"):
        # A new tree competes with the upper quartile of this task's primitives.
        ref = np.quantile(base_loss, 0.25)
        gains = np.log((ref + 1e-7) / (loss[8:] + 1e-7))
        rows = [
            (tree, float(g) - 0.02 * len(leaves(tree))) for tree, g in zip(new, gains)
        ]
        bank = bank[-15:] + [(p.tolist(), rows)]
    snapshot = dict(policy=policy, tick=tick + 1, bank=bank, pop=pop)
    audit = dict(
        top=programs[int(np.argmax(mix))],
        share=float(mix[8:].sum()),
        rules=rules,
        update=expr,
        changed=changed,
        solves=3 * len(programs),
        programs=len(programs),
        shadows=shadows,
        winner=pop[0]["expr"] if pop else None,
    )
    return Prediction(
        programs,
        scales,
        sx,
        center,
        scale,
        float(y.mean() + sy * (mix @ bias)),
        sy * mix[:, None] * alpha,
        snapshot,
        audit,
    )
