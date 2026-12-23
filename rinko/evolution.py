"""Streaming kernel program induction. No query labels enter fit or its state."""

from dataclasses import dataclass
import random
import numpy as np
from . import prior
from .induction import propose

MODES = ("net", "cv", "guided", "static", "history", "fixed", "evolve", "symbolic")
BUDGET = 8


def _tree(x):
    if isinstance(x, (list, tuple)):
        return x[0], _tree(x[1]), _tree(x[2])
    return x


def leaves(t):
    return [t] if isinstance(t, int) else leaves(t[1]) + leaves(t[2])


def _gram(raw, programs, scales=None):
    """Normalize every subtree on the support, including at prediction time."""
    cache = {}
    train = scales is None
    if train:
        scales = {}

    def visit(t):
        if t not in cache:
            if isinstance(t, int):
                g = raw[t]
            else:
                u, v = visit(t[1]), visit(t[2])
                g = (u + v) * 0.5 if t[0] == "+" else u * v
            if train:
                scales[t] = max(1e-12, float(g.diagonal().mean()))
            cache[t] = g / scales[t]
        return cache[t]

    return np.stack([visit(t) for t in programs]), scales


def _soft(a):
    p = np.exp(a - np.max(a))
    return p / p.sum()


# A bounded expression language for *output layer update programs*.
# Every terminal is available before the next task arrives.
TERMS = ("credit", "memory", "error", "confidence")
OPS = ("+", "-", "*", "mean", "max")


def _change(t, rng, depth=0):
    if depth >= 3 or rng.random() < 0.22:
        return rng.choice(TERMS)
    if isinstance(t, str):
        return rng.choice(OPS), t, rng.choice(TERMS)
    op, a, b = t
    side = rng.randrange(4)
    if side == 0:
        return rng.choice(OPS), a, b
    if side == 1:
        return op, b, a
    if side == 2:
        return op, _change(a, rng, depth + 1), b
    return op, a, _change(b, rng, depth + 1)


def _run(expr, env):
    if isinstance(expr, str):
        return env[expr]
    op, a, b = expr
    x, y = _run(a, env), _run(b, env)
    if op == "+":
        return x + y
    if op == "-":
        return x - y
    if op == "*":
        return x * y
    if op == "max":
        return np.maximum(x, y)
    return (x + y) / 2


def _population(old, evolving, rng):
    if not old:
        old = [dict(expr="credit", w=np.zeros((8, 8)).tolist(), regret=0.0, n=0)]
    pop = [dict(row, expr=_tree(row["expr"])) for row in old]
    if not evolving:
        return pop[:1]
    for _ in range(80):
        if len(pop) == 5:
            break
        parent = pop[0]
        expr = _change(parent["expr"], rng)
        if all(expr != other["expr"] for other in pop):
            pop.append(dict(parent, expr=expr, n=0, regret=0.0))
    return pop


def _mix(p, w, losses, share):
    # Base programs and their composites have separate total prior mass.
    p = _soft(np.log(p + 1e-9) + np.asarray(w) @ p)
    logs = share @ np.log(0.01 + p)
    if len(logs) > 8:
        logs[8:] += np.log(0.5 * 8 / (len(logs) - 8))
    return _soft(0.75 * logs - 2.0 * np.log(1e-7 + losses))


def _update(pop, p, loss, share, residual):
    # Evaluate each previously committed adapter BEFORE using this task's feedback.
    forecasts = [_mix(p, row["w"], loss, share) for row in pop]
    risk = [float(np.log(1.0e-7 + np.mean((q @ residual) ** 2))) for q in forecasts]
    target = _soft(-2 * np.log(loss + 1e-7)) @ share
    for row, q, r in zip(pop, forecasts, risk):
        w = np.asarray(row["w"])
        env = dict(
            credit=target - q @ share,
            memory=w @ p,
            error=target - p,
            confidence=p - 1 / 8,
        )
        d = np.tanh(_run(row["expr"], env))
        row.update(
            w=np.clip(0.97 * w + 1.5 * np.outer(d, p), -3, 3).tolist(),
            regret=0.94 * row["regret"] + r - risk[0],
            n=row["n"] + 1,
        )
    eligible = [row for row in pop[1:] if row["n"] >= 6 and row["regret"] < -0.015]
    promoted = bool(eligible)
    if promoted:
        # New cohort starts with identical inherited weights. Never compare
        # regrets accumulated against two different incumbents.
        champ = min(eligible, key=lambda row: row["regret"])
        pop = [dict(champ, n=0, regret=0.0)]
    elif len(pop) > 1 and pop[0]["n"] >= 12:
        pop = [dict(pop[0], n=0, regret=0.0)]
    return forecasts[0], pop, promoted


@dataclass
class Prediction:
    programs: list
    scales: dict
    x: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    offset: float
    coef: np.ndarray
    state: dict
    audit: dict

    def predict(self, Z):
        z = _features(Z)
        if z.shape[1] != self.x.shape[1]:
            raise ValueError("Coordinate count mismatch")
        raw = prior.kernels(self.x, np.clip((z - self.center) / self.scale, -30, 30))
        cross, _ = _gram(raw, self.programs, self.scales)
        return self.offset + np.einsum("ij,ijk->k", self.coef, cross)


def _features(X):
    x = np.asarray(X, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if (
        x.ndim != 2
        or not 1 <= x.shape[1] <= 16
        or not 1 <= len(x) <= 4096
        or not np.isfinite(x).all()
        or abs(x).max() > 1e12
    ):
        raise ValueError("Invalid coordinates")
    return x


def fit(X, y, state=None, *, mode="evolve", seed=42):
    """Predict from 3..128 support samples. Pass the returned state to continue."""
    x = _features(X)
    y = np.asarray(y, float)
    n = len(x)
    if (
        mode not in MODES
        or not 3 <= n <= 128
        or y.shape != (n,)
        or not np.isfinite(y).all()
        or abs(y).max() > 1e12
    ):
        raise ValueError("Invalid task or mode")
    old = state or {}
    if old.get("mode", mode) != mode:
        raise ValueError("State belongs to another mode")
    tick = old.get("tick", 0)
    rng = random.Random(seed)
    c = x.mean(0)
    sd = x.std(0)
    scale = np.where(sd > 0, sd, 1.0) * np.sqrt(x.shape[1])
    sx = (x - c) / scale
    sy = max(float(y.std()), 1e-12)
    t = (y - y.mean()) / sy
    neural = mode not in ("symbolic", "cv")
    p = prior.weights(x, y) if neural else np.full(8, 0.125)
    history = [(_tree(a), b) for a, b in old.get("history", [])]
    programs = list(range(8))
    rules = []
    if mode not in ("cv", "net", "guided"):
        new, rules = propose(history, seed, 2 * BUDGET)
        # Adapted output logits rank candidate trees BEFORE the costly solves.
        prev = np.asarray(old["pop"][0]["w"]) if old.get("pop") else np.zeros((8, 8))
        guide = np.log(p + 0.01) + prev @ p

        def rank(tree):
            return float(guide[leaves(tree)].mean())

        programs.extend(new[:2] + sorted(new[2:], key=rank, reverse=True)[: BUDGET - 2])
    k, scales = _gram(prior.kernels(sx, sx), programs)
    a = np.linalg.inv(k + prior.RIDGE * np.eye(n))
    bias = np.zeros(len(a))
    if mode != "net":
        u = a.sum(-1)
        total = u.sum(-1)
        bias = (u @ t) / total
        a -= (u[:, :, None] * u[:, None, :]) / total[:, None, None]
    alpha = a @ t
    res = alpha / np.maximum(a.diagonal(axis1=-2, axis2=-1), 1e-12)
    loss = np.mean(res**2, axis=1)
    share = np.array(
        [np.bincount(leaves(tree), minlength=8) for tree in programs], float
    )
    share /= share.sum(1, keepdims=True)
    pop = []
    changed = False
    expr = None
    if mode in ("evolve", "fixed"):
        pop = _population(old.get("pop"), mode == "evolve", rng)
        shadows = len(pop)
        expr = pop[0]["expr"]
        mix, pop, changed = _update(pop, p, loss, share, res)
    elif mode == "net":
        mix = p
    else:
        mix = _mix(p, np.zeros((8, 8)), loss, share)
    if mode not in ("cv", "net", "guided", "static"):
        for i, tree in enumerate(programs[8:], 8):
            # Reward improvement over the typical primitive, charge size.
            reward = np.log(
                (1e-7 + np.median(loss[:8])) / (1e-7 + loss[i])
            ) - 0.03 * len(leaves(tree))
            history.append((tree, float(reward)))
    next_state = dict(mode=mode, tick=tick + 1, history=history[-96:], pop=pop)
    best = int(np.argmax(mix))
    audit = dict(
        top=programs[best],
        share=float(mix[8:].sum()),
        rules=rules,
        update=expr,
        changed=changed,
        solves=len(a) + 8 * int(neural),
        programs=len(programs),
        shadows=shadows if pop else 0,
        winner=pop[0]["expr"] if pop else None,
    )
    return Prediction(
        programs,
        scales,
        sx,
        c,
        scale,
        float(y.mean() + sy * (mix @ bias)),
        sy * mix[:, None] * alpha,
        next_state,
        audit,
    )
