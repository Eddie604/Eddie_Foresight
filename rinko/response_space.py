"""Multi-output response models. Compare expression trees to a smooth fallback.

The kernel model supplies a prediction and a design covariance, not a mechanistic
claim. The symbolic branch has a finite grammar and separate output coefficients.
"""

from functools import lru_cache

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

UNARY = {
    "sin": np.sin,
    "cos": np.cos,
    "tanh": np.tanh,
    "square": np.square,
    "abs": np.abs,
    "gaussian": lambda t: np.exp(-t * t),
}
BINARY = {"mul": np.multiply, "add": np.add, "sub": np.subtract}


def key(expr, depth=0):
    if depth > 5:
        raise ValueError("表达式过深。")
    if type(expr) is int and expr in (0, 1):
        return expr
    if not isinstance(expr, (list, tuple)) or not expr or not isinstance(expr[0], str):
        raise ValueError("无效表达式。")
    op = expr[0]
    if not ((op in UNARY and len(expr) == 2) or (op in BINARY and len(expr) == 3)):
        raise ValueError("未知构造。")
    return (op, *(key(e, depth + 1) for e in expr[1:]))


def size(e):
    return 1 if isinstance(e, int) else 1 + sum(size(t) for t in e[1:])


def tree(e):
    return e if isinstance(e, int) else [e[0], *(tree(t) for t in e[1:])]


def features(x, exprs):
    @lru_cache(None)
    def value(k):
        if isinstance(k, int):
            return x[:, k]
        return (UNARY if len(k) == 2 else BINARY)[k[0]](*(value(c) for c in k[1:]))

    return np.column_stack([np.ones(len(x))] + [value(key(e)) for e in exprs])


def kernel(a, b, scale):
    r = cdist(a, b, "sqeuclidean")
    # Smooth and once-differentiable alternatives have different uncertainty
    # about unresolved fine structure. The sign is a family flag.
    if scale < 0:
        q = np.sqrt(3 * r) / (-scale)
        radial = (1 + q) * np.exp(-q)
    else:
        radial = np.exp(-0.5 * r / scale**2)
    return radial + 0.15 * (1 + a @ b.T) ** 2


def kernel_fit(z, y, noise):
    """Exact leave-one-out residuals from the inverse diagonal, per output."""
    trial = []
    for scale in (1.5, 0.78, 0.4, 0.2, -0.65, -0.25):
        K = kernel(z, z, scale)
        K.flat[:: len(K) + 1] += noise
        cf = cho_factor(K, check_finite=False)
        precision = cho_solve(cf, np.eye(len(K)), check_finite=False)
        alpha = cho_solve(cf, y, check_finite=False)
        error = alpha / np.diag(precision)[:, None]
        trial.append((scale, alpha, np.mean(error**2, axis=0), error, cf))
    mse = np.array([r[2] for r in trial])
    # Shrink extreme weights at the assumed measurement floor.
    weights = (mse + noise) ** -2
    weights /= weights.sum(0)
    return trial, weights


def compact_kernel(z, trial, w):
    return dict(
        z=z.tolist(),
        components=[
            dict(scale=t[0], coef=(t[1] * v).tolist()) for t, v in zip(trial, w)
        ],
    )


def run_kernel(model, z):
    x = np.asarray(model["z"])
    return sum(
        kernel(z, x, t["scale"]) @ np.asarray(t["coef"]) for t in model["components"]
    )


def seed_trees():
    leaves = [0, 1]
    first = [(op, i) for op in UNARY for i in leaves]
    pairs = [(op, 0, 1) for op in BINARY]
    return first + pairs + [(op, p) for p in pairs for op in UNARY]


def extend_trees(parents):
    """One-hop proposals, without any equation-specific dictionary."""
    for p in parents:
        for op in UNARY:
            yield (op, p), p
        for q in [0, 1, *parents[:4]]:
            for op in BINARY:
                yield (op, p, q), p


def build_space(z, y, parents, learned, limit=192):
    # Grammar proposals get a bounded quota before ordinary local edits.
    selected = {}

    def add(e, parent=None, rid=None):
        if len(selected) >= limit:
            return
        try:
            k = key(e)
        except ValueError:
            return
        if k not in (0, 1) and size(k) <= 15:
            selected.setdefault(
                k,
                dict(
                    expr=tree(k),
                    parent=tree(parent) if parent is not None else None,
                    id=rid,
                ),
            )

    for rule in learned:
        add(rule["expr"], rule["parent"], rule["id"])
    for e in seed_trees():
        add(e)
    for p in parents:
        add(p)
    # Rank parents by contribution after removing the affine span. Direct
    # and generated terms compete for a second generation of compositions.
    m = features(z, [0, 1, *selected])
    q, s, _ = np.linalg.svd(m[:, :3], full_matrices=False)
    q = q[:, s > s[0] * 1e-8]
    res = y - q @ (q.T @ y)
    h = m[:, 3:] - q @ (q.T @ m[:, 3:])
    gain = np.linalg.norm(h.T @ res, axis=1) / np.maximum(
        np.linalg.norm(h, axis=0), 1e-9
    )
    keys = list(selected)
    pool = list(
        dict.fromkeys(
            [key(t) for t in parents[:3]] + [keys[i] for i in np.argsort(-gain)[:7]]
        )
    )
    for e, p in extend_trees(pool[:8]):
        add(e, p)
    return list(selected.values())


def least(a, y):
    return np.linalg.lstsq(a, y, rcond=1e-7)[0]


def sparse(a, y, penalty, max_terms=7):
    """Joint orthogonal pursuit. Do not assume identical signs or loadings."""
    keep = [0, 1, 2]
    norms = np.linalg.norm(a, axis=0)
    for _ in range(min(max_terms, len(a) // 5)):
        q, s, _ = np.linalg.svd(a[:, keep], full_matrices=False)
        q = q[:, s > s[0] * 1e-7]
        residual = y - q @ (q.T @ y)
        h = a - q @ (q.T @ a)
        denom = np.linalg.norm(h, axis=0)
        gain = np.linalg.norm(h.T @ residual, axis=1) / np.maximum(denom, 1e-10)
        gain[denom < 1e-5 * np.maximum(norms, 1e-8)] = 0
        gain[keep] = 0
        j = int(np.argmax(gain / penalty))
        if gain[j] < max(0.05 * np.linalg.norm(residual), 1e-8):
            break
        keep.append(j)
    return keep


def symbolic(z, y, space, fold, noise):
    ids = [0, 1] + [e["expr"] for e in space]
    a = features(z, ids)
    penalty = np.array([1] + [1 + 0.01 * (size(e) - 1) for e in ids])
    errors = []
    for k in np.unique(fold):
        fit = fold != k
        keep = sparse(a[fit], y[fit], penalty)
        by_size = []
        for n in range(3, 11):
            cols = keep[:n]
            w = least(a[fit][:, cols], y[fit])
            by_size.append(a[~fit][:, cols] @ w - y[~fit])
        errors.append(by_size)
    loss = np.mean(np.concatenate(errors, axis=1) ** 2, axis=1)
    best = np.argmin((loss + noise) * (1 + 0.05 * np.arange(8)[:, None]), axis=0)
    keep = sparse(a, y, penalty)[: 3 + max(best)]
    w = np.zeros((len(keep), y.shape[1]))
    for j, v in enumerate(best):
        cols = keep[: 3 + v]
        w[: len(cols), j] = least(a[:, cols], y[:, j])
    model = dict(expr=[ids[i - 1] for i in keep[1:]], coef=w.tolist())
    return model, loss[best, np.arange(y.shape[1])], [space[i - 3] for i in keep[3:]]


def run_symbolic(model, z):
    return features(z, model["expr"]) @ np.asarray(model["coef"])


def probes(z, y, active, learned):
    """Fit a prospective ablation for each edit against its actual parent.
    A parent is kept on both sides. Only the additional feature can earn credit.
    """
    arms = []
    for e in active + learned:
        if any(p["expr"] == e["expr"] for p in arms):
            continue
        root = e.get("parent")
        expr = [0, 1]
        if root is not None and root not in (0, 1):
            expr.append(root)
        a = features(z, [*expr, e["expr"]])
        if np.linalg.matrix_rank(a) < a.shape[1]:
            continue
        arms.append(
            dict(
                **e,
                base_expr=expr,
                base=least(a[:, :-1], y).tolist(),
                full=least(a, y).tolist(),
            )
        )
    return arms


def evaluate_probes(arms, z, y, floor):
    observations = []
    for arm in arms:
        a = features(z, arm["base_expr"] + [arm["expr"]])
        prior = float(np.mean((a[:, :-1] @ arm["base"] - y) ** 2))
        loss = float(np.mean((a @ arm["full"] - y) ** 2))
        gain = (prior - loss) / (prior + loss + floor)
        observations.append(
            dict(
                expr=arm["expr"],
                parent=arm.get("parent"),
                id=arm.get("id"),
                reward=gain,
                baseline_mse=prior,
                augmented_mse=loss,
            )
        )
    return observations
