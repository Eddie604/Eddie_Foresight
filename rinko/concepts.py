"""Counterexample-guided construction of terms inside a shared response.

All structural edits use the development data only. The outer response remains
linear in its loadings. A local search step is a proposal, never a certificate.
"""

import numpy as np

from .response_rules import _apply, _base, _key, _monomial, _fit, _rule, predict


def _slope(op, z, h):
    return {
        "sin": lambda: np.cos(z),
        "cos": lambda: -np.sin(z),
        "gaussian": lambda: -2 * z * h,
        "tanh": lambda: 1 - h**2,
        "square": lambda: 2 * z,
        "cube": lambda: 3 * z**2,
    }[op]()


def edits(x, y, parents, grow):
    """Profile out the linear response. Grow a slot along the largest partial
    residual, allowing mixed degrees and repeated growth from a learned term.
    Count the auxiliary solves separately from scored candidate programs.
    """
    a = _base(x)
    for _, (op, shape, weights) in parents:
        terms = list(shape)
        m = np.column_stack([_monomial(x, t) for t in terms])
        z = m @ weights
        h = _apply(op, z)
        design = np.column_stack((a, h))
        q, s, vh = np.linalg.svd(design, full_matrices=False)
        if s[-1] <= 1e-8 * s[0]:
            continue
        loading = (vh[:, -1] / s) @ (q.T @ y)
        if loading @ loading < 1e-16:
            continue
        residual = (y - q @ (q.T @ y)) @ loading / (loading @ loading)
        derivative = _slope(op, z, h)[:, None]

        def project(matrix):
            j = derivative * matrix
            return j - q @ (q.T @ j)

        jac = project(m)
        if grow and len(terms) < 4:
            children = sorted(
                {tuple(sorted((*t, i))) for t in terms if len(t) < 6 for i in (0, 1)}
                - set(terms)
            )
            if not children:
                continue
            out = project(np.column_stack([_monomial(x, t) for t in children]))
            extra = out - jac @ np.linalg.lstsq(jac, out, rcond=1e-6)[0]
            gain = abs(extra.T @ residual) / np.maximum(
                np.linalg.norm(extra, axis=0), 1e-10
            )
            i = int(gain.argmax())
            if gain[i] <= 0.1 * np.linalg.norm(residual):
                continue
            terms.append(children[i])
            jac = np.column_stack((jac, out[:, i]))
        delta = np.linalg.lstsq(jac, residual, rcond=1e-5)[0]
        delta /= max(1, np.max(abs(delta)) / 2)
        w = np.zeros(len(terms))
        w[: len(weights)] = weights
        for step in (1, 0.5):
            updated = w + step * delta
            if np.all(abs(updated) <= 32) and np.all(abs(updated) > 1e-8):
                yield _key(op, terms, updated)


def challenge(train, targets, ranked, baseline, pool):
    """Seek disagreement with plausible rivals, including the frozen fallback."""
    best = ranked[0][0]
    committee = [
        predict(_fit(train, targets, _rule(key)), pool)
        for loss, key in ranked[:6]
        if loss <= best * 1.25 + 1e-9
    ]
    spread = np.linalg.norm(np.std(committee, axis=0), axis=1)
    gap = np.linalg.norm(committee[0] - predict(baseline, pool), axis=1)
    priority = gap + 2 * spread
    i = int(priority.argmax())
    return priority, dict(
        members=len(committee),
        max_spread=float(spread.max()),
        x=pool[i].tolist(),
        proposal=committee[0][i].tolist(),
        baseline=predict(baseline, pool[i : i + 1])[0].tolist(),
        meaning="开发误差相近的候选在试算点的预测分歧，不能解释为置信区间。",
    )


def learn(x, y, oracle=None, bounds=None, noise=0.0, **options):
    """Batch-oracle adapter for the same learner used by the desktop."""
    from .response_rules import evolve

    if oracle is not None:
        if np.shape(bounds) == (2,):
            bounds = [bounds, bounds]

        def measure(a, b):
            out = np.asarray(oracle(np.array([[a, b]])), float)
            if out.shape != (1, np.shape(y)[1]):
                raise ValueError("测量结果须逐行对应输入。")
            return out[0]

    return evolve(
        x,
        y,
        oracle=measure if oracle is not None else None,
        bounds=bounds,
        epsilon=noise,
        **options,
    )


__all__ = ["learn", "predict"]
