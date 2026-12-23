"""Sparse non-polynomial vector fields, using only a uniformly sampled prefix.

Search a family of one-dimensional projections. Every channel gets its own
local response, plus a freely weighted contribution from one shared ridge.
A compact smoothing kernel acts on both sides of each differential equation.
"""

from itertools import combinations, product

import numpy as np

OPS = {
    "identity": lambda x: x,
    "sin": np.sin,
    "cos": np.cos,
    "tanh": np.tanh,
    "gaussian": lambda x: np.exp(-np.square(x)),
    "square": np.square,
    "cube": lambda x: x**3,
}


def _directions(d):
    # The first nonzero weight is positive: parity and free output loadings
    # already permit the opposite orientation. Never use variable names.
    for i, j in combinations(range(d), 2):
        for a, b in product((1, 2), (-2, -1, 1, 2)):
            w = np.zeros(d)
            w[i], w[j] = a, b
            yield w


def _bank(x, hints):
    d = x.shape[1]
    ridges, values = [], []
    for op, fn in OPS.items():
        # Hints buy additional scales; they don't bypass model selection.
        scales = (1, 0.5) if op in ("sin", "cos", "tanh", "gaussian") else (1,)
        if op in hints and len(scales) > 1:
            scales += (0.75, 1.5)
        seen = set()
        for direction in _directions(d):
            for s in scales:
                w = direction * s
                if tuple(w) in seen:
                    continue
                seen.add(tuple(w))
                ridges.append({"op": op, "weights": w.tolist()})
                values.append(fn(x @ w))
    return ridges, np.column_stack(values)


_KERNEL = np.array([1, 6, 15, 20, 15, 6, 1]) / 64


def _smooth(x):
    return np.lib.stride_tricks.sliding_window_view(x, 7, axis=0) @ _KERNEL


def _data(t, x):
    h = (t[-1] - t[0]) / (len(t) - 1)
    window = np.lib.stride_tricks.sliding_window_view(_smooth(x), 7, axis=0)
    v = window @ np.array([-1, 9, -45, 0, 45, -9, 1]) / (60 * h)
    a = window @ np.array([2, -27, 270, -490, 270, -27, 2]) / (180 * h**2)
    # Nonlinearities must be evaluated before filtering.
    return x[3:-3], v, a


def _rank(target, local, bank):
    """Profile out local coefficients independently for each possible ridge."""
    d = target.shape[1]
    costs = np.empty((len(local), d, bank.shape[1]))
    norms = np.linalg.norm(bank, axis=0)
    for i, components in enumerate(local.values()):
        for j, basis in enumerate(components):
            q, s, _ = np.linalg.svd(basis, full_matrices=False)
            q = q[:, s > 1e-7 * s[0]]
            y = target[:, j]
            residual = y - q @ (q.T @ y)
            projected = bank - q @ (q.T @ bank)
            magnitude = np.linalg.norm(projected, axis=0)
            gain = (residual @ projected / np.maximum(magnitude, 1e-14)) ** 2
            error = np.maximum(0, residual @ residual - gain)
            costs[i, j] = np.where(
                magnitude > 1e-6 * norms, error / max(y @ y, 1e-14), np.inf
            )
    # Compare free local operators to the simpler tying of a single operator.
    best = np.argmin(costs, axis=0)
    scores = np.sum(costs.min(axis=0), axis=0)
    return scores, best, costs.sum(axis=1)


def _local(x, v, order):
    return {
        name: [
            np.column_stack((val, v[:, j])) if order == 2 else val[:, None]
            for j, val in enumerate(_smooth(fn(x)).T)
        ]
        for name, fn in OPS.items()
    }


def _refine(z, y, local, spec, loss):
    """Allow the observed residuals to move both weights off the initial grid."""
    rid = spec["ridge"]
    w = np.array(rid["weights"])
    pair = np.flatnonzero(w)
    transform = OPS[rid["op"]]
    bases = [local[op][j] for j, op in enumerate(spec["local_ops"])]
    # Keep the sign and support. Each shrinking neighborhood is centered on
    # the previous fit. Re-estimate loadings at every step by projection.
    offsets = np.array(list(product((-1, 0, 1), repeat=2)))
    initial = w[pair].copy()
    best = loss
    for scale in (0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
        trial = w[pair] + scale * offsets * initial
        bank = _smooth(transform(z[:, pair] @ trial.T))
        scores, _, _ = _rank(y, {"selected": bases}, bank)
        idx = np.argmin(scores)
        if scores[idx] < best:
            best = scores[idx]
            w[pair] = trial[idx]
    if best + 1e-12 < 0.70 * loss:
        return {**spec, "ridge": {"op": rid["op"], "weights": w.tolist()}}


def screen(t, x, hints):
    """Generate at most four finalist structures per order without validation rows."""
    z, v, a = _data(t, x)
    ridges, values = _bank(z, hints)
    bank = _smooth(values)
    candidates = []
    examined = 2 * len(ridges)
    for order, y in enumerate((v, a), 1):
        local = _local(z, v, order)
        scores, best, tied = _rank(y, local, bank)
        keys = list(local)
        same = np.array([keys.index(r["op"]) for r in ridges])
        uniform = tied[same, np.arange(len(ridges))]
        i = np.argmin(uniform)
        j = np.argmin(scores)
        for k, ops, loss in (
            (i, [keys[same[i]]] * x.shape[1], uniform[i]),
            (j, [keys[idx] for idx in best[:, j]], scores[j]),
        ):
            if not np.isfinite(loss):
                continue
            spec = {"order": order, "ridge": ridges[k], "local_ops": ops}
            if spec not in candidates:
                candidates.append(spec)
                refined = _refine(z, y, local, spec, loss)
                examined += 6 * 9
                if refined is not None and refined not in candidates:
                    candidates.append(refined)
    return candidates, examined


def _regression(t, x, spec):
    order = spec["order"]
    z, v, a = _data(t, x)
    ridge = spec["ridge"]
    mode = _smooth(OPS[ridge["op"]](z @ ridge["weights"]))
    y = a if order == 2 else v
    local = _local(z, v, order)
    matrices = [
        np.column_stack((local[op][j], mode)) for j, op in enumerate(spec["local_ops"])
    ]
    return matrices, y


def _solve(matrices, y, ablate=False):
    d = y.shape[1]
    columns = matrices[0].shape[1]
    w = np.zeros((1 + d * (columns - 1), d))
    for j, matrix in enumerate(matrices):
        active = matrix[:, :-1] if ablate else matrix
        coef, _, rank, _ = np.linalg.lstsq(active, y[:, j], rcond=1e-7)
        if rank != active.shape[1] or not np.isfinite(coef).all():
            raise ValueError("共享候选的局部系数不可辨识。")
        w[j:-1:d, j] = coef[: columns - 1]
        if not ablate:
            w[-1, j] = coef[-1]
    return w


def fit(t, x, names, spec, ablate=False):
    matrices, y = _regression(t, x, spec)
    w = _solve(matrices, y, ablate)
    mode = matrices[0][:, -1:]
    predicted = mode * w[-1]
    total = (
        np.column_stack(
            [m[:, :-1] @ w[j : -1 : len(names), j] for j, m in enumerate(matrices)]
        )
        + predicted
    )
    energy = float(np.sum(predicted**2) / max(np.sum(total**2), 1e-15))
    loads = w[-1].tolist()
    w[-1] = 0
    d = len(names)
    return dict(
        **spec,
        kind="modal",
        degree=None,
        damping=spec["order"] == 2,
        names=names,
        location=[0.0] * d,
        scale=[1.0] * d,
        time_unit=1.0,
        sample_interval=float(np.median(np.diff(t))),
        basis=[[j] for j in range(len(w) - 1)] + [[]],
        remainder=w.tolist(),
        object={
            "coefficients": [0.0] * (len(w) - 1) + [1.0],
            "loadings": loads,
            "response_energy_ratio": energy,
        },
    )


def labels(model, keys):
    def apply(op, var):
        if op == "identity":
            return var
        if op == "gaussian":
            return f"exp(-({var})²)"
        if op in ("square", "cube"):
            return f"({var})^" + ("2" if op == "square" else "3")
        return f"{op}({var})"

    terms = [apply(op, key) for op, key in zip(model["local_ops"], keys)]
    if model["order"] == 2:
        terms.extend(f"v{i + 1}" for i in range(len(keys)))
    ridge = model["ridge"]
    arg = "".join(
        (("+" if w > 0 else "-") if abs(w) == 1 else f"{w:+.10g}*") + k
        for w, k in zip(ridge["weights"], keys)
        if w
    )
    terms.append(apply(ridge["op"], arg.lstrip("+")))
    return terms


def compiler(model):
    d = len(model["names"])
    ridge = model["ridge"]
    weights = np.asarray(ridge["weights"], float)
    local = model["local_ops"]
    if (
        weights.shape != (d,)
        or not np.isfinite(weights).all()
        or len(local) != d
        or any(op not in OPS for op in local)
        or ridge["op"] not in OPS
        or len(model["basis"]) != model["order"] * d + 1
    ):
        raise ValueError("共享变量结构无效。")
    ops = list(map(OPS.get, local))
    transform = OPS[ridge["op"]]

    def features(y):
        values = np.empty(len(y) + 1)
        values[:-1] = y
        for j, op in enumerate(ops):
            values[j] = op(y[j])
        values[-1] = transform(weights @ y[:d])
        return values

    return features


def limits(model, t, x, cut, step_error):
    matrices, y = _regression(t, x, model)
    full = _solve(matrices, y)
    idx = np.arange(len(y))
    refits = []
    for block in np.array_split(idx, 4):
        # Each smoothed response uses a centered 13-point stencil.
        keep = (idx < block[0] - 12) | (idx > block[-1] + 12)
        if keep.sum() < 2 * matrices[0].shape[1]:
            continue
        try:
            refits.append(_solve([m[keep] for m in matrices], y[keep]))
        except ValueError:
            continue
    sensitivity = None
    if refits:
        sensitivity = float(
            np.max(np.linalg.norm(np.asarray(refits) - full, axis=(1, 2)))
            / max(np.linalg.norm(full), 1e-12)
        )
    condition = max(float(np.linalg.cond(m)) for m in matrices)
    h = float(model["sample_interval"])
    short = (
        (x[7:-5] - x[5:-7]) / (2 * h)
        if model["order"] == 1
        else (x[7:-5] - 2 * x[6:-6] + x[5:-7]) / h**2
    )
    return {
        "approximation": "等间隔平滑轨迹，七点差分，方程两侧做七点二项平滑。无外驱和延迟。",
        "step_min": float(np.diff(t).min()),
        "step_max": float(np.diff(t).max()),
        "half_integration_step_delta": step_error,
        "stencil_disagreement": float(
            np.linalg.norm(short - y) / max(np.linalg.norm(y), 1e-12)
        ),
        "noise_note": "平滑前后三点与七点差分的偏差同时受噪声和快变化影响。",
        "terms": len(matrices) * matrices[0].shape[1],
        "effective_rank": len(matrices) * matrices[0].shape[1],
        "full_column_rank": True,
        "condition": condition,
        "coefficient_relative_change": sensitivity,
        "coefficient_note": "各通道局部回归矩阵的最大条件数，固定结构后分块重拟合。末行是共享项系数。",
        "coefficient_min": np.min(refits, axis=0).tolist() if refits else None,
        "coefficient_max": np.max(refits, axis=0).tolist() if refits else None,
        "blocks": len(refits),
        "suggestions": ["分别扰动两个输入的初值，复验共同作用与各通道系数。"],
        "representation": "各通道局部一元项、可选本通道速度和一项双变量投影的非线性函数。",
    }
