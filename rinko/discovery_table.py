"""Small-data symbolic competition with separate selection and chronological tests."""

import numpy as np
from .rollout import chain


def _rmse(y):
    return float(np.sqrt(np.mean(y * y)))


def _design(x, names, n, y, programs):
    """Expand a data-dependent shortlist. Use no selection or test labels here."""
    raw = list(x.T)
    keys = list(names)
    trees = [["input", i] for i in range(len(keys))]

    def add(v, key, tree):
        if np.isfinite(v[:n]).all():
            raw.append(v)
            keys.append(key)
            trees.append(tree)

    # On wide problems, spend the interaction budget on the most relevant inputs.
    centered = x[:n] - x[:n].mean(0)
    target = y[:n] - y[:n].mean()
    score = abs(centered.T @ target) / np.maximum(
        np.linalg.norm(centered, axis=0), 1.0e-15
    )
    ids = np.argsort(-score)[:7]
    for j, i in enumerate(ids):
        v = x[:, i]
        for k in ids[j:]:
            add(v * x[:, k], f"{names[i]}*{names[k]}", ["mul", trees[i], trees[k]])
        add(np.sin(v), f"sin({names[i]})", ["sin", trees[i]])
        add(np.cos(v), f"cos({names[i]})", ["cos", trees[i]])
        add(
            np.sqrt(np.maximum(v, 0)),
            f"sqrt(max({names[i]},0))",
            ["sqrt_pos", trees[i]],
        )
        add(np.abs(v), f"abs({names[i]})", ["abs", trees[i]])
    from .programs import execute, OPS
    from .workbench import render

    for program in programs:
        code = program.split()
        if not code or len(code) > 5 or not all(op in OPS for op in code):
            continue
        for i in ids[:3]:
            v = execute(code, x[:, i])
            if np.isfinite(v[:n]).all() and np.max(abs(v[:n])) < 1e12:
                # Only support data determine eligibility. Unusable extrapolations
                # are handled by the predictor's numerical-domain check.
                raw.append(v)
                trees.append(chain(code, trees[i]))
                keys.append(render(code).replace("x", f"({names[i]})"))
    # A second generation can compose useful first-generation features.
    a = np.column_stack(raw)
    u = a[:n] - a[:n].mean(0)
    rank = np.argsort(
        -abs(u.T @ target) / np.maximum(np.linalg.norm(u, axis=0), 1.0e-15)
    )
    for j in [i for i in rank if i >= len(names)][:4]:
        for i in ids[:3]:
            add(
                raw[j] * x[:, i], f"({keys[j]})*{names[i]}", ["mul", trees[j], trees[i]]
            )
    return np.column_stack(raw), keys, trees


def _fit(a, y, n, ids):
    mat = a[:n, ids]
    mean = mat.mean(0)
    scale = mat.std(0)
    weights = np.linalg.lstsq(
        (mat - mean) / np.where(scale > 0, scale, 1), y[:n] - y[:n].mean(), rcond=1e-9
    )[0]
    weights /= np.where(scale > 0, scale, 1)
    offset = y[:n].mean() - mean @ weights
    with np.errstate(invalid="ignore"):
        return a[:, ids] @ weights + offset, weights, float(offset)


def _expr(labels, ids, w, b):
    parts = [f"{v:+.8g}*{labels[i]}" for i, v in zip(ids, w) if v]
    if b or not parts:
        parts.append(f"{b:+.8g}")
    return "".join(parts).lstrip("+")


def compete(x, names, y, baseline, *, step=None, offset=None, programs=()):
    """Select on the middle block, refit once, grade on a disjoint suffix."""
    n = len(y)
    end = n - max(2, n // 5)
    train = end - max(2, n // 5)
    mode = "value" if step is None else "rate"
    if step is None:
        step = np.ones(n)
        offset = np.zeros(n)
    target = (y - offset) / step
    a, keys, trees = _design(x, names, train, target, programs)
    u = a[:train] - a[:train].mean(0)
    u /= np.maximum(np.linalg.norm(u, axis=0), 1e-15)
    candidates = [("常数", [])]
    if len(names) < train - 1:
        candidates.append(("线性", list(range(len(names)))))
    residual = target[:train] - target[:train].mean()
    chosen = []
    for _ in range(min(7, train - 2)):
        corr = abs(u.T @ residual)
        corr[chosen] = -1
        best = int(np.argmax(corr))
        if corr[best] <= 1e-12 * max(np.linalg.norm(target[:train]), 1e-15):
            break
        chosen.append(best)
        pred, _, _ = _fit(a, target, train, chosen)
        residual = target[:train] - pred[:train]
        candidates.append(("稀疏组合", chosen.copy()))
    scores = []
    hold = slice(train, end)
    for family, ids in candidates:
        pred, _, _ = _fit(a, target, train, ids)
        if not np.isfinite(pred[hold]).all():
            scores.append(1.0e100)
            continue
        diff = offset[hold] + step[hold] * pred[hold] - y[hold]
        scores.append(_rmse(diff))
    # Prefer a shorter description among numerically indistinguishable fits.
    eps = max(np.std(y[:train]), 1e-12) * 1.0e-8
    index = min(
        range(len(scores)), key=lambda j: scores[j] + len(candidates[j][1]) * eps
    )
    family, ids = candidates[index]
    pred, w, b = _fit(a, target, end, ids)
    if not np.isfinite(pred).all():
        raise FloatingPointError
    pred = offset + step * pred
    err = pred[end:] - y[end:]
    ref = baseline[end:] - y[end:]
    worst = int(np.argmax(abs(err)))
    scale = max(np.std(y[:end]), 1.0e-12)
    loss = _rmse(err)
    base = _rmse(ref)
    supported = bool(loss < 0.95 * base and loss < 0.35 * scale)
    return dict(
        method=family,
        program=dict(
            version=1,
            mode=mode,
            inputs=list(names),
            bias=float(b),
            terms=[
                dict(label=keys[j], weight=float(v), expr=trees[j])
                for j, v in zip(ids, w)
            ],
        ),
        rhs=_expr(keys, ids, w, b),
        validation=scores[index],
        rmse=loss,
        baseline_rmse=base,
        supported=supported,
        features=len(keys),
        candidates=len(scores),
        split=[train, end - train, n - end],
        worst=dict(
            index=end + worst,
            actual=float(y[end + worst]),
            predicted=float(pred[end + worst]),
        ),
        selection=[
            dict(method=f, terms=[keys[i] for i in ix], rmse=e)
            for (f, ix), e in zip(candidates, scores)
        ],
    )


def invariant(x, names):
    """Search for a low-drift coordinate. A single trajectory cannot prove conservation."""
    n = len(x) - max(2, len(x) // 5)
    if len(names) < 2 or len(names) > 8:
        return
    terms = [(v, name) for v, name in zip(x.T, names)]
    for j in range(len(names)):
        for k in range(j, len(names)):
            terms.append((x[:, j] * x[:, k], names[j] + "*" + names[k]))
    if n < 2 * len(terms):
        return
    a = np.column_stack([v for v, _ in terms])
    sd = a[:n].std(0)
    if np.any(sd < 1.0e-12):
        return
    mean = a[:n].mean(0)
    z = (a - mean) / sd
    _, _, v = np.linalg.svd(z[:n], full_matrices=False)
    w = v[-1] / sd
    w /= np.max(abs(w))
    ratio = _rmse(z[n:] @ v[-1])
    return dict(
        relation=_expr([key for _, key in terms], list(range(len(w))), w, -mean @ w),
        normalized_drift=ratio,
        low_drift=ratio < 0.03,
        warning="单条轨迹上的近似约束，可能来自变量冗余。需改变初始条件复验。",
    )
