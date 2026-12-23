"""Small executable regression hypotheses and a label-blind disagreement query."""

import numpy as np

from .programs import OPS, execute
from .workbench import fit, render


def _value(row, x):
    code = row["code"]
    if code == "interpolate":
        return np.interp(x, row["knots"], row["values"])
    if code == "constant":
        return np.full_like(x, row["b"])
    if code in ("poly2", "poly3"):
        u = (x - row["center"]) / row["scale"]
        return np.polynomial.polynomial.polyval(u, row["coeff"])
    a, b = row["a"], row["b"]
    if code == "power":
        return a * x**b
    if code == "exponential":
        return a * np.exp(b * x)
    if code in ("abs", "log", "exp"):
        return a * getattr(np, code)(x) + b
    return a * execute([] if code == "x" else code.split(), x) + b


def evaluate(candidate: dict, x: float) -> float:
    """Use only stored parameters. A domain violation is never evidence of a match."""
    if not abs(float(x)) <= 1e8:
        raise ValueError("预测坐标必须有限且绝对值不超过 1e8。")
    with np.errstate(all="ignore"):
        result = float(_value(candidate, np.array([x], float))[0])
    if not np.isfinite(result):
        raise ValueError("候选公式在此处无有限预测。")
    return result


def _formula(a, body, b):
    prefix = "" if a == 1 else "-" if a == -1 else f"{a:.10g}*"
    return prefix + body + (f"{b:+.10g}" if b else "")


def _build(code, x, y):
    if code == "constant":
        return dict(code=code, b=float(y.mean()), formula=f"{y.mean():.10g}", size=1)
    if code in ("poly2", "poly3"):
        degree = int(code[-1])
        if len(x) <= degree:
            return
        center = float((x.max() + x.min()) / 2)
        scale = float((x.max() - x.min()) / 2)
        u = (x - center) / scale
        design = np.polynomial.polynomial.polyvander(u, degree)
        c, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        if rank != degree + 1:
            return
        plain = np.polynomial.Polynomial(c)(
            np.polynomial.Polynomial([-center / scale, 1 / scale])
        )
        cost = np.max(abs(plain(x) - y)) - np.max(abs(design @ c - y))
        compact = cost <= 1e-9 * max(1.0, np.std(y))
        terms = plain.coef if compact else c
        label = "x" if compact else "u"
        parts = []
        for i, v in reversed(list(enumerate(terms))):
            if v == 0 or (abs(v) < 1.0e-12 and not i):
                continue
            term = "" if not i else f"*{label}" + (f"**{i}" if i > 1 else "")
            parts.append(f"{v:+.10g}{term}")
        formula = "".join(parts).lstrip("+") or "0"
        if not compact:
            formula += f"  (u=(x{-center:+.10g})/{scale:.10g})"
        return dict(
            code=code,
            coeff=c.tolist(),
            center=center,
            scale=scale,
            formula=formula,
            size=degree + 2,
        )
    if code in ("power", "exponential"):
        if y.min() <= 0 or (code == "power" and x.min() <= 0):
            return
        z = np.log(x) if code == "power" else x
        logfit = fit([], z, np.log(y))
        if not logfit:
            return
        a = float(np.exp(logfit["b"]))
        b = logfit["a"]
        if not np.isfinite(a):
            return
        body = f"x**({b:.10g})" if code == "power" else f"exp({b:.10g}*x)"
        return dict(code=code, a=a, b=b, formula=_formula(a, body, 0.0), size=4)
    if code in ("log", "abs", "exp"):
        tool = fit([], getattr(np, code)(x), y)
        body = f"{code}(x)"
        size = 3
    else:
        ops = [] if code == "x" else code.split()
        if not code or len(ops) > 8 or not all(op in OPS for op in ops):
            return
        tool = fit(ops, x, y)
        body = render(ops)
        size = len(ops) + 2
    if not tool:
        return
    a, b = tool["a"], tool["b"]
    if abs(a - 1) < 1e-13:
        a = 1.0
    if abs(b) < 1.0e-13 * max(1.0e-12, np.std(y)):
        b = 0.0
    return dict(code=code, a=a, b=b, formula=_formula(a, body, b), size=size)


def _grid(x):
    lo, hi = float(x.min()), float(x.max())
    span = hi - lo
    left = max(-1.0e8, lo - span / 3)
    right = min(1.0e8, hi + span / 3)
    if lo >= 0:
        left = max(left, lo / 2)
    if hi <= 0:
        right = min(right, hi / 2)
    grid = np.unique(
        np.round(np.r_[np.linspace(left, right, 81), (x[1:] + x[:-1]) / 2], 10)
    )
    distance = np.min(abs(grid[:, None] - x), axis=1)
    grid = grid[distance > max(span * 1e-7, 1.0e-12)]
    if not len(grid):
        raise ValueError("观测坐标过于密集，请调整单位。")
    return grid


def investigate(
    points: list[list[float]], proposals: list[str], memory: list[str]
) -> dict:
    """Refit each proposed structure and select one experiment before seeing its label."""
    data = np.asarray(points, float)
    if data.ndim != 2 or data.shape[1] != 2 or not 3 <= len(data) <= 128:
        raise ValueError("需要 3 到 128 组观测。")
    x, y = data[np.argsort(data[:, 0])].T
    if (
        not np.isfinite(data).all()
        or max(abs(x)) > 1e8
        or max(abs(y)) > 1e12
        or np.any(np.diff(x) <= 0)
    ):
        raise ValueError("需要互不重复的有限横坐标，且观测值不能过大。")
    grid = _grid(x)
    scale = max(1.0e-12, float(np.std(y)))
    sources = {}
    for source, programs in [
        ("memory", memory[:32]),
        ("language", proposals[:32]),
        (
            "search",
            [
                "x",
                "constant",
                "sq",
                "sqrt",
                "inv",
                "cos",
                "sin",
                "sq mul",
                "sq inv",
                "inc sq",
                "dec sq",
                "sq plus",
                "sq minus",
                "abs",
                "log",
                "exp",
                "power",
                "exponential",
                "poly2",
                "poly3",
            ],
        ),
    ]:
        for code in programs:
            if isinstance(code, str) and len(code) <= 96:
                sources.setdefault(" ".join(code.split()) or "x", source)
    pool = []
    with np.errstate(all="ignore"):
        for code, source in sources.items():
            row = _build(code, x, y)
            if not row:
                continue
            predicted = _value(row, grid)
            error = float(np.sqrt(np.mean((_value(row, x) - y) ** 2)))
            relative = error / scale
            if not np.isfinite(relative) or not np.isfinite(predicted).any():
                continue
            row.update(error=error, relative=relative, source=source)
            # At comparable error prefer short descriptions. Learned proposals
            # can break near ties but cannot override a large counterexample.
            penalty = 0.0015 * row["size"] + (0.0005 if source == "search" else 0.0)
            priority = relative + penalty + (0.02 if relative > 1.0e-9 else 0.0)
            pool.append((priority, row, predicted))
    pool.sort(key=lambda item: item[0])
    chosen = []
    for cost, row, forecast in pool:
        if len(chosen) >= 4:
            break
        if not any(
            np.allclose(forecast, a, rtol=1e-7, atol=scale * 1e-7, equal_nan=True)
            for _, _, a in chosen
        ):
            chosen.append((cost, row, forecast))
    # Piecewise interpolation is an explicit alternative world, not a fitted law.
    contrast = dict(
        code="interpolate",
        formula="区间内线性插值，区间外保持端点值",
        knots=x.tolist(),
        values=y.tolist(),
        source="contrast",
        size=len(x),
        error=0.0,
        relative=0.0,
    )
    if np.ptp(y) == 0:
        # A flat trace has no competing slope. Exhibit a hidden triangular
        # excursion inside the widest gap, with explicit, inspectable knots.
        i = int(np.argmax(np.diff(x))) + 1
        middle = float((x[i - 1] + x[i]) / 2)
        if x[i - 1] < middle < x[i]:
            contrast.update(
                knots=np.insert(x, i, middle).tolist(),
                values=np.insert(y, i, y[0] + max(1.0, abs(y[0]) * 0.1)).tolist(),
                formula=f"在最大空隙中点 {middle:.10g} 加三角突起的反例",
            )
    chosen.append((chosen[0][0] + 0.03, contrast, _value(contrast, grid)))
    # Restrict the question to points where each returned forecast is usable.
    mask = np.ones(len(grid), bool)
    kept = []
    for item in chosen:
        good = (
            mask & np.isfinite(item[2]) & (abs(item[2] - y.mean()) <= 100 * scale + 1.0)
        )
        if good.any():
            mask = good
            kept.append(item)
    if not kept:
        raise ValueError("没有可用的区分实验。")
    weighted = np.array([cost for cost, _, _ in kept])
    weights = 1 / (1 + ((weighted - weighted.min()) / 0.1) ** 2)
    weights /= weights.sum()
    values = np.stack([a[mask] for _, _, a in kept])
    avg = weights @ values
    spread = np.sqrt(weights @ (values - avg) ** 2)
    # Saturate disagreement so a near-pole cannot dominate query selection.
    score = np.tanh(spread / max(scale, float(np.max(spread)) * 0.2))
    idx = int(np.argmax(score))
    return dict(
        candidates=[row for _, row, _ in kept],
        query=float(grid[mask][idx]),
        predictions=values[:, idx].tolist(),
        disagreement=float(spread[idx]),
        tried=len(pool),
    )
