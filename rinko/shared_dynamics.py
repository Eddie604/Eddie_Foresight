"""Learn an executable shared forcing coordinate from time-ordered observations.

All derivative stencils are built *after* splitting. Validation and deployment
integrate freely, with only the two preceding observations and the clock.
"""

from itertools import combinations_with_replacement

import numpy as np


def _derivatives(t, z):
    """Differentiate the quartic through each five-point window on its own grid."""
    idx = np.linspace(2, len(t) - 3, min(4096, len(t) - 4), dtype=int)
    window = idx[:, None] + np.arange(-2, 3)
    dt = t[window] - t[idx, None]
    width = np.max(np.abs(dt), axis=1)
    powers = (dt / width[:, None])[:, :, None] ** np.arange(5)
    if np.max(np.linalg.cond(powers)) > 1e9:
        raise ValueError("时间间隔差异过大，局部导数估计病态。")
    coef = np.linalg.solve(powers, z[window])
    return z[idx], coef[:, 1] / width[:, None], 2 * coef[:, 2] / width[:, None] ** 2


def _basis(z, v, degree):
    d = z.shape[-1]
    terms = [()] + [(i,) for i in range(d)]
    for power in range(2, degree + 1):
        terms.extend(combinations_with_replacement(range(d), power))
    matrix = np.column_stack([np.prod(z[:, idx], axis=1) for idx in terms])
    if v is not None:
        matrix = np.column_stack((matrix, v))
        terms.extend((i + d,) for i in range(d))
    return matrix, terms


def _estimate(design, source, terms, d, separate):
    if not separate:
        return np.linalg.lstsq(design, source, rcond=1e-7)[0]
    w = np.zeros((len(terms), d))
    for j in range(d):
        keep = [i for i, t in enumerate(terms) if all(k % d == j for k in t)]
        w[keep, j] = np.linalg.lstsq(design[:, keep], source[:, j], rcond=1e-7)[0]
    return w


def _candidate(t, x, names, spec):
    order, degree, damping, kind = spec
    d = x.shape[1]
    origin = x.mean(0)
    sd = x.std(0)
    scale = np.where(sd > 0, sd, 1.0)
    unit = float(np.median(np.diff(t)))
    positions, velocity, accel = _derivatives((t - t[0]) / unit, (x - origin) / scale)
    source = velocity if order == 1 else accel
    design, terms = _basis(positions, velocity if damping else None, degree)
    w = _estimate(design, source, terms, d, kind == "separate")
    # The leading joint response direction comes from fitted rates rather
    # than an imposed sum, difference, or equal-and-opposite interaction.
    fitted = design @ w
    _, s, vh = np.linalg.svd(fitted - fitted.mean(0), full_matrices=False)
    direction = vh[0]
    if direction[np.argmax(abs(direction))] < 0:
        direction = -direction
    scalar = w @ direction
    remainder = w - np.outer(scalar, direction)
    if kind == "shared":
        # Retain mean forcing, restrict time-dependent changes to one mode.
        remainder[0] = np.mean(design @ remainder, axis=0)
        remainder[1:] = 0.0
    variation = float(np.dot(s, s))
    fraction = float(s[0] ** 2 / variation) if variation else 0.0
    return dict(
        order=order,
        degree=degree,
        kind=kind,
        damping=damping,
        names=names,
        location=origin.tolist(),
        scale=scale.tolist(),
        time_unit=unit,
        basis=[list(term) for term in terms],
        remainder=remainder.tolist(),
        object=dict(
            coefficients=scalar.tolist(),
            loadings=direction.tolist(),
            response_fraction=fraction,
        ),
    )


def _expr(coefs, labels):
    terms = [
        f"{coef:+.10g}" + ("*" + name if name else "")
        for coef, name in zip(coefs, labels)
        if abs(coef) > 1.0e-12
    ]
    return "".join(terms).lstrip("+") or "0"


def _describe(model):
    names = model["names"]
    keys = [f"z{i + 1}" for i in range(len(names))]
    variables = keys + [f"v{i + 1}" for i in range(len(names))]
    terms = ["*".join(variables[j] for j in seq) for seq in model["basis"]]
    shared = model["object"]
    shared["expression"] = "u = " + _expr(shared["coefficients"], terms)
    shared["coordinates"] = {
        k: f"({name}{-b:+.10g})/{sd:.10g}"
        for k, name, b, sd in zip(keys, names, model["location"], model["scale"])
    }
    shared["clock"] = f"τ = (t − t₀)/{model['time_unit']:.10g}，vᵢ = dzᵢ/dτ"
    left = "d{}/dτ" if model["order"] == 1 else "d²{}/dτ²"
    model["equations"] = {
        left.format(k): _expr([*c, load], terms + ["u"])
        for k, c, load in zip(
            keys, np.asarray(model["remainder"]).T, shared["loadings"]
        )
    }


def _compile(model):
    """Materialize the learned coordinate on every call, so edits change dynamics."""
    d = len(model["names"])
    coeff = np.asarray(model["object"]["coefficients"], float)
    loading = np.asarray(model["object"]["loadings"], float)
    rest = np.asarray(model["remainder"], float)
    terms = model["basis"]
    if (
        coeff.shape != (len(terms),)
        or loading.shape != (d,)
        or rest.shape != (len(terms), d)
    ):
        raise ValueError("中间变量和向量场的形状不一致。")
    order = model["order"]
    if order not in (1, 2) or any(
        len(seq) > 3
        or any(not isinstance(k, int) or k < 0 or k >= d * order for k in seq)
        for seq in terms
    ):
        raise ValueError("无效的动力学项。")
    index = np.full((len(terms), 3), -1, int)
    for i, seq in enumerate(terms):
        index[i, : len(seq)] = seq
    a, b, c = index.T

    def rate(y):
        vec = np.append(y, 1.0)
        phi = vec[a] * vec[b] * vec[c]
        u = phi @ coeff
        top = phi @ rest + u * loading
        return top if order == 1 else np.concatenate((y[d:], top))

    return rate


def simulate(model, last_two, intervals):
    """Return future positions without consuming any additional observations."""
    x = np.asarray(last_two, float)
    dt = np.asarray(intervals, float)
    d = len(model["names"])
    unit = float(model["time_unit"])
    loc, scale = np.asarray(model["location"]), np.asarray(model["scale"])
    if (
        x.shape != (2, d)
        or not np.isfinite(x).all()
        or not (unit > 0 and np.isfinite(unit))
        or not np.all(scale > 0)
    ):
        raise ValueError("初始状态与模型不匹配。")
    if dt.ndim != 1 or len(dt) < 2 or not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("需提供上一段及未来各段的正时间间隔。")
    rate = _compile(model)

    def advance(y, h):
        if abs(h) > 128:
            raise FloatingPointError("时间间隔超过积分步幅预算")
        pieces = max(1, int(np.ceil(abs(h))))
        h = h / pieces
        for _ in range(pieces):
            a = rate(y)
            b = rate(y + 0.5 * h * a)
            c = rate(y + 0.5 * h * b)
            e = rate(y + h * c)
            y = y + h * (a + 2 * b + 2 * c + e) / 6
            if not np.isfinite(y).all() or np.max(abs(y)) > 1e7:
                raise FloatingPointError("归一化状态发散")
        return y

    rows = []
    diagnostics = dict(method="RK4", initial_rows=2, requested=len(dt) - 1)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            dt = dt / unit
            prev, cur = (x - loc) / scale
            y = cur
            if model["order"] == 2:
                # Solve a two-point boundary condition for the endpoint velocity.
                v = (cur - prev) / dt[0]
                for _ in range(10):
                    y = np.concatenate((cur, v))
                    gap = advance(y, -dt[0])[:d] - prev
                    err = float(np.max(abs(gap)))
                    if err < 1.0e-9:
                        break
                    v = v + gap / dt[0]
                diagnostics["initialization_error"] = err
                if err > 1e-4:
                    raise FloatingPointError("两点无法稳定反推末端速度")
            for h in dt[1:]:
                y = advance(y, h)
                p = loc + scale * y[:d]
                if not np.isfinite(p).all():
                    raise FloatingPointError("非有限预测")
                rows.append(p.tolist())
    except FloatingPointError as exc:
        diagnostics.update(reason=str(exc), stopped_at=len(rows) + 1)
        return dict(status="stopped", rows=rows, diagnostics=diagnostics)
    return dict(status="complete", rows=rows, diagnostics=diagnostics)


def _specs(n, d):
    for order in (1, 2):
        for damping in [False, True] if order == 2 else [False]:
            for deg in (1, 2, 3):
                count = 1 + d + int(damping) * d
                if deg >= 2:
                    count += d * (d + 1) // 2
                if deg >= 3:
                    count += d * (d + 1) * (d + 2) // 6
                if count > 80:
                    continue
                if deg + 1 + int(damping) <= n - 4:
                    yield order, deg, damping, "separate"
                if d > 1 and 1.5 * count <= n - 4:
                    yield order, deg, damping, "joint"
                    yield order, deg, damping, "shared"


def discover(t, x, names):
    """Compare executable hypotheses on a chronological inner validation block."""
    t, x = np.asarray(t, float), np.asarray(x, float)
    names = list(names)
    if (
        t.ndim != 1
        or x.ndim != 2
        or x.shape != (len(t), len(names))
        or len(t) < 10
        or not 1 <= len(names) <= 12
        or np.any(np.diff(t) <= 0)
        or not np.isfinite(t).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("需要至少 10 个递增时刻和 1 至 12 个有限变量。")
    cut = len(t) - max(3, min(128, len(t) // 4))
    scale = np.maximum(x[:cut].std(0), 1e-10)

    def score(p):
        return float(np.sqrt(np.mean(((p - x[cut:]) / scale) ** 2)))

    trials = []
    for spec in _specs(cut, len(names)):
        candidate = _candidate(t[:cut], x[:cut], names, spec)
        trace = simulate(candidate, x[cut - 2 : cut], np.diff(t[cut - 2 :]))
        err = (
            score(np.asarray(trace["rows"])) if trace["status"] == "complete" else None
        )
        trials.append(dict(spec=list(spec), rmse=err, status=trace["status"]))
    valid = [r for r in trials if r["rmse"] is not None]
    if not valid:
        raise ValueError("所有连续模型在内部验证中失稳。")
    chosen = min(
        valid,
        key=lambda r: r["rmse"]
        + 1e-7 * (r["spec"][0] + r["spec"][1] + int(r["spec"][2])),
    )
    model = _candidate(t, x, names, chosen["spec"])
    best = chosen["rmse"]
    local = min((r["rmse"] for r in valid if r["spec"][-1] == "separate"), default=None)
    base = score(x[cut - 1])
    shared = model["object"]
    # Test the learned coordinate itself by removing it from the prefix model.
    ablation = _candidate(t[:cut], x[:cut], names, chosen["spec"])
    ablation["object"]["coefficients"] = [0.0] * len(ablation["basis"])
    trace = simulate(ablation, x[cut - 2 : cut], np.diff(t[cut - 2 :]))
    muted = score(np.asarray(trace["rows"])) if trace["status"] == "complete" else None
    coupled = (
        muted is not None
        and best < 0.95 * muted
        and model["kind"] != "separate"
        and local is not None
        and best < min(0.95 * local, 0.95 * base, 0.35)
        and np.count_nonzero(np.abs(shared["loadings"]) > 0.1) >= 2
    )
    shared.update(
        supported=bool(coupled),
        interpretation="联合模型优于独立拟合和移除 u 的对照，共享坐标有预测证据，因果作用未确定。"
        if coupled
        else "可计算的共享投影，内部验证不足以确认共同作用。",
    )
    model["diagnostics"] = dict(
        validation_rows=len(t) - cut,
        fitted_rows=len(t),
        split_index=cut,
        validation_rmse=best,
        separate_rmse=local,
        muted_validation_rmse=muted,
        persistence_rmse=base,
        trials=trials,
        metric="各变量按拟合前缀标准差归一的自由递推均方根误差，内部选模分数",
    )
    _describe(model)
    return model
