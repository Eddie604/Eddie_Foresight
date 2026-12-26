"""Learn an executable shared forcing coordinate from time-ordered observations.

All derivative stencils are built *after* splitting. Validation and deployment
integrate freely, with only the two preceding observations and the clock.
"""

from itertools import combinations_with_replacement

import numpy as np

from . import modal, canonical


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


def _geometry(t, x):
    origin = x.mean(0)
    sd = x.std(0)
    scale = np.where(sd > 0, sd, 1.0)
    unit = float(np.median(np.diff(t)))
    return origin, scale, unit, _derivatives((t - t[0]) / unit, (x - origin) / scale)


def _candidate(t, x, names, spec, extra=(), geometry=None):
    order, degree, damping, kind = spec
    d = x.shape[1]
    origin, scale, unit, (positions, velocity, accel) = geometry or _geometry(t, x)
    source = velocity if order == 1 else accel
    design, terms = _basis(
        positions, velocity if damping else None, 1 if extra else degree
    )
    initial = design.shape[1]
    if extra:
        vec = np.column_stack((positions, velocity))
        design = np.column_stack(
            [design] + [np.prod(vec[:, seq], axis=1) for seq in extra]
        )
        terms.extend(extra)
    w = _estimate(design, source, terms, d, kind == "separate")
    # The leading joint response direction comes from fitted rates rather
    # than an imposed sum, difference, or equal-and-opposite interaction.
    fitted = design[:, initial:] @ w[initial:] if extra else design @ w
    _, s, vh = np.linalg.svd(fitted - fitted.mean(0), full_matrices=False)
    direction = vh[0]
    if direction[np.argmax(abs(direction))] < 0:
        direction = -direction
    scalar = w @ direction
    if extra:
        scalar[:initial] = 0.0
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
        f"{coef:+.17g}" + ("*" + name if name else "")
        for coef, name in zip(coefs, labels)
        if coef != 0
    ]
    return "".join(terms).lstrip("+") or "0"


def _describe(model):
    names = model["names"]
    keys = [f"z{i + 1}" for i in range(len(names))]
    variables = keys + [f"v{i + 1}" for i in range(len(names))]
    terms = ["*".join(variables[j] for j in seq) for seq in model["basis"]]
    if model["kind"] == "modal":
        terms = modal.labels(model, keys)
    if model["kind"] == "weak":
        terms = [
            label if op == "product" else f"{op}({label})"
            for op, label in zip(model["operators"], terms)
        ]
    shared = model["object"]
    shared["expression"] = "u = " + _expr(shared["coefficients"], terms)
    if model["kind"] == "modal":
        shared["expression"] = "u = " + terms[-1]
    shared["coordinates"] = {
        k: f"({name}{-b:+.17g})/{sd:.17g}"
        for k, name, b, sd in zip(keys, names, model["location"], model["scale"])
    }
    shared["clock"] = f"τ = (t − t₀)/{model['time_unit']:.17g}，vᵢ = dzᵢ/dτ"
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
    if model["kind"] == "constructed":
        from .math_graph import evaluate

        return lambda z: evaluate(model["math"]["graph"], z)[0] * model["time_unit"]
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

    def products(y):
        vec = np.append(y, 1.0)
        return vec[a] * vec[b] * vec[c]

    features = modal.compiler(model) if model["kind"] == "modal" else products

    if model["kind"] == "weak":
        transform = _weak_transform(model)

        def features(y):
            return transform(products(y))

    def rate(y):
        phi = features(y)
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

    spacing = model["sample_interval"] if model["kind"] == "modal" else 1.0
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("采样间隔无效。")
    tolerance = 1e-10 if model["kind"] == "modal" else 0.0

    def advance(y, h):
        if abs(h) > 128 * spacing:
            raise FloatingPointError("时间间隔超过积分步幅预算")
        pieces = max(1, int(np.ceil(abs(h) / spacing - tolerance)))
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


def _residual_terms(t, x, order):
    """Select common nonlinear predictors by residual projection on the prefix."""
    unit = np.median(np.diff(t))
    sd = x.std(0)
    z, v, a = _derivatives((t - t[0]) / unit, (x - x.mean(0)) / np.where(sd > 0, sd, 1))
    inputs = z if order == 1 else np.column_stack((z, v))
    target = v if order == 1 else a
    base = np.column_stack((np.ones(len(z)), inputs))
    # Maximum 8 active inputs, up to 156 second- and third-degree products.
    take = np.linspace(0, len(z) - 1, min(1024, len(z)), dtype=int)
    base, target, inputs = base[take], target[take], inputs[take]
    k = base.shape[1]
    if len(inputs) < 2 * k + 3:
        return [], 0
    scale = np.linalg.norm(target, axis=0)
    y = target / np.maximum(scale, 1e-12)
    residual = y - base @ np.linalg.lstsq(base, y, rcond=1.0e-7)[0]
    if np.linalg.norm(residual) < 1.0e-5:
        return [], 0
    energy = np.linalg.norm(inputs**2, axis=0)
    rank = np.linalg.norm((inputs**2).T @ residual, axis=1) / np.maximum(energy, 1e-15)
    pool = sorted(np.argsort(-rank)[:8].tolist())
    terms = [seq for r in (2, 3) for seq in combinations_with_replacement(pool, r)]
    bank = np.column_stack([np.prod(inputs[:, seq], axis=1) for seq in terms])
    chosen = []
    # Joint orthogonal matching pursuit. Partial out the current basis, so
    # products must explain something beyond already selected predictors.
    for _ in range(min(6, len(inputs) // 2 - k)):
        q, s, _ = np.linalg.svd(base, full_matrices=False)
        q = q[:, s > 1e-7 * s[0]]
        r = y - q @ (q.T @ y)
        if np.linalg.norm(r) < 1e-6:
            break
        extra = bank - q @ (q.T @ bank)
        norm = np.linalg.norm(extra, axis=0)
        valid = norm > 1e-7 * np.maximum(np.linalg.norm(bank, axis=0), 1e-12)
        scores = np.where(
            valid, np.linalg.norm(extra.T @ r, axis=1) / np.maximum(norm, 1.0e-15), 0.0
        )
        idx = int(np.argmax(scores))
        if scores[idx] < 0.04 * np.linalg.norm(r):
            break
        chosen.append(terms[idx])
        base = np.column_stack((base, bank[:, idx]))
    return chosen, len(terms)


def _limits(model, t, x, cut, step_error):
    """Conditional diagnostics, in the deployment coordinate system."""
    clock = (t - t[0]) / model["time_unit"]
    scaled = (x - model["location"]) / model["scale"]
    z, v, a = _derivatives(clock, scaled)
    var = np.column_stack((z, v))
    y = v if model["order"] == 1 else a
    terms = model["basis"]
    matrix = np.column_stack([np.prod(var[:, seq], axis=1) for seq in terms])
    if model["kind"] == "weak":
        matrix = _weak_transform(model)(matrix)
    scale = np.maximum(np.linalg.norm(matrix, axis=0), 1e-14)
    s = np.linalg.svd(matrix / scale, compute_uv=False)
    rank = int(np.sum(s > 1e-7 * s[0]))
    identifiable = rank == len(terms)
    full = np.asarray(model["remainder"]) + np.outer(
        model["object"]["coefficients"], model["object"]["loadings"]
    )
    # Delete contiguous blocks of derivative centers, with a four-center buffer
    # around each dropped block to avoid overlapping five-point stencils.
    idx = np.arange(len(matrix))
    refits = []
    for block in np.array_split(idx, 4):
        keep = (idx < block[0] - 4) | (idx > block[-1] + 4)
        if np.sum(keep) <= len(terms):
            continue
        weights = _estimate(
            matrix[keep], y[keep], terms, x.shape[1], model["kind"] == "separate"
        )
        if model["kind"] == "weak":
            weights[:] = 0
            for j in range(x.shape[1]):
                support = full[:, j] != 0
                weights[support, j] = np.linalg.lstsq(
                    matrix[keep][:, support], y[keep, j], rcond=1e-7
                )[0]
        if model["kind"] == "shared":
            scores = matrix[keep] @ weights
            _, _, vh = np.linalg.svd(scores - scores.mean(0), full_matrices=False)
            old = weights
            weights = np.outer(weights @ vh[0], vh[0])
            weights[0] += np.mean(matrix[keep] @ (old - weights), axis=0)
        refits.append(weights)
    sensitivity = None
    if refits:
        sensitivity = float(
            np.max(np.linalg.norm(np.asarray(refits) - full, axis=(1, 2)))
            / max(np.linalg.norm(full), 1.0e-12)
        )
    # Compare three- and five-point derivatives. Both measurement noise and
    # under-resolved curvature can make this diagnostic large.
    centers = np.linspace(2, len(t) - 3, len(z), dtype=int)
    h = np.diff(clock)
    slope = np.diff(scaled, axis=0) / h[:, None]
    left, right = h[centers - 1, None], h[centers, None]
    short = (
        (right * slope[centers - 1] + left * slope[centers]) / (left + right)
        if model["order"] == 1
        else 2 * (slope[centers] - slope[centers - 1]) / (left + right)
    )
    mismatch = float(np.linalg.norm(y - short) / max(np.linalg.norm(y), 1.0e-12))
    suggestions = []
    if cut < 24 or not refits:
        suggestions.append("增加连续观测长度，保留另一整段检验。")
    if not identifiable or sensitivity is None or sensitivity > 0.25:
        suggestions.append("分别改变初始条件，打破共线性后再估计系数。")
    if mismatch > 0.1 or step_error is None or step_error > 0.05:
        suggestions.append("把采样间隔减半并重复测量，区分噪声和未分辨的快变化。")
    if not suggestions:
        suggestions.append("在不同初始条件与不同采样间隔下复验方程和共享量。")
    return dict(
        approximation="观测足够平滑且采样可分辨快变化；以局部五点四次插值近似导数，自主向量场假定无未测时变驱动。",
        step_min=float(np.diff(t).min()),
        step_max=float(np.diff(t).max()),
        half_integration_step_delta=step_error,
        stencil_disagreement=mismatch,
        noise_note="三点与五点导数的相对差异混合噪声和离散误差，不能单独确定噪声来源。",
        effective_rank=rank,
        terms=len(terms),
        full_column_rank=identifiable,
        condition=float(s[0] / s[-1]) if identifiable else None,
        coefficient_relative_change=sensitivity,
        coefficient_note="按基底顺序报告合成向量场系数的分块删除范围，固定结构及归一化，非置信区间。",
        coefficient_min=np.min(refits, axis=0).tolist() if refits else None,
        coefficient_max=np.max(refits, axis=0).tolist() if refits else None,
        blocks=len(refits),
        suggestions=suggestions,
        representation="一阶或二阶状态、位置与速度最高三次乘积；未搜索任意外力或长时延。",
    )


def _challenge(t, x, names, cut, score, incumbent, hints, reference):
    """Search only on the fit prefix and challenge the strongest earlier model."""
    hints = list(
        dict.fromkeys(h for h in hints if isinstance(h, str) and h in modal.OPS)
    )
    audit = dict(
        retained=False,
        hints=hints,
        examined=0,
        proposals=[],
        incumbent_rmse=incumbent,
        reason="样本不足或超出共享投影的搜索预算。",
    )
    if not (2 <= len(names) <= 4 and 28 <= cut and len(t) <= 1024):
        return audit, None
    if not np.allclose(np.diff(t), (t[-1] - t[0]) / (len(t) - 1), rtol=1e-6, atol=0):
        audit["reason"] = "非等间隔数据，跳过平滑差分。"
        return audit, None
    if incumbent <= 1e-6 or np.any(x[:cut].std(0) < 1e-10):
        audit["reason"] = "已有误差很小或部分通道几乎不变。"
        return audit, None

    def check(candidate):
        trace = simulate(candidate, x[cut - 2 : cut], np.diff(t[cut - 2 :]))
        return (
            score(np.asarray(trace["rows"])) if trace["status"] == "complete" else None
        )

    selected = None
    audit["reason"] = "没有同时通过自由推演、删除重拟合和原模型对照。"
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            specs, audit["examined"] = modal.screen(t[:cut], x[:cut], hints)
    except (FloatingPointError, np.linalg.LinAlgError):
        audit["reason"] = "数值异常，保留原模型。"
        return audit, None
    for spec in specs:
        row = dict(**spec, eligible=False)
        audit["proposals"].append(row)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                original = modal.fit(t[:cut], x[:cut], names, spec)
                removed = modal.fit(t[:cut], x[:cut], names, spec, ablate=True)
                err, null = check(original), check(removed)
                row.update(
                    rmse=err,
                    refit_without_ridge_rmse=null,
                    complexity=canonical.complexity(original),
                )
                limit = (
                    1.01
                    if row["complexity"]["cost"]
                    < canonical.complexity(reference)["cost"]
                    else 0.99
                )
                if (
                    err is None
                    or null is None
                    or err + 1e-7
                    >= min(
                        limit * incumbent, 0.95 * null, 0.95 * score(x[cut - 1]), 0.35
                    )
                ):
                    continue
                row["eligible"] = True
                if selected is None or err < selected[0]:
                    # Only after validation, re-estimate coefficients without
                    # changing the prefix-selected coordinates or operators.
                    fitted = modal.fit(t, x, names, spec)
                    selected = (err, original, fitted)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            row.update(eligible=False, error=str(exc))
    if selected:
        audit.update(retained=True, reason="共享投影通过内部对照。")
    return audit, selected


def _weak_candidate(t, x, names):
    """Expose the existing weak-form solver to the same executable competition."""
    from .science.physics import _build_ode_library, discover_ode_weak_sindy

    d = x.shape[1]
    keys = [f"z{i + 1}" for i in range(d)]
    # Count usable windows before calling the solver (empty windows have no fit).
    width = (t[-1] - t[0]) * 0.22
    centers = np.linspace(t[0] + width / 2, t[-1] - width / 2, 24)
    if sum(np.count_nonzero(abs(t - c) <= width / 2) >= 8 for c in centers) < 12:
        raise ValueError("有效积分窗口不足")
    solution = discover_ode_weak_sindy(t, x, keys)
    library, labels = _build_ode_library(x, keys)
    unit = float(np.median(np.diff(t)))
    w = unit * np.array(
        [
            [solution["equations"][k]["coefficients"].get(label, 0.0) for k in keys]
            for label in labels
        ]
    )
    if not np.isfinite(w).all() or not np.any(w):
        raise ValueError("弱形式系数不可用")
    # Bound operator vocabulary. No evaluation of generated text or user names.
    terms = (
        [()]
        + [(i,) for i in range(d)]
        + list(combinations_with_replacement(range(d), 2))
    )
    desc = [("product", seq) for seq in terms] + [
        (op, (i,)) for i in range(d) for op in ("sin", "cos")
    ]
    active = np.flatnonzero(np.any(w != 0, axis=1))
    w = w[active]
    library = library[:, active]
    # Expose one actual basis term as u, preferring terms acting on several outputs.
    impact = library.std(0) * np.linalg.norm(w, axis=1)
    common = (np.count_nonzero(w, axis=1) > 1) & (impact > 0)
    idx = int(np.argmax(impact * common if common.any() else impact))
    coeff = np.zeros(len(w))
    coeff[idx] = 1.0
    loads = w[idx].copy()
    w[idx] = 0
    return dict(
        order=1,
        degree=None,
        kind="weak",
        damping=False,
        names=names,
        location=[0.0] * d,
        scale=[1.0] * d,
        time_unit=unit,
        basis=[list(desc[i][1]) for i in active],
        operators=[desc[i][0] for i in active],
        remainder=w.tolist(),
        windows=solution["n_windows"],
        object=dict(
            coefficients=coeff.tolist(),
            loadings=loads.tolist(),
            response_fraction=float(
                np.square(impact[idx]) / max(np.dot(impact, impact), 1e-20)
            ),
        ),
    )


def _weak_transform(model):
    ops = model["operators"]
    if len(ops) != len(model["basis"]) or not set(ops) <= {"sin", "cos", "product"}:
        raise ValueError("未知的弱形式算子。")
    trig = [
        (i, np.sin if op == "sin" else np.cos)
        for i, op in enumerate(ops)
        if op != "product"
    ]

    def transform(phi):
        for i, fn in trig:
            phi[..., i] = fn(phi[..., i])
        return phi

    return transform


def _selection(t, x, names, cut, scale, incumbent, deployed, finalists):
    """Compare independently generated finalists at several validation origins."""
    if finalists is not None:
        finalists["legacy"] = deployed
    audit = dict(
        selected="legacy", reason="样本过短或超过弱形式窗口预算。", candidates={}
    )
    if cut < 40 or cut > 4096 or len(names) > 4:
        return audit, None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            weak = _weak_candidate(t[:cut], x[:cut], names)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        audit.update(reason=str(exc))
        return audit, None
    # Keep the sparse model frozen. Reopening support selection after looking
    # at validation could silently deploy a different structure.
    if finalists is not None:
        finalists["weak"] = weak
    origins = [cut, cut + (len(x) - cut) // 3, cut + 2 * (len(x) - cut) // 3]
    audit.update(
        origins=origins,
        criterion="三处起点分别自由递推到末尾，取归一化误差的均方根。弱形式系数冻结于前缀。",
    )
    paths = {}
    for key, m in (("legacy", incumbent), ("weak", weak)):
        errors = []
        for start in origins:
            result = simulate(m, x[start - 2 : start], np.diff(t[start - 2 :]))
            if result["status"] != "complete":
                errors.append(None)
                continue
            rows = np.asarray(result["rows"])
            if start == cut:
                paths[key] = rows
            errors.append(float(np.sqrt(np.mean(((rows - x[start:]) / scale) ** 2))))
        audit["candidates"][key] = dict(
            kind=m["kind"],
            complexity=canonical.complexity(m),
            order=m["order"],
            errors=errors,
            score=None
            if None in errors
            else float(np.sqrt(np.mean(np.square(errors)))),
        )
    if len(paths) == 2:
        gap = np.sqrt(np.mean(((paths["weak"] - paths["legacy"]) / scale) ** 2, axis=1))
        audit["disagreement"] = dict(
            rms=float(np.sqrt(np.mean(gap**2))),
            max=float(gap.max()),
            peak_time=float(t[cut + np.argmax(gap)]),
            scope="内部留出段，候选间分歧不等于外推误差。",
        )
    old = audit["candidates"]["legacy"]["score"]
    new = audit["candidates"]["weak"]["score"]
    simpler = (
        canonical.complexity(weak)["cost"] < canonical.complexity(incumbent)["cost"]
    )
    if new is not None and (
        old is None or new < 0.99 * old or (simpler and new <= 1.01 * old + 1e-10)
    ):
        audit.update(
            selected="weak",
            reason="弱形式更准、误差相近且更简洁，或原模型在部分起点失稳。",
        )
        return audit, weak
    audit.update(
        reason="弱形式在部分起点失稳。"
        if new is None
        else "弱形式未在误差或相近误差下的复杂度上胜出。"
    )
    return audit, None


def discover(t, x, names, *, hints=(), finalists=None, units=None, policy=None):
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
        raise ValueError(
            "需补测到至少 10 个递增时刻和 1 至 12 个有限变量，尽量按同一间隔连续采样。"
        )
    cut = len(t) - max(3, min(128, len(t) // 4))
    scale = np.maximum(x[:cut].std(0), 1e-10)

    def score(p):
        return float(np.sqrt(np.mean(((p - x[cut:]) / scale) ** 2)))

    trials = []
    geometry = _geometry(t[:cut], x[:cut])
    for spec in _specs(cut, len(names)):
        candidate = _candidate(t[:cut], x[:cut], names, spec, geometry=geometry)
        trace = simulate(candidate, x[cut - 2 : cut], np.diff(t[cut - 2 :]))
        err = (
            score(np.asarray(trace["rows"])) if trace["status"] == "complete" else None
        )
        trials.append(
            dict(
                spec=list(spec),
                complexity=canonical.complexity(candidate),
                rmse=err,
                status=trace["status"],
            )
        )
    # Challenge the strongest fixed library with a residual-selected sparse library.
    fixed_count = len(trials)
    fixed = [r["rmse"] for r in trials if r["rmse"] is not None]
    attempts = []
    for order in (1, 2):
        terms, examined = _residual_terms(t[:cut], x[:cut], order)
        baseline = next(
            (r["rmse"] for r in trials if r["spec"] == [order, 1, order == 2, "joint"]),
            None,
        )
        if len(names) == 1:
            baseline = next(
                (
                    r["rmse"]
                    for r in trials
                    if r["spec"] == [order, 1, order == 2, "separate"]
                ),
                None,
            )
        trace_info = dict(
            order=order,
            examined=examined,
            ranked_terms=terms,
            linear_refit_rmse=baseline,
            comparisons=[],
        )
        attempts.append(trace_info)
        for k in sorted({1, 3, len(terms)}):
            if k <= 0 or k > len(terms):
                continue
            subset = terms[:k]
            spec = [order, max(map(len, subset)), order == 2, "residual"]
            new = _candidate(t[:cut], x[:cut], names, spec, subset, geometry)
            trace = simulate(new, x[cut - 2 : cut], np.diff(t[cut - 2 :]))
            err = (
                score(np.asarray(trace["rows"]))
                if trace["status"] == "complete"
                else None
            )
            # Require an improvement over both a refitted ablation and all
            # existing methods. Tiny residuals alone cannot justify expansion.
            accepted = (
                err is not None
                and baseline is not None
                and err + 1e-7 < 0.98 * baseline
                and bool(fixed)
                and err + 1e-7 < min(0.98 * min(fixed), 0.35, 0.95 * score(x[cut - 1]))
            )
            row = dict(
                spec=spec,
                rmse=err,
                status=trace["status"],
                added=subset,
                complexity=canonical.complexity(new),
                eligible=accepted,
            )
            trace_info["comparisons"].append(row)
            if accepted:
                trials.append(row)
    valid = [r for r in trials if r["rmse"] is not None]
    if not valid:
        raise ValueError(
            "所有连续模型在内部验证中失稳。请缩短采样间隔并增补另一段初值实验。"
        )
    chosen = canonical.prefer(valid)
    picked = chosen.get("added", [])
    model = _candidate(t, x, names, chosen["spec"], picked)
    best = chosen["rmse"]
    local = min((r["rmse"] for r in valid if r["spec"][-1] == "separate"), default=None)
    base = score(x[cut - 1])
    shared = model["object"]
    # Test the learned coordinate itself by removing it from the prefix model.
    ablation = _candidate(t[:cut], x[:cut], names, chosen["spec"], picked)
    audit, replacement = _challenge(t, x, names, cut, score, best, hints, ablation)
    if replacement is not None:
        best, ablation, model = replacement
        picked = []
        shared = model["object"]
    selection, weak = _selection(t, x, names, cut, scale, ablation, model, finalists)
    if weak is not None:
        from copy import deepcopy

        model = weak
        ablation = deepcopy(weak)
        shared = model["object"]
        picked = []
        best = selection["candidates"]["weak"]["errors"][0]
        if replacement is not None:
            audit.update(
                retained=False, reason="共享投影通过初筛，随后被弱形式候选替代。"
            )
            replacement = None
    # Distinguish integration error from new physical measurements. Keep the
    # inferred clock, initial state and learned coefficients identical.
    steps = np.diff(t[cut - 2 :])
    ordinary = simulate(ablation, x[cut - 2 : cut], steps)
    refined = simulate(
        ablation, x[cut - 2 : cut], np.r_[steps[0], np.repeat(steps[1:] * 0.5, 2)]
    )
    step_error = None
    if refined["status"] == "complete" and ordinary["status"] == "complete":
        step_error = float(
            np.sqrt(
                np.mean(
                    ((np.asarray(refined["rows"])[1::2] - ordinary["rows"]) / scale)
                    ** 2
                )
            )
        )
    from copy import deepcopy

    anchor = deepcopy(ablation)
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
        fitted_rows=cut if weak is not None else len(t),
        selection=selection,
        split_index=cut,
        validation_rmse=best,
        separate_rmse=local,
        muted_validation_rmse=muted,
        persistence_rmse=base,
        trials=trials,
        metric="各变量按拟合前缀标准差归一的自由递推均方根误差，内部选模分数",
    )
    diagnose = modal.limits if replacement is not None else _limits
    if weak is not None:
        limits = _limits(model, t[:cut], x[:cut], cut, step_error)
        limits.update(
            approximation="前缀积分弱形式。假定一阶自主系统，积分窗内采样充分。",
            coefficient_note="固定弱形式支持集后，以五点差分分块重拟合作敏感度诊断，包含估计方法差异。",
            representation="常数、线性、二次乘积和单通道正余弦。",
        )
    else:
        limits = diagnose(model, t, x, cut, step_error)
    limits["budget"] = dict(
        fixed_trials=fixed_count,
        stable_fixed_trials=len(fixed),
        residual_attempts=sum(len(a["comparisons"]) for a in attempts),
        max_products=156,
        max_added=6,
        max_derivative_centers=4096,
    )
    model["diagnostics"].update(
        limits=limits,
        modal_search=audit,
        residual_search=dict(attempts=attempts, retained=bool(picked), added=picked),
    )
    _describe(model)
    decision = f"保留 {len(picked)} 个残差引导的新项" if picked else "未保留残差扩展"
    if replacement is not None:
        decision = "保留联合搜索的共享投影"
    if weak is not None:
        decision = "选择弱形式稀疏方程，冻结前缀系数"
    change = limits["coefficient_relative_change"]
    sensitivity = (
        f"分块删除后的系数最大相对变化为 {change:.2%}"
        if change is not None
        else "样本不足以分块估计系数变化"
    )
    step = (
        f"积分步长减半时预测变化 {step_error:.3g}"
        if step_error is not None
        else "减半步长的积分未稳定完成"
    )
    model["summary"] = (
        f"选择 {model['order']} 阶连续近似，{decision}。{shared['interpretation']}在平滑采样和无未测外驱的假设下，{step}，{sensitivity}。"
        + limits["suggestions"][0]
    )
    if "disagreement" in selection:
        gap = selection["disagreement"]["rms"]
        model["summary"] += (
            f"两路候选在内部留出段的归一化分歧为 {gap:.3g}。" + selection["reason"]
        )
    from .simplification import compare_orders
    from time import perf_counter

    start = perf_counter()
    final = compare_orders(model, anchor, t, x, cut, units, valid)
    from .math_field import finish

    final = finish(final, anchor, t, x, cut, policy, units)
    final["audit"]["milliseconds"] = 1000 * (perf_counter() - start)
    return final
