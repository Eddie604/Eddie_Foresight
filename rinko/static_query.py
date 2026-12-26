"""Frozen one-dimensional response models, separate from future time-series rows."""

import re
from time import perf_counter
import numpy as np

from . import rollout, kernel, residual_basis
from .observations import NUM
from .records import fingerprint

# An explicit grammar: independently select input and output coordinates.
# Its primitives are supplied, the pairing and numerical parameters are learned.
_COORD = {
    "linear": lambda z: z,
    "log": np.log,
    "reciprocal": np.reciprocal,
    "square": np.square,
    "sqrt": np.sqrt,
}
_DOMAIN = {
    "linear": "有限",
    "log": "> 0",
    "reciprocal": "≠ 0",
    "square": "有限",
    "sqrt": "≥ 0",
}


def _fit(x, y, u, v):
    a = _COORD[u](x)
    b = _COORD[v](y)
    scale = a.std()
    if scale <= np.finfo(float).eps * max(abs(a.mean()), np.finfo(float).tiny):
        raise ValueError("输入尺度不可辨识")
    z = (a - a.mean()) / scale
    slope = float(np.mean(z * (b - b.mean())) / scale)
    bias = float(b.mean() - slope * a.mean())
    if not np.isfinite([slope, bias]).all():
        raise ArithmeticError("系数非有限")
    return dict(
        method=u + "/" + v, slope=slope, bias=bias, domain=_DOMAIN[u], parameters=2
    )


def _eval(model, x):
    if "graph" in model:
        from .math_graph import evaluate

        return evaluate(model["graph"], np.asarray(x, float).reshape(-1, 1))[
            :, 0
        ].reshape(np.shape(x))
    if model["method"] == "residual":
        return residual_basis.predict(
            model["basis_model"], np.asarray(x).reshape(-1, 1)
        )[:, 0].reshape(np.shape(x))
    if model["method"] == "mean":
        return np.full_like(np.asarray(x, float), model["level"])
    u, v = model["method"].split("/")
    value = model["slope"] * _COORD[u](np.asarray(x, float)) + model["bias"]
    out = np.exp(value) if v == "log" else value
    if not np.isfinite(out).all():
        raise ArithmeticError("预测非有限")
    return out


def _error(pred, true):
    return float(np.sqrt(np.mean(np.square(pred - true))))


def _formula(model, key):
    u, v = model["method"].split("/")
    var = {
        "linear": key,
        "log": f"log({key})",
        "square": f"({key})²",
        "sqrt": f"sqrt({key})",
        "reciprocal": f"(1/{key})",
    }[u]
    raw = f"{model['slope']:.17g}*{var}{model['bias']:+.17g}"
    return f"exp({raw})" if v == "log" else raw


def choose(x, y, old, policy=None):
    """Freeze the winner before reading the final test block. Report its
    holdout evidence separately from the deployment refit on all known rows."""
    n, mid, last = old["split"]
    end = n + mid
    baseline = dict(
        method="original",
        parameters=len(old["program"]["terms"]) + 1,
        validation=old["validation"],
        domain="按原程序逐点核对",
        rhs=old["rhs"],
    )
    rows = [baseline]
    for u in _COORD:
        for v in ("linear", "log"):
            row = dict(method=u + "/" + v, parameters=2)
            rows.append(row)
            try:
                with np.errstate(invalid="raise", divide="raise", over="raise"):
                    early = _fit(x[:n], y[:n], u, v)
                    loss = _error(_eval(early, x[n:end]), y[n:end])
                    later = _fit(x[:end], y[:end], u, v)
                    drift = _error(_eval(early, x[:end]), _eval(later, x[:end]))
                    row.update(validation=loss, drift=drift)
            except (ArithmeticError, ValueError):
                row.update(rejected="坐标域或尺度不适用")
    if policy and policy.get("adaptive"):
        return _compete(x, y, old, policy, rows, n, end)
    # No bonus for retesting transformations on the outer block.
    # Penalize drift and the number of estimated coefficients (AIC scale).
    pool = [r for r in rows if "validation" in r]
    for r in pool:
        r["score"] = float(
            (r["validation"] + r.get("drift", 0) / n) * np.exp(r["parameters"] / n)
        )
    winner = min(pool, key=lambda r: r["score"])
    model = dict(
        baseline, fit_rows=end, holdout_rmse=old["rmse"], supported=old["supported"]
    )
    if winner is not baseline:
        try:
            with np.errstate(invalid="raise", divide="raise", over="raise"):
                u, v = winner["method"].split("/")
                pre = _fit(x[:end], y[:end], u, v)
                loss = _error(_eval(pre, x[end:]), y[end:])
                supported = bool(
                    loss < 0.95 * old["baseline_rmse"]
                    and loss < 0.35 * max(y[:end].std(), 1e-12)
                )
                deployed = _fit(x, y, u, v)
                model = dict(
                    deployed,
                    validation=winner["validation"],
                    fit_rows=len(x),
                    holdout_rmse=loss,
                    supported=supported,
                    prefix=pre,
                    rhs=_formula(deployed, old["program"]["inputs"][0]),
                )
        except (ArithmeticError, ValueError):
            winner.update(rejected="扩展样本超出定义域，撤回扩展")
    return model, dict(
        selection=rows, split=[n, mid, last], original_holdout=old["rmse"]
    )


def _compete(x, y, old, policy, rows, n, end):
    # Every finalist is frozen before the outer block. Never silently
    # substitute coefficients refit on the same rows used as evidence.
    scale = max(float(y[:n].std()), 1e-12)
    control = _error(np.full(end - n, y[:n].mean()), y[n:end])
    rows.append(dict(method="mean", parameters=1, validation=control))
    search = kernel.plan(
        n,
        1,
        [r["validation"] / scale for r in rows if "validation" in r],
        True,
        policy["history"],
    )

    def fit(count):
        return kernel.construct(x[:count, None], y[:count, None], search, policy)

    if search["budget"]:
        start = perf_counter()
        try:
            trial = fit(n)
            pred = residual_basis.predict(trial, x[n:end, None])[:, 0]
            rows.append(
                dict(
                    method="residual",
                    parameters=trial["parameters"],
                    validation=_error(pred, y[n:end]),
                    ms=1000 * (perf_counter() - start),
                    generated=trial["generated"],
                    stop=trial["stop"],
                    prior=trial["prior_status"],
                )
            )
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            rows.append(dict(method="residual", rejected=str(exc)))
    tickets = []
    for r in rows:
        if "validation" not in r:
            continue
        name = r["method"]
        domain = _DOMAIN.get(name.split("/")[0], r.get("domain", "有限"))
        card = kernel.ticket(
            name,
            [r["validation"] / scale],
            r["parameters"],
            domain,
            r.get("ms", 0),
            risk=r.get("drift", 0) / (n * scale),
        )
        r["card"] = card
        tickets.append(card)
    decision = kernel.decide(tickets, "mean", history=policy["history"])
    name = decision["selected"]
    winner = next(r for r in rows if r["method"] == name)
    original = dict(
        method="original",
        parameters=rows[0]["parameters"],
        rhs=old["rhs"],
        domain=rows[0]["domain"],
        validation=old["validation"],
        holdout_rmse=old["rmse"],
        supported=old["supported"],
        fit_rows=end,
    )
    model = original
    if name != "original":
        key = old["program"]["inputs"][0]
        try:
            with np.errstate(invalid="raise", divide="raise", over="raise"):
                if name == "residual":
                    m = fit(end)
                    dep = dict(
                        method=name,
                        basis_model=m,
                        rhs=residual_basis.render(m, [key])[0],
                        parameters=m["parameters"],
                        domain="有限，受生成式数值域限制",
                    )
                elif name == "mean":
                    dep = dict(
                        method=name,
                        level=float(y[:end].mean()),
                        parameters=1,
                        domain="有限",
                        rhs=f"{y[:end].mean():.17g}",
                    )
                else:
                    dep = _fit(x[:end], y[:end], *name.split("/"))
                    dep["rhs"] = _formula(dep, key)
                loss = _error(_eval(dep, x[end:]), y[end:])
                model = dict(
                    dep,
                    validation=winner["validation"],
                    fit_rows=end,
                    holdout_rmse=loss,
                    supported=bool(
                        name != "mean"
                        and loss < 0.95 * old["baseline_rmse"]
                        and loss < 0.35 * max(y[:end].std(), 1e-12)
                    ),
                )
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            decision.update(selected="original", rollback=str(exc))
    decision.update(
        verdict="supported" if model["supported"] else "insufficient",
        test_rows=len(y) - end,
        rmse=model["holdout_rmse"],
        control=old["baseline_rmse"],
    )
    return model, dict(
        selection=rows,
        split=list(old["split"]),
        original_holdout=old["rmse"],
        decision=decision,
        search=search,
    )


def attach(table, state, result, desk=None):
    start = perf_counter()
    if state.get("temporal") or len(table.names) != 2 or len(state["programs"]) != 1:
        return
    target = next(iter(state["programs"]))
    program = state["programs"][target]
    key = program["inputs"][0]
    x, y = table.data[:, [table.names.index(key), table.names.index(target)]].T
    old = result["evidence"]["models"][target]
    model, audit = choose(x, y, old, state.get("policy"))
    ref = fingerprint([table.names, table.data.tolist()])
    original = state["model_id"]
    span = x[: model["fit_rows"]]
    prior_span = x[: sum(old["split"][:2])]
    model.update(
        input=key,
        target=target,
        training_id=ref,
        original_id=original,
        observed_bounds=[float(x.min()), float(x.max())],
        original_bounds=[float(prior_span.min()), float(prior_span.max())],
        original_supported=old["supported"],
        bounds=[float(span.min()), float(span.max())],
    )
    from .math_options import enabled

    if enabled("representation") and model["method"] != "original":
        from . import math_graph

        g = math_graph.response(model)
        check = math_graph.verify(
            g,
            x[: model["fit_rows"], None],
            _eval(model, x[: model["fit_rows"]])[:, None],
        )
        if check["passed"]:
            model["graph"] = g
    model["model_id"] = (
        original if model["method"] == "original" else fingerprint(model)
    )
    state.update(static_model=model, model_id=model["model_id"])
    if "decision" in audit:
        audit["decision"]["model_id"] = model["model_id"]
        if desk and model["method"] != "mean":
            kernel.remember(
                desk,
                state,
                model["method"],
                not model["supported"],
                fingerprint([ref, model["method"]]),
                model.get("basis_model", {}).get("recipe"),
            )
    result["evidence"]["static_model"] = model
    result["evidence"]["static_selection"] = dict(
        audit, ms=1000 * (perf_counter() - start)
    )
    result["metrics"]["candidates"] += len(audit["selection"]) - 1
    result["steps"].append("比较输入和输出坐标组合，冻结选模后用末段检验")
    status = "通过预测检验" if model["supported"] else "证据不足，查询仅供探索"
    result["answer"] += (
        f"\n静态查询保存 {target} ≈ {model['rhs']}。{model['parameters']} 个拟合参数，"
        f"前缀模型末段 RMSE {model['holdout_rmse']:.6g}，{status}。"
        f"查询版拟合前 {model['fit_rows']} 行，编号 {model['model_id'][:10]}。"
    )


_CHANGE = re.compile(
    r"新(?:数据|观测|样本|表格)|换(?:一组|一批|数据)|替换数据|new (?:data|samples)|replace data",
    re.I,
)
_REFIT = re.compile(r"重新拟合|重拟合|重新建模|refit", re.I)
_INTENT = re.compile(
    r"预测|求出?|估计|计算|取值|是多少|代入|给出|predict|evaluate|estimate|what is",
    re.I,
)
_LIST = re.compile(
    rf"({NUM}(?:(?:\s*[,，、;；]\s*|\s+|\s*和\s*|\s*及\s*|\s+and\s+){NUM})*)", re.I
)


def points(message, key, target):
    """Bind a numeric list to the saved independent variable, never a bare column."""
    if _CHANGE.search(message) or not _INTENT.search(message):
        return None
    if re.search(rf"\n\s*{NUM}\s*[,，;|\t]\s*{NUM}\s*\n\s*{NUM}", message):
        return None
    token = rf"(?<![A-Za-z0-9_]){re.escape(key)}(?![A-Za-z0-9_])"
    match = re.search(
        token
        + r"\s*(?:(?:分别|依次|的值|取值|等于|取|为|是|在|=|:|：|is|at|of)\s*)*[\[（(]?\s*(?=[+\-.\d])",
        message,
        re.I,
    )
    if not match:
        return None
    values = _LIST.match(message, match.end())
    if not values:
        return None
    tail = message[values.end() :].strip()
    if re.search(r"\d", tail.replace(target, "")):
        raise ValueError("检测到多组数值，请按单列提供待预测的自变量。")
    numbers = list(map(float, re.findall(NUM, values.group())))
    if not np.isfinite(numbers).all():
        raise ValueError("查询点必须为有限值。")
    return numbers


def _reply(state, values, original_only, refit):
    model = state["static_model"]
    key, target = model["input"], model["target"]
    original = state["programs"][target]
    use_old = original_only or model["method"] == "original"
    lo, hi = (
        model.get("original_bounds", model["bounds"]) if use_old else model["bounds"]
    )
    observed = model.get("observed_bounds", model["bounds"])
    rows = []
    for point in values:
        try:
            prior = rollout.execute(original, [point])
        except (ArithmeticError, ValueError):
            prior = None
        try:
            with np.errstate(invalid="raise", divide="raise", over="raise"):
                y = prior if use_old else float(_eval(model, point))
        except (ArithmeticError, ValueError):
            y = None
        rows.append(
            dict(
                x=point,
                y=y,
                original_y=prior,
                extrapolated=not lo <= point <= hi,
                outside_observed=not observed[0] <= point <= observed[1],
                status="ok" if y is not None else "domain_error",
            )
        )
    version = model["original_id"] if use_old else model["model_id"]
    q = dict(
        input=key,
        target=target,
        model_id=version,
        training_id=model["training_id"],
        bounds=[lo, hi],
        observed_bounds=observed,
        method="original" if use_old else model["method"],
        rows=rows,
        refit=refit,
    )
    lines = [
        ("重新拟合旧表后使用" if refit else "沿用")
        + "静态模型 "
        + version[:10]
        + f"，{key} 训练范围 [{lo:g}, {hi:g}]。"
    ]
    supported = (
        model.get("original_supported", model["supported"])
        if use_old
        else model["supported"]
    )
    if not supported:
        lines.append("前缀模型证据不足，以下是探索性估计。")
    lines.append(f"{key}    {target}    范围")
    for r in rows:
        y = "超出定义域或数值范围" if r["y"] is None else f"{r['y']:.10g}"
        lines.append(
            f"{r['x']:.12g}    {y}    "
            + (
                "观测外推"
                if r["outside_observed"]
                else "拟合外推（已有观测）"
                if r["extrapolated"]
                else "区间内"
            )
        )
    conflict = [
        (abs(r["y"] - r["original_y"]), r["x"])
        for r in rows
        if r["y"] is not None and r["original_y"] is not None
    ]
    if conflict and max(conflict)[0] > 0:
        gap, at = max(conflict)
        q["experiment"] = dict(x=at, gap=gap, model_id=version)
        lines.append(
            f"在查询点中，两个版本在 {key}={at:.9g} 处分歧最大，建议实测 {target}，核对差值 {gap:.6g}。"
        )
    count = sum(r["y"] is not None for r in rows)
    return dict(
        kind="projection",
        answer="\n".join(lines),
        evidence=dict(
            static_query=q,
            plan=(["refit"] if refit else ["load"]) + ["evaluate"],
            checks=dict(coverage=count == len(rows)),
        ),
        metrics=dict(queries=len(rows), predicted=count),
        steps=["按保存的变量和原顺序求值，标记外推与定义域"],
    )


def follow(desk, previous, message):
    if not previous or "static_model" not in previous[1]:
        return None
    from . import workflow

    table, state, parent = previous
    model = state["static_model"]
    if (
        model["method"] != "original"
        and fingerprint({k: v for k, v in model.items() if k != "model_id"})
        != model["model_id"]
    ):
        return dict(
            kind="research",
            answer="静态程序版本不一致，请重新拟合。",
            steps=[],
            metrics={},
            evidence=dict(checks=dict(version=False)),
        )
    try:
        values = points(message, model["input"], model["target"])
    except ValueError as exc:
        result = dict(
            kind="research",
            answer=str(exc),
            metrics={},
            steps=["核对查询点"],
            evidence=dict(plan=["load"], checks={"points": False}),
        )
        return workflow.commit(desk, table, state, result, parent)
    if values is None:
        return None
    refit = bool(
        _REFIT.search(message)
        and not re.search(
            r"不(?:要|用|必)?(?:重新拟合|重拟合)|without refit", message, re.I
        )
    )
    if refit:
        from .research_table import study

        fit = study(table, "静态预测 " + model["target"])
        state = workflow.capture(table, fit, state)
        kernel.setup(desk, state)
        attach(table, state, fit, desk)
    reply = _reply(
        state,
        values,
        bool(re.search("原式|原公式|原模型|original", message, re.I)),
        refit,
    )
    if refit:
        reply["evidence"]["fit"] = fit["evidence"]
    return workflow.commit(desk, table, state, reply, parent)
