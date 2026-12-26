"""Physical-clock adapter and out-of-family feature transfer."""

import numpy as np
from . import canonical, math_graph as graph
from .math_options import enabled


def _feature(key):
    op, seq = key
    if op == "product":
        return graph.product(graph.var(j) for j in seq)
    parts = [
        graph.var(i) if k == 1 else ("mul", graph.const(k), graph.var(i))
        for i, k in enumerate(seq)
        if k
    ]
    if not parts:
        return (op, graph.const(0))
    arg = parts[0]
    for value in parts[1:]:
        arg = ("add", arg, value)
    return op, arg


def _compile(m):
    names = m["names"]
    inputs = names + [f"d({n})/dt" for n in names] if m["order"] == 2 else names
    keys, w = canonical.signature(m)
    lhs = [f"d({n})/dt" if m["order"] == 1 else f"d²({n})/dt²" for n in names]
    g = graph.build(
        inputs, lhs, [_feature(k) for k in keys], w, links=m.get("relations", [])
    )
    info = graph.describe(g)
    if m["order"] == 1:
        from .representation_change import field_contract

        contract = field_contract(keys, w)
        if contract:
            info["contract"] = contract
    info.update(features=[canonical.label(key, names) or "1" for key in keys])
    return g, info


def audit_field(m, t, x):
    """Check independent adapter, including off-trajectory velocities."""
    from .shared_dynamics import _compile as original

    g, info = _compile(m)
    order = m["order"]
    d = x.shape[1]
    states = x if order == 1 else np.column_stack((x, np.gradient(x, t, axis=0)))
    q = states[np.linspace(0, len(x) - 1, min(28, len(x)), dtype=int)]
    q = np.vstack((q, q + 0.019 * np.std(states, axis=0)))
    sd = np.array(m["scale"])
    tau = m["time_unit"]
    z = (q[:, :d] - m["location"]) / sd
    if order == 2:
        z = np.column_stack((z, q[:, d:] * tau / sd))
    rate = original(m)
    expected = np.array([rate(s)[-d:] for s in z]) * sd / tau**order
    check = graph.verify(g, q, expected)
    info.update(
        verification=check, graph=g, scope="原坐标向量场；积分仍使用原步长和初态规则。"
    )
    # Structural rank and direction parameters are independent of scalar CSE.
    if m["kind"] in ("shared", "modal"):
        info["parameters"] = canonical.complexity(m)["parameters"]
    return info


def portable(model, anchor, t, x, cut, policy, units):
    """A recipe may cross task boundaries. Coefficients never cross."""
    from . import kernel, shared_dynamics as sd, residual_basis
    from .simplification import _scores

    if (
        not enabled("transfer")
        or not policy
        or not policy.get("imports")
        or not (32 <= cut <= 1024 and x.shape[1] <= 5)
    ):
        return model
    report = model["audit"]["transfer"] = dict(accepted=False)
    try:
        pos, v, _ = sd._derivatives(t[:cut], x[:cut])
        settings = kernel.plan(len(pos), x.shape[1], [1.0], True)
        candidate = kernel.construct(
            pos,
            v,
            settings,
            dict(policy, scope="field:" + str(x.shape[1]), history=[], units=units),
        )
        report.update(transfer=candidate.get("transfer"), stop=candidate["stop"])
        if not candidate.get("transfer", {}).get("used"):
            return model
        names = model["names"]
        g = graph.residual(candidate, names, [f"d({n})/dt" for n in names])
        desc = graph.describe(g)
        check = graph.verify(g, pos, residual_basis.predict(candidate, pos))
        if not check["passed"]:
            return model
        alt = dict(
            kind="constructed",
            order=1,
            names=names,
            basis_model=candidate,
            location=[0.0] * len(names),
            scale=[1.0] * len(names),
            time_unit=float(np.median(np.diff(t[:cut]))),
            equations=desc["equations"],
            object=dict(
                coefficients=candidate["weights"],
                supported=False,
                interpretation="迁移的特征结构在本任务上重新估计。",
            ),
            math=dict(**desc, graph=g, verification=check),
        )
        origins = [cut + i * (len(t) - cut) // 3 for i in range(3)]
        scales = np.maximum(x[:cut].std(0), 1e-10)
        incumbent = model if model["diagnostics"]["fitted_rows"] == cut else anchor
        old = _scores(incumbent, t, x, origins, scales)
        new = _scores(alt, t, x, origins, scales)
        report.update(
            origins=origins, baseline=old, challenger=new, recipe=candidate["recipe"]
        )
        from .representation_change import compare

        if old and new:
            report["contrast"] = compare(old, new, change="hypothesis")
        if not new or (old and not report["contrast"]["eligible"]):
            return model
        report = dict(report, accepted=True)
        alt["summary"] = (
            "由其他任务提出特征，在本轨迹前缀重新拟合，三起点自由积分通过。"
        )
        alt["diagnostics"] = {
            "reference_kind": model["kind"],
            "validation_rmse": new[0],
            "fitted_rows": cut,
        }
        after = dict(
            **desc,
            coefficients=graph.matrix(g).tolist(),
            order=1,
            kind="constructed",
            cost=desc["nodes"] + 2 * desc["parameters"] + desc["terms"],
        )
        alt["audit"] = dict(
            original=model,
            before=model["audit"]["after"],
            after=after,
            transfer=report,
            equivalence=check,
            trials=[],
            scope="同轨迹跨起点内部验证。",
            decision="系数由本轨迹重估，迁移结果仍须新初态复测。",
            dimensions=list(units) if units else "无量纲元数据，结构待复核。",
        )
        return alt
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        report.update(reason=str(exc))
        return model


def finish(model, anchor, t, x, cut, policy, units):
    if not enabled("representation"):
        return model
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            model["math"] = audit_field(model, t, x)
            if not model["math"]["verification"]["passed"]:
                return model
            return portable(model, anchor, t, x, cut, policy, units)
    except (ArithmeticError, ValueError) as exc:
        model["audit"]["graph_failure"] = str(exc)
        return model
