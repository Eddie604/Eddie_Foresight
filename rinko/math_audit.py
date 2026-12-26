"""Deployment audit. Recompute from the graph and an independent numerical adapter."""

import numpy as np
from . import math_graph as mg
from .math_options import enabled


def _original(state, x, t):
    from .rollout import execute

    programs = state["programs"]
    p = next(iter(programs.values()))
    if p["mode"] == "rate":
        x = np.column_stack(
            (x[1:-1], np.diff(x[:-1], axis=0) / np.diff(t[:-1])[:, None])
        )
    idx = np.linspace(0, len(x) - 1, min(48, len(x)), dtype=int)
    q = x[idx]
    return (
        mg.original(programs),
        q,
        [[execute(m, s) for m in programs.values()] for s in q],
    )


def report(state, e, table, info, slot, model):
    from . import projection, static_query, horizon, residual_basis

    if not enabled("representation"):
        return None
    if slot == "continuous":
        return model.get("math")
    if state["temporal"]:
        t, x = projection.coordinates(table, state)
    else:
        p = next(iter(state["programs"].values()))
        if not all(n in table.names for n in p["inputs"]):
            return None
        x = table.data[:, [table.names.index(n) for n in p["inputs"]]]
        t = None
    if slot in ("programs", "repaired"):
        g, q, expected = _original(dict(programs=model), x, t)
    elif slot == "static_model":
        g = mg.response(model)
        q = x[: model["fit_rows"]]
        if model["method"] == "residual":
            expected = residual_basis.predict(model["basis_model"], q)
        else:
            expected = static_query._eval(
                {k: v for k, v in model.items() if k != "graph"}, q[:, 0]
            )[:, None]
    elif slot == "representation":
        g = mg.discrete(model)
        if not g:
            return None
        k = model["kind"]
        f = e.get("forecast")
        if k == "phase":
            q = np.asarray(f["times"] if f else t)[:, None]
            expected = (
                horizon._harmonics(
                    q[:, 0] - model["t0"], model["frequency"], model["harmonics"]
                )
                @ model["coefficients"]
            )
        elif k == "residual":
            q = np.column_stack((x[1:], np.diff(x, axis=0)))
            expected = residual_basis.predict(model["basis_model"], q)
        elif k == "linear_ar2":
            q = np.column_stack((x[1:], x[:-1]))
            expected = np.column_stack((np.ones(len(q)), q)) @ model["coefficients"]
        elif k == "relative":
            z = np.diff(x, axis=0) / model["scale"]
            basis = np.array(model["basis"])
            q = (
                np.array(
                    [
                        z[i : i + model["depth"]].ravel()
                        for i in range(len(z) - model["depth"] + 1)
                    ]
                )
                @ basis.T
            )
            states = q @ model["transition"]
            expected = np.column_stack(
                (states, (states @ basis[:, -len(model["names"]) :]) * model["scale"])
            )
        elif k == "mean":
            q = x[:1]
            expected = [model["level"]]
        else:
            q = x
            expected = x
    else:
        return None
    verification = mg.verify(g, q, expected)
    if "graph" in model and slot in ("static_model", "representation"):
        deployed = model["graph"]
        if deployed != g:
            raise ValueError("部署图与展示图不一致")
    if f := e.get("static_query"):
        usable = [r for r in f["rows"] if r["status"] == "ok"]
        if usable:
            query = mg.verify(g, [[r["x"]] for r in usable], [[r["y"]] for r in usable])
            verification["query"] = query
            verification["passed"] &= query["passed"]
    if slot == "representation" and e.get("forecast") and model["kind"] == "phase":
        actual = mg.verify(g, q, e["forecast"]["rows"])
        verification["rollout"] = actual
        verification["passed"] &= actual["passed"]
    desc = mg.describe(g)
    if slot == "representation" and model["kind"] in ("lag", "persistence", "relative"):
        desc["parameters"] = model["parameters"]
    return dict(
        **desc,
        graph=g,
        verification=verification,
        transfer=model.get("basis_model", {}).get("transfer"),
    )


def expose(state, result, table, info, model):
    if not enabled("representation"):
        return
    active = info["active_id"]
    slot = info["versions"][active]["slot"]
    e = result["evidence"]
    try:
        item = report(state, e, table, info, slot, model)
        if not item:
            return
        item = dict(item, model_id=active)
        basis = model.get("basis_model", {})
        if basis.get("evolution"):
            item["evolution"] = basis["evolution"]
        info["math"] = item
        if not item["verification"]["passed"]:
            raise ValueError("表示核对超出容差")
        if (
            not e.get("forecast")
            and not e.get("static_query")
            and not e.get("models")
            and not e.get("continuous")
        ):
            return
        lines = [
            f"执行表示 {active[:10]}，{item['terms']} 项，{item['parameters']} 个自由参数。"
        ]
        for section in ("definitions", "equations"):
            lines.extend(f"{k} = {v}" for k, v in item[section].items())
        steps = item.get("evolution", {}).get("stages", [])
        labels = {
            "identity": "代数恒等变换",
            "approximation": "经内部验证的近似压缩",
            "hypothesis": "重新拟合的迁移假设",
        }
        if steps:
            lines.append(
                "变换依据为"
                + "、".join(dict.fromkeys(labels[s["change"]] for s in steps))
                + "。"
            )
        text = "\n".join(lines)
        if len(text) <= 9000:
            result["answer"] += "\n" + text
        else:
            result["answer"] += "\n" + lines[0] + " 完整表达式见研究证据。"
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        info["math_error"] = str(exc)
        info["next_action"] = "review"
        result["answer"] += "\n公式与执行器核对未完成，保留原始记录。"
        e.setdefault("checks", {}).update(math=False, coverage=False)
