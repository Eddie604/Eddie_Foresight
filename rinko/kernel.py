"""Shared decision policy for research objects. Outcomes are never input to fit()."""

from math import isfinite
import re
import numpy as np
from .records import fingerprint


def identity(model):
    """Name executable coefficients, not clocks, search traces or explanations."""
    if model.get("kind") == "constructed":
        return fingerprint([model["math"]["graph"], model["time_unit"]])
    if "basis" in model and "remainder" in model and "time_unit" in model:
        obj = model["object"]
        return fingerprint(
            dict(
                field={
                    k: model[k]
                    for k in (
                        "names",
                        "order",
                        "kind",
                        "location",
                        "scale",
                        "basis",
                        "time_unit",
                        "remainder",
                        "operators",
                        "local_ops",
                        "ridge",
                        "sample_interval",
                    )
                    if k in model
                },
                coefficients=obj["coefficients"],
                loadings=obj["loadings"],
            )
        )
    return fingerprint(model)


def ticket(method, errors, parameters, domain, ms=0, *, risk=0, work=None):
    """Same loss units per contest. Neither wall-time jitter nor test labels decide."""
    valid = bool(errors and all(isfinite(v) and v >= 0 for v in errors))
    return dict(
        method=method,
        eligible=valid,
        domain=domain,
        parameters=int(parameters),
        work=int(work if work is not None else parameters),
        elapsed_ms=float(ms),
        loss=float(np.linalg.norm(errors) / np.sqrt(len(errors))) if valid else None,
        worst=float(max(errors)) if valid else None,
        risk=float(risk),
    )


def decide(rows, baseline=None, *, history=(), informative=True, band=0.02):
    rows = [r for r in rows if r["eligible"]]
    if not rows:
        raise ValueError("没有可执行且通过数值检查的候选。")
    for r in rows:
        penalties = [item["lost"] for item in history if item["method"] == r["method"]]
        r["prior_failures"] = sum(penalties)
        r["score"] = (r["loss"] + 0.1 * r["worst"] + r["risk"]) * (
            1 + sum(penalties) / (20 * (1 + len(penalties)))
        )
    best = min(r["score"] for r in rows)
    near = [r for r in rows if r["score"] <= best * (1 + band) + 1e-10]
    pick = min(near, key=lambda r: (r["work"], r["parameters"], r["score"]))
    control = next((r for r in rows if r["method"] == baseline), None)
    if control and (not informative or pick["score"] >= control["score"]):
        pick = control
    return dict(
        selected=pick["method"],
        eligible=len(rows),
        score=pick["score"],
        verdict="insufficient" if pick is control or not informative else "candidate",
        alternatives=[r["method"] for r in near],
        policy="同任务误差与最差窗口、漂移及失败历史评分，相近时优先较小执行成本。",
    )


def plan(n, dim, errors, adaptive, history=()):
    """Bound the follow-up search by the observed residual and available information."""
    valid = [v for v in errors if isfinite(v)]
    if not adaptive:
        return dict(budget=0, reason="disabled")
    if n < 12 or n > 2048 or dim > 10 or n < 2 * dim + 4:
        return dict(
            budget=0,
            reason="insufficient_support" if n < 12 or n < 2 * dim + 4 else "budget",
        )
    if valid and min(valid) < np.sqrt(np.finfo(float).eps):
        return dict(budget=0, reason="resolved")
    failures = sum(int(h["lost"]) for h in history if h["method"] == "residual")
    return dict(
        budget=max(1, min(6, n // (dim + 2)) - failures),
        reason="residual" if valid else "failed",
        failures=failures,
    )


def setup(desk, state):
    adaptive = getattr(desk, "adaptive", True)
    scope = (
        ("clock" if state["temporal"] else "response") + ":" + str(len(state["names"]))
    )
    past = (
        [e for e in desk.bank.get("method_outcomes", []) if e["scope"] == scope][-12:]
        if adaptive
        else []
    )
    from .math_options import enabled

    imports = []
    if adaptive and enabled("transfer") and enabled("representation"):
        if enabled("evolution"):
            imports = [
                r for r in desk.bank.get("method_outcomes", []) if r.get("recipe")
            ][-64:]
        else:
            imports = [
                r
                for r in desk.bank.get("method_outcomes", [])
                if r.get("recipe") and not r["lost"]
            ][-6:]
    labels = state["names"] if state["temporal"] else list(state["programs"])

    def unit(k):
        found = re.search(r"\[([^\[\]]{1,24})\]$", k)
        return found[1] if found else None

    units = list(map(unit, labels))
    state["policy"] = dict(
        adaptive=adaptive,
        scope=scope,
        history=past,
        imports=imports,
        units=units if any(units) else None,
    )
    return state["policy"]


def prior(policy):
    for entry in reversed(policy.get("history", ())):
        if entry["method"] == "residual":
            return () if entry["lost"] else entry.get("recipe", ())
    return ()


def remember(desk, state, method, lost, token, recipe=None):
    policy = state.get("policy", {})
    if not policy.get("adaptive"):
        return
    old = desk.bank.get("method_outcomes", [])
    if any(row["token"] == token for row in old):
        return
    entry = dict(scope=policy["scope"], method=method, lost=bool(lost), token=token)
    from .math_options import enabled

    if recipe and (not lost or enabled("evolution")):
        entry["recipe"] = recipe
    desk._commit(dict(desk.bank, method_outcomes=(old + [entry])[-64:]))


def feedback(desk, state, validation, old_table):
    scores = validation["scores"]
    model = state.get("representation")
    if not model or "representation" not in scores or "original" not in scores:
        return
    a = scores["original"].get("normalized")
    b = scores["representation"].get("normalized")
    if a is None or b is None:
        return
    token = fingerprint(
        [model["id"], state["pending"]["representation"]["origin"], validation["n"]]
    )
    lost = b > a
    revision = dict(
        model_id=model["id"],
        method=model["selected"],
        lost=lost,
        original=a,
        selected=b,
        target=state["model_id"] if lost else model["id"],
        rows=validation["n"],
    )
    validation["revision"] = revision
    state["revisions"] = (state.get("revisions", []) + [revision])[-16:]
    if lost:
        # A refit on extra rows has a different fingerprint. Also pause
        # the losing generator for one automatic decision on this lineage.
        state["skip_once"] = model["selected"]
        state["withdrawn"] = model["id"]
    elif state.get("withdrawn") == model["id"]:
        state.pop("skip_once", None)
        state.pop("withdrawn")
    remember(
        desk,
        state,
        model["selected"],
        lost,
        token,
        model["model"].get("basis_model", {}).get("recipe"),
    )


def register(state, result, table):
    """Set the active version from the actual product, independent of the requested plan."""
    e = result["evidence"]
    reg = state.get("research", {})
    # Keep opaque unit strings. Do not guess a dimension from a column name.
    units = state.setdefault("units", {})
    for name in table.names:
        match = re.search(r"\[([^\[\]]{1,24})\]$", name)
        if match:
            units.setdefault(name, match[1])
    versions = {
        k: {**v, "available": False} for k, v in reg.get("versions", {}).items()
    }
    policy = state.get("policy", {})

    def add(ref, kind, slot, domain=None):
        versions.pop(ref, None)
        versions[ref] = dict(kind=kind, slot=slot, domain=domain, available=True)
        return ref

    original = add(fingerprint(state["programs"]), "original", "programs")
    field = state.get("continuous")
    if field:
        add(identity(field), "field", "continuous")
    if state.get("repaired"):
        add(fingerprint(state["repaired"]), "repaired", "repaired")
    static = state.get("static_model")
    if static and static["method"] != "original":
        add(static["model_id"], static["method"], "static_model", static.get("domain"))
    rep = state.get("representation")
    if rep and rep["id"] != original:
        add(rep["id"], rep["selected"], "representation")
    product = e.get("forecast") or e.get("static_query")
    if product:
        active = product["model_id"]
    elif e.get("continuous"):
        active = identity(e["continuous"])
    elif e.get("prospective_validation", {}).get("revision"):
        active = e["prospective_validation"]["revision"]["target"]
    elif e.get("models"):
        active = state["model_id"]
    else:
        active = reg.get("active_id", state["model_id"])
    if active not in versions:
        raise ValueError("结果未绑定到已保存的可执行模型")
    role = {
        k: (
            "clock"
            if k == state.get("time")
            else "state"
            if state["temporal"]
            else "target"
            if k in state["programs"]
            else "input"
        )
        for k in table.names
    }
    decision = e.get("horizon", {}).get("decision") or e.get(
        "static_selection", {}
    ).get("decision")
    if decision and decision.get("model_id") != active:
        raise ValueError("选择证据和执行模型不一致")
    if not decision and reg.get("active_id") == active:
        decision = reg.get("decision")
    plan = e.get("plan", ["fit"])
    if e.get("static_selection", {}).get("search", {}).get("budget"):
        plan = ["fit", "construct", "validate", "freeze"]
    if e.get("static_query", {}).get("experiment") or e.get("horizon", {}).get(
        "experiment"
    ):
        plan = [*plan, "design_measurement"]
    goal = (
        "query"
        if e.get("static_query")
        else "forecast"
        if e.get("forecast")
        else "validate"
        if e.get("prospective_validation")
        else "field"
        if e.get("continuous")
        else plan[-1]
        if plan
        else "inspect"
    )
    info = dict(
        active_id=active,
        original_id=original,
        goal=goal,
        roles=role,
        units={k: state.get("units", {}).get(k) for k in role},
        versions=dict(list(versions.items())[-32:]),
        plan=plan,
        decision=decision,
        adaptive=policy.get("adaptive", False),
        revisions=state.get("revisions", []),
        prior_count=len(policy.get("history", [])),
    )
    if product:
        info["outputs"] = len(product.get("rows", []))
    if e.get("horizon", {}).get("search"):
        info["search"] = e["horizon"]["search"]
    if e.get("static_selection", {}).get("search"):
        info["search"] = e["static_selection"]["search"]
    if e.get("prospective_validation"):
        info["measurement"] = dict(
            rows=e["prospective_validation"]["n"],
            scores=e["prospective_validation"]["scores"],
        )
    if e.get("failures") or any(v is False for v in e.get("checks", {}).values()):
        info["failures"] = e.get("failures") or [
            k for k, v in e["checks"].items() if not v
        ]
        info["next_action"] = "review"
    elif decision and decision.get("verdict") == "insufficient":
        info["next_action"] = "measure"
    elif goal == "forecast":
        info["next_action"] = "verify"
    else:
        info["next_action"] = "reuse"
    state["research"] = e["research"] = info
    from .math_audit import expose

    expose(state, result, table, info, resolve(state, active))
    if e.get("forecast") or e.get("static_query"):
        e["model_id"] = active
    return active


def construct(x, y, search, policy):
    from .math_transfer import construct as fit

    if not search["budget"]:
        raise ValueError("当前证据或预算不足")
    return fit(x, y, budget=search["budget"], prior=prior(policy), policy=policy)


def resolve(state, ref=None):
    """Return a checked executor from this turn, never silently bind a past id to a new slot."""
    reg = state["research"]
    ref = ref or reg["active_id"]
    row = reg["versions"].get(ref)
    if not row or not row["available"]:
        raise ValueError("该版只可从对应历史轮次读取。")
    slot = row["slot"]
    obj = state[slot]
    if slot == "representation":
        obj = obj["model"]
    if slot == "static_model":
        executable = {k: v for k, v in obj.items() if k != "model_id"}
        actual = fingerprint(executable)
    else:
        actual = identity(obj) if slot == "continuous" else fingerprint(obj)
    if actual != ref:
        raise ValueError("保存程序与指定版本不符，已停止执行。")
    return obj
