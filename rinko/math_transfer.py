"""Bind coefficient-free recipes across task types and validate on new samples."""

from copy import deepcopy
import numpy as np
from . import residual_basis as rb, math_graph as graph
from .math_options import enabled
from . import representation_change as evolution, construction_rules


def proposals(policy, d):
    if not enabled("transfer"):
        return []
    imports = []

    def remap(tree, mapping):
        op, *args = tree
        if op in ("raw", "z"):
            k = args[0]
            if k not in mapping:
                mapping[k] = len(mapping)
            return [op, mapping[k]]
        return [op, *[remap(a, mapping) for a in args]]

    for source in reversed(policy.get("imports", [])):
        if source["scope"] == policy["scope"]:
            continue
        for item in source["recipe"]:
            slots = {}
            try:
                expr = remap(item["expr"], slots)
                rb._parse(expr, d)
            except (ValueError, KeyError, IndexError, TypeError):
                continue
            for j in range(min(3, d - len(slots) + 1)):

                def shift(tree):
                    op, *args = tree
                    return (
                        [op, args[0] + j]
                        if op in ("raw", "z")
                        else [op, *map(shift, args)]
                    )

                imports.append(
                    dict(
                        source=source["scope"],
                        token=source["token"],
                        mapping={str(k): v + j for k, v in slots.items()},
                        recipe=dict(dim=d, expr=shift(expr)),
                    )
                )
                if len(imports) >= 8:
                    return imports
    return imports


def expand(model, x):
    """Move affine corrections of standardized quadratic features into the linear part."""
    d = x.shape[1]
    w = np.asarray(model["weights"]).copy()
    b = np.asarray(model["bias"]).copy()
    recipes = deepcopy(model["recipe"])
    scale = np.asarray(model["scale"])
    ratio = np.asarray(model["offset"]) / scale
    changes = []
    for k, item in enumerate(recipes):
        op, *args = item["expr"]
        if op == "square":
            args *= 2
        if op not in ("mul", "square") or any(a[0] != "z" for a in args):
            continue
        i, j = [a[1] for a in args]
        coefficient = w[d + k].copy()
        w[i] -= ratio[j] * coefficient
        w[j] -= ratio[i] * coefficient
        b -= ratio[i] * ratio[j] * coefficient
        w[d + k] = coefficient / scale[i] / scale[j]
        item["expr"] = (
            ["square", ["raw", i]] if i == j else ["mul", ["raw", i], ["raw", j]]
        )
        changes.append(k)
    if not changes:
        return
    trial = dict(model, weights=w.tolist(), bias=b.tolist(), recipe=recipes)
    before = rb.predict(model, x)
    after = rb.predict(trial, x)
    if not np.allclose(before, after, atol=1e-11, rtol=1e-10):
        return
    model["normalized"] = {
        key: model[key] for key in ("weights", "bias", "recipe", "transfer")
    }
    model["expansion"] = dict(
        features=changes, max_abs=float(abs(before - after).max())
    )
    entries = deepcopy(model["transfer"]["used"])
    for m in entries:
        i = model["recipe"].index(m["recipe"])
        if i in changes:
            m["original_recipe"] = m["recipe"]
            m["recipe"] = recipes[i]
    model.update(
        weights=w.tolist(),
        bias=b.tolist(),
        recipe=recipes,
        transfer=dict(model["transfer"], used=entries),
    )


def _refit_support(design, y, keep):
    """Refit whole output groups with column scaling and a rank guard."""
    a = design[:, keep]
    norm = np.linalg.norm(a, axis=0)
    if np.any(norm == 0):
        raise ValueError("零列")
    w, _, rank, _ = np.linalg.lstsq(a / norm, y, rcond=1e-10)
    if rank < len(keep):
        raise ValueError("不可辨识")
    matrix = np.zeros((design.shape[1], y.shape[1]))
    matrix[keep] = w / norm[:, None]
    return matrix


def trim(model, x, y, seeds):
    """Backward group ablation. Prefix ranks proposals; both later blocks veto.

    All blocks are internal, including recipe search. Do not treat these errors
    as an independent test. Never infer a deletion from coefficient size.
    """
    d = x.shape[1]
    trees = [rb._parse(r["expr"], d) for r in model["recipe"]]
    if not trees or len(x) < 32 or d + len(trees) > 12:
        return
    a = rb._design(x, trees, np.array(model["offset"]), np.array(model["scale"]))
    design = np.column_stack([np.ones(len(x)), x, a[:, d:]])
    keep = list(range(design.shape[1]))
    start, split, _ = model["cuts"]
    if start <= 2 * len(keep):
        return
    scale = np.maximum(np.std(y[:start], axis=0), np.finfo(float).eps)
    log = model["ablation"] = []

    def errors(cols):
        out = []
        for left, right in [(start, split), (split, len(y))]:
            m = _refit_support(design[:left], y[:left], cols)
            diff = (design[left:right] @ m - y[left:right]) / scale
            out.append(np.sqrt(np.mean(diff**2, axis=0)))
        return np.array(out)

    try:
        baseline = errors(keep)
        if enabled("evolution"):
            keep = evolution.select_support(
                design, y, keep, start, scale, _refit_support, errors, baseline, log
            )
        while not enabled("evolution") and len(keep) > 1:
            trials = []
            for i in keep:
                cols = [j for j in keep if j != i]
                trial = _refit_support(design[:start], y[:start], cols)
                err = (design[:start] @ trial - y[:start]) / scale
                trials.append((float(np.mean(err**2)), i, cols))
            _, i, cols = min(trials)
            loss = errors(cols)
            eligible = bool(
                np.all(loss <= baseline * np.sqrt(1 + np.log(start) / start) + 1e-11)
            )
            log.append(
                dict(
                    removed=i,
                    baseline=baseline.tolist(),
                    challenger=loss.tolist(),
                    eligible=eligible,
                )
            )
            if not eligible:
                break
            keep = cols
        if len(keep) == design.shape[1]:
            return
        m = _refit_support(design, y, keep)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        log.append(dict(eligible=False, reason=str(exc)))
        return
    model["untrimmed"] = {
        k: model[k]
        for k in ("weights", "bias", "recipe", "parameters", "prior_reused", "transfer")
    }
    retained = [i for i in keep if i > d]
    recipe = [model["recipe"][i - d - 1] for i in retained]
    weights = np.vstack((m[1 : d + 1] * np.array(model["scale"])[:, None], m[retained]))
    used = [entry for entry in model["transfer"]["used"] if entry["recipe"] in recipe]
    model.update(
        recipe=recipe,
        weights=weights.tolist(),
        parameters=int(np.count_nonzero(m)),
        bias=(m[0] + np.array(model["offset"]) @ m[1 : d + 1]).tolist(),
        retained=keep,
        transfer=dict(model["transfer"], used=used),
        prior_reused=sum(t in seeds for t in recipe),
    )


def refine(model, x, y, units, temporal):
    """Fit in physical input coordinates, keeping nonlinear features fixed."""
    from .constraint_fit import propose

    d = x.shape[1]
    trees = [rb._parse(r["expr"], d) for r in model["recipe"]]
    z = rb._design(x, trees, np.array(model["offset"]), np.array(model["scale"]))
    design = np.column_stack([np.ones(len(x)), x, z[:, d:]])
    weights = graph.coefficients(model)
    if model.get("retained") and 0 not in model["retained"]:
        weights[0] = 0
    # A very large origin can make the expanded intercept numerically unsafe.
    if not np.allclose(design @ weights, rb.predict(model, x), rtol=1e-10, atol=1e-11):
        model["constraint_evidence"] = [dict(status="原坐标展开失精，保留标准化执行")]
        return model
    model["physical_readout"] = weights.tolist()
    log = []
    dim = None
    if units:
        if len(units) != y.shape[1] or not all(units):
            return model
        # With explicit dimensions, unknown raw-input dimensions are never inferred.
        raw = (
            units * (d // len(units))
            if temporal and d % len(units) == 0
            else [None] * d
        )
        dim = [[(u, "1") for u in units]]
        for unit in raw:
            dim.append(
                [
                    None if not unit else ("1", "1") if u == unit else (u, unit)
                    for u in units
                ]
            )
        for tree in trees:
            dim.append([None if "raw" in str(tree) else (u, "1") for u in units])
    link = propose(design, y, weights, dim, log)
    if link and enabled("evolution"):
        try:
            evidence = evolution.missing_structure(design, y, weights, x)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            evidence = dict(failure=str(exc))
        if evidence:
            link = None
            for row in log:
                if row["status"] == "候选":
                    row["status"] = "残差结构待复查"
            log.append(dict(status="暂停参数绑定", windows=evidence))
    if log:
        model["constraint_evidence"] = log
    if link:
        m, count = link
        model["unconstrained"] = dict(
            weights=model["weights"],
            bias=model["bias"],
            parameters=model["parameters"],
            physical_readout=model["physical_readout"],
        )
        model.update(
            weights=np.vstack(
                (m[1 : d + 1] * np.array(model["scale"])[:, None], m[d + 1 :])
            ).tolist(),
            bias=(m[0] + np.array(model["offset"]) @ m[1 : d + 1]).tolist(),
            physical_readout=m.tolist(),
            parameters=model["parameters"] - count,
            bindings=[
                {k: r[k] for k in ("dependent", "base", "ratio")}
                for r in log
                if r["status"] == "候选"
            ],
        )
    return model


def construct(x, y, budget, prior, policy):
    if not enabled("representation"):
        return rb.fit(x, y, budget=budget, prior=prior)
    policy = {"scope": "local", **(policy or {})}
    incoming = (
        construction_rules.retrieve(policy, x, y)
        if enabled("evolution") and enabled("transfer")
        else proposals(policy, x.shape[1])
    )
    local = list(prior)[:8]
    model = rb.fit(x, y, budget=budget, prior=local + [a["recipe"] for a in incoming])
    used = [a for a in incoming if a["recipe"] in model["recipe"]]
    report = dict(offered=len(incoming), used=used, scope=policy["scope"])
    if used or (incoming and enabled("evolution")):
        # An overlapping tree is a reuse, not necessarily an incremental gain.
        base = rb.fit(x, y, budget=budget, prior=local)
        report["also_discovered_locally"] = all(
            a["recipe"] in base["recipe"] for a in used
        )
        report["without_transfer"] = base["recipe"]
        if enabled("evolution"):
            if model["recipe"] != base["recipe"]:
                verdict = evolution.transfer_contrast(base, model, x, y)
                report["contest"] = verdict
                if not verdict["eligible"]:
                    report["rejected"] = report["used"]
                    report["used"] = []
                    model = base
            elif used:
                report["overlap_only"] = True
    model["transfer"] = report
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            expand(model, x)
    except (ArithmeticError, ValueError) as exc:
        model["expansion"] = dict(rejected=str(exc))
    if enabled("ablation"):
        trim(model, x, y, local + [a["recipe"] for a in incoming])
    model = refine(
        model,
        x,
        y,
        policy.get("units"),
        policy["scope"].startswith(("clock:", "field:")),
    )
    model["graph"] = graph.residual(
        model,
        [f"x{i}" for i in range(x.shape[1])],
        [f"y{j}" for j in range(y.shape[1])],
    )
    check = graph.verify(model["graph"], x, rb.predict(model, x))
    if not check["passed"]:
        raise ValueError("构造图与独立求值不一致")
    model["verification"] = check
    if enabled("evolution"):
        model["evolution"] = evolution.certificate(model)
    return model


def rollback(m, *, all_changes=False):
    if all_changes and ("untrimmed" in m or "normalized" in m):
        original = rollback(m)
        original.pop("evolution", None)
        original.update(original.pop("untrimmed", {}))
        original.update(original.pop("normalized", {}))
        original.pop("expansion", None)
        for key in (
            "physical_readout",
            "verification",
            "retained",
            "constraint_evidence",
        ):
            original.pop(key, None)
        if "graph" in original:
            g = original["graph"]
            original["graph"] = graph.residual(original, g["inputs"], g["outputs"])
        return original
    prior = m.get("unconstrained")
    if prior is None:
        return deepcopy(m)
    model = deepcopy(m)
    model.update(model.pop("unconstrained"))
    model.pop("bindings", None)
    model.pop("evolution", None)
    model.pop("verification", None)
    if "graph" in model:
        model["graph"] = graph.residual(
            model, model["graph"]["inputs"], model["graph"]["outputs"]
        )
    return model
