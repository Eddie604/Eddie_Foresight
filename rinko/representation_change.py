"""Evidence contracts and chart changes for learned numerical representations."""

from fractions import Fraction
from itertools import combinations
import numpy as np
from .math_options import enabled


def compare(reference, trial, *, factor=1.0, floor=0.0, change="approximation"):
    """Every named observable must pass. No cancellation by averaging channels."""
    a, b = np.asarray(reference, float), np.asarray(trial, float)
    if (
        not a.size
        or a.shape != b.shape
        or factor < 1
        or floor < 0
        or not np.isfinite([factor, floor]).all()
    ):
        raise ValueError("不可比较的验证数据")
    if change not in ("approximation", "hypothesis", "identity"):
        raise ValueError("未知变换")
    valid = np.isfinite(a) & np.isfinite(b) & (a >= 0) & (b >= 0)
    if change == "hypothesis":
        mask = valid & (b < a)
    elif change == "identity":
        mask = valid & (abs(a - b) <= floor)
    else:
        mask = valid & (b <= a * factor + floor)
    return dict(
        change=change,
        eligible=bool(mask.all()),
        counterexample=None if mask.all() else np.argwhere(~mask)[0].tolist(),
        factor=float(factor),
        floor=float(floor),
    )


def _weight(k, j, d):
    return tuple(int(j == i) - k.count(i) for i in range(d))


def chart(terms, scale, permutation=None, time=1):
    """First-order polynomial field. X_i = scale_i x_perm[i], T=time*t.
    Decimal input is interpreted as a rational. Output remains exact until evaluation.
    """
    q = [Fraction(str(s)) for s in scale]
    a = Fraction(str(time))
    d = len(q)
    p = list(range(d)) if permutation is None else list(permutation)
    if not d or sorted(p) != list(range(d)) or any(v <= 0 for v in [a, *q]):
        raise ValueError("需可逆排列及正的尺度和时钟换算")
    inv = [p.index(i) for i in range(d)]
    out = {}
    for k, w in terms.items():
        if len(w) != d or any(i < 0 or i >= d for i in k):
            raise ValueError("向量场维度错误")
        mk = tuple(sorted(inv[i] for i in k))
        row = out.setdefault(mk, [Fraction(0)] * d)
        for j, h in enumerate(p):
            v = Fraction(str(w[h])) * q[j] / a
            for i in mk:
                v /= q[i]
            row[j] += v
    return {k: tuple(row) for k, row in out.items() if any(row)}


def equivalent(source, target, scale, permutation=None, time=1):
    """Exact for rational polynomials on an open set with the specified observable map."""
    return chart(source, scale, permutation, time) == chart(target, [1] * len(scale))


def invariants(terms, d, *, unknown_clock=False):
    """Examples of scale invariants, not a complete classifier."""
    rows = []
    for k, c in terms.items():
        for j, v in enumerate(c):
            if v:
                weight = _weight(k, j, d) + ((-1,) if unknown_clock else ())
                rows.append((list(k), j, weight))
    ratios = []
    products = []
    for i, j in combinations(range(len(rows)), 2):
        u, v = rows[i][2], rows[j][2]
        if u == v:
            ratios.append([i, j])
        if any(u) and all(a + b == 0 for a, b in zip(u, v)):
            products.append([i, j])
    return dict(
        positions=rows,
        invariant_ratios=ratios,
        invariant_products=products,
        unknown_clock=unknown_clock,
    )


def field_contract(keys, w):
    if (
        not enabled("evolution")
        or len(keys) > 36
        or any(k != "product" for k, _ in keys)
    ):
        return None
    coeff = {tuple(p): v for (_, p), v in zip(keys, w)}
    return dict(
        domain="一阶多项式，正对角换算，固定时钟与变量对应",
        observables="状态及向量场",
        scale=invariants(coeff, w.shape[1]),
    )


def supports(design, y, keep, start, scale, fit):
    """Rank on the prefix only. Reserve capacity for a joint removal."""
    trials = []
    for n in (1, 2):
        if n >= len(keep):
            continue
        for removed in combinations(keep, n):
            cols = [j for j in keep if j not in removed]
            try:
                trial = fit(design[:start], y[:start], cols)
            except (ValueError, np.linalg.LinAlgError):
                continue
            err = (design[:start] @ trial - y[:start]) / scale
            trials.append((float(np.mean(err**2)), removed, cols))
    ordered = sorted(trials)
    if len(ordered) <= 6:
        return ordered
    return [r for n in (1, 2) for r in [a for a in ordered if len(a[1]) == n][:3]]


def select_support(design, y, keep, start, scale, fit, errors, baseline, log):
    """Explore alternatives after a rejected step. Keep the original as fallback."""
    tested = {}
    factor = np.sqrt(1 + np.log(start) / start)
    frontier = [keep]
    best = (len(keep), float(np.mean(baseline)), keep)
    while frontier and len(tested) < 24:
        candidates = []
        for current in frontier:
            for _, removed, cols in supports(design, y, current, start, scale, fit):
                key = tuple(cols)
                if key in tested or len(tested) >= 24:
                    continue
                tested[key] = True
                try:
                    loss = errors(cols)
                    verdict = compare(baseline, loss, factor=factor, floor=1e-11)
                except (ValueError, np.linalg.LinAlgError, ArithmeticError) as exc:
                    log.append(dict(eligible=False, support=cols, reason=str(exc)))
                    continue
                log.append(
                    dict(
                        **verdict,
                        support=cols,
                        removed=list(removed),
                        baseline=baseline.tolist(),
                        challenger=loss.tolist(),
                    )
                )
                if verdict["eligible"]:
                    candidates.append((len(cols), float(np.mean(loss)), cols))
        if not candidates:
            break
        best = min(best, min(candidates))
        frontier = [r[-1] for r in sorted(candidates)[:2]]
    return best[-1]


def certificate(model):
    """A replayable path. Rewrites, refits and new hypotheses have distinct warrants."""
    stages = []
    if model.get("transfer", {}).get("used"):
        stages.append(
            dict(
                change="hypothesis",
                operation="instantiate",
                evidence="transfer",
                domain="目标训练前缀，外部验证另计",
            )
        )
    if model.get("normalized"):
        stages.append(
            dict(
                change="identity",
                operation="affine_quadratic",
                evidence="expansion",
                inverse="normalized",
                domain="非零标准差，实数多项式恒等式",
            )
        )
    if model.get("untrimmed"):
        stages.append(
            dict(
                change="approximation",
                operation="restrict_support",
                evidence="ablation",
                inverse="untrimmed",
            )
        )
    if model.get("unconstrained"):
        stages.append(
            dict(
                change="approximation",
                operation="restrict_parameters",
                evidence="constraint_evidence",
                inverse="unconstrained",
            )
        )
    return dict(
        stages=stages,
        parameters=model["parameters"],
        observable="任务适配器的输出列",
        verified=model["verification"]["passed"],
        counterexamples=sum(not t.get("eligible") for t in model.get("ablation", [])),
    )


def reframe(model, scale, permutation=None, time=1):
    """Carry a learned field, its readout slots and its RK time step to a known chart.

    Returns an executable first-order model. The inverse is the unaltered source
    under audit.original. Scope is restricted to the polynomial part of the API.
    """
    from . import canonical, math_graph
    from .math_field import _feature

    if model["order"] != 1 or model["kind"] == "constructed":
        raise ValueError("需一阶可展开向量场")
    keys, w = canonical.signature(model)
    if any(k != "product" for k, _ in keys):
        raise ValueError("仅支持多项式坐标换算")
    d = len(model["names"])
    if len(scale) != d:
        raise ValueError("坐标维度不符")
    p = list(range(d)) if permutation is None else list(permutation)
    src = {tuple(k): row for (_, k), row in zip(keys, w)}
    dst = chart(src, scale, p, time)
    inv = [p.index(j) for j in range(d)]

    def locate(point):
        i, j = point
        k = tuple(sorted(inv[h] for h in keys[i][1]))
        new = [list(dst).index(k), inv[j]]
        return new, float(dst[k][new[1]]) / w[i, j]

    links = []
    for link in model.get("relations", []):
        dep, a = locate(link["dependent"])
        base, b = locate(link["base"])
        links.append(dict(dependent=dep, base=base, ratio=float(link["ratio"] * a / b)))
    names = [model["names"][j] for j in p]
    g = math_graph.build(
        names,
        [f"d({n})/dT" for n in names],
        [_feature(("product", k)) for k in dst],
        list(dst.values()),
        links=links,
    )
    if len(g["bindings"]) != len(links):
        raise ValueError("参数槽未能完整迁移")
    # Check the actual executor independently of the rational coefficient map.
    from .shared_dynamics import _compile

    a = np.asarray(scale, float)
    q = np.vstack([np.zeros(d), np.eye(d), -np.eye(d), np.ones(d)])
    rate = _compile(model)
    physical = q * model["scale"] + model["location"]
    expected = np.array([rate(row) for row in q]) * model["scale"] / model["time_unit"]
    check = math_graph.verify(g, physical[:, p] * a, expected[:, p] * a / float(time))
    if not check["passed"]:
        raise ValueError("坐标变换的浮点重放失败")
    desc = math_graph.describe(g)
    return dict(
        kind="constructed",
        names=names,
        order=1,
        location=[0.0] * d,
        scale=[1.0] * d,
        time_unit=model["time_unit"] * float(time),
        math=dict(**desc, graph=g, verification=check),
        equations=desc["equations"],
        audit=dict(
            original=model,
            change="identity",
            map=dict(permutation=p, scale=list(scale), time=time),
            evidence=check,
            after=desc,
        ),
    )


def transfer_contrast(local, warm, x, y):
    """Re-fit two frozen feature sets on identical prefixes. Never read evaluation labels."""
    from . import residual_basis as rb

    d = x.shape[1]
    start, split, n = local["cuts"]

    def losses(m):
        result = []
        trees = [rb._parse(item["expr"], d) for item in m["recipe"]]
        for left, right in [(start, split), (split, n)]:
            mu, s = rb._normalizer(x[:left])
            design = rb._design(x[:right], trees, mu, s)
            w, b = rb._regress(design[:left], y[:left])
            err = (design[left:] @ w + b - y[left:right]) / rb._normalizer(y[:left])[1]
            result.append(np.sqrt(np.mean(err**2, axis=0)))
        return np.asarray(result)

    a, b = losses(local), losses(warm)
    verdict = compare(a, b, factor=1.01, floor=1e-11)
    verdict["eligible"] &= bool(
        b.mean() < a.mean()
        or (len(warm["recipe"]) < len(local["recipe"]) and b.mean() <= a.mean() + 1e-11)
    )
    return dict(**verdict, local=a.tolist(), imported=b.tolist())


def missing_structure(design, y, w, x):
    """Negative control before tying coefficients of a possibly misspecified response.
    Fit a quadratic residual correction in one block and test it on the other.
    The diagnostic is conditional on the selected features, not an external score.
    """
    if x.shape[1] > 10:
        return None
    from .residual_basis import _normalizer

    mid = len(x) // 2
    results = []
    for train, test in (
        (slice(None, mid), slice(mid, None)),
        (slice(mid, None), slice(None, mid)),
    ):
        center, scale = _normalizer(x[train])
        z = (x - center) / scale
        i, j = np.triu_indices(z.shape[1])
        probe = z[:, i] * z[:, j]
        if len(z[train]) <= design.shape[1] + probe.shape[1] + 1:
            return None
        # Test directions not already present in the proposed span.
        directions = (
            probe
            - design @ np.linalg.lstsq(design[train], probe[train], rcond=1e-10)[0]
        )
        u, s, v = np.linalg.svd(directions[train], full_matrices=False)
        use = s > max(1e-8 * np.linalg.norm(probe[train]), 1e-12)
        if not use.any():
            return None
        residual = y - design @ w
        correction = (
            directions[test] @ (v[use].T / s[use]) @ (u[:, use].T @ residual[train])
        )
        before = np.linalg.norm(residual[test], axis=0)
        after = np.linalg.norm(residual[test] - correction, axis=0)
        floor = 1e-10 * np.linalg.norm(y[test], axis=0)
        strong = (after + floor) * np.sqrt(
            1 + use.sum() * np.log(len(before) + mid) / mid
        ) < before
        results.append(
            dict(before=before.tolist(), after=after.tolist(), gain=strong.tolist())
        )
    if any(a and b for a, b in zip(results[0]["gain"], results[1]["gain"])):
        return results
    return None
