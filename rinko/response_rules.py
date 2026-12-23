"""Induce a reusable feature generator from direct observations of vector functions.

There is deliberately no differentiation of a trajectory here. Only an explicit
callable can authorize counterfactual measurements. All expressions are data.
"""

from itertools import combinations
from time import perf_counter, process_time
import math
import numpy as np

OPS = ("sin", "cos", "tanh", "gaussian", "square", "cube")


def _apply(op, z):
    if op == "sin":
        return np.sin(z)
    if op == "cos":
        return np.cos(z)
    if op == "tanh":
        return np.tanh(z)
    if op == "gaussian":
        return np.exp(-z * z)
    if op == "square":
        return z * z
    if op == "cube":
        return z * z * z
    raise ValueError("未知变换。")


def _base(x):
    return np.column_stack((np.ones(len(x)), x, np.sin(x)))


def _monomial(x, term):
    if not 1 <= len(term) <= 6 or any(i not in (0, 1) for i in term):
        raise ValueError("未知变量或过深的构造。")
    return np.prod(x[:, term], axis=1)


def _feature(x, rule):
    return _apply(
        rule["op"],
        sum(
            c * _monomial(x, t)
            for c, t in zip(rule["weights"], rule["terms"], strict=True)
        ),
    )


def predict(model, x):
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("需要两列有限的输入。")
    a = _base(x)
    if model["rule"]:
        a = np.column_stack((a, _feature(x, model["rule"])))
    return a @ np.asarray(model["coefficients"])


def _rmse(pred, y):
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def _fit(x, y, rule=None):
    a = _base(x)
    if rule:
        a = np.column_stack((a, _feature(x, rule)))
    w = np.linalg.solve(a.T @ a + 1.0e-8 * np.eye(a.shape[1]), a.T @ y)
    return {"rule": rule, "coefficients": w.tolist()}


def _draw(oracle, points, d):
    out = np.asarray([oracle(float(a), float(b)) for a, b in points], float)
    if out.shape != (len(points), d) or not np.isfinite(out).all():
        raise ValueError("干预返回的通道数或数值无效。")
    return out


def _probe(oracle, box, eps, d, rng):
    trials = []
    for _ in range(4):
        p, q = rng.uniform(*box, size=(2, 2))
        points = np.array([p, [p[0], q[1]], [q[0], p[1]], q])
        y = _draw(oracle, points, d)
        delta = y[0] - y[1] - y[2] + y[3]
        margin = 32 * np.finfo(float).eps * max(1.0, float(np.max(abs(y))))
        witness = bool(np.max(abs(delta)) > 4 * eps + margin)
        trials.append(
            dict(
                corners=points.tolist(),
                observed=y.tolist(),
                difference=delta.tolist(),
                margin=margin,
                witness=witness,
            )
        )
        if witness:
            break
    return trials


def _key(op, terms, ws):
    return op, tuple(tuple(t) for t in terms), tuple(float(round(v, 10)) for v in ws)


def _batch(x, y, u, v, keys):
    # Project each column away from the same ridge baseline once, so all
    # output heads share the same feature but optimize their own coefficients.
    if not keys:
        return []
    points = np.vstack((x, u))
    atoms = {term: _monomial(points, term) for _, terms, _ in keys for term in terms}
    z = np.stack(
        [
            _apply(op, sum(a * atoms[t] for a, t in zip(ws, terms)))
            for op, terms, ws in keys
        ],
        axis=1,
    )
    a, b = _base(x), _base(u)
    h = z[: len(x)]
    inv = np.linalg.solve(a.T @ a + 1.0e-8 * np.eye(a.shape[1]), a.T)
    center = inv @ h
    residual = h - a @ center
    w = inv @ y
    denom = (residual**2).sum(0) + 1.0e-8 * (1 + (center**2).sum(0))
    beta = residual.T @ y / denom[:, None]
    delta = (b @ w - v)[:, None, :] + (z[len(x) :] - b @ center)[:, :, None] * beta[
        None, :, :
    ]
    scores = np.sqrt(np.mean(delta**2, axis=(0, 2)))
    return sorted((float(s), k) for s, k in zip(scores, keys) if np.isfinite(s))


def _rule(key):
    op, terms, w = key
    return dict(op=op, terms=[list(t) for t in terms], weights=list(w))


def _rewrite(parents):
    """Mutate the grammar itself. Multiply a child slot by any input, then
    factor, contract or pair slots. No list of nonlinear inner expressions."""
    products = set()
    for _, (_, terms, _) in parents:
        for t in terms:
            for j in range(2):
                products.add(tuple(sorted((*t, j))))
    return [(t,) for t in sorted(products)] + list(combinations(sorted(products), 2))


def _instantiate(entries):
    """Reapply an induced substitution to fresh input slots, including compound
    children. The emitted expression can differ from all stored programs."""
    for r in reversed(entries):
        slots = r["terms"]
        for inputs in (((0,), (1,)), ((1,), (0,)), ((0, 1), (1,)), ((0,), (0, 1))):
            shape = tuple(
                tuple(sorted(i for j in slot for i in inputs[j])) for slot in slots
            )
            if any(len(t) > 6 for t in shape):
                continue
            for op in OPS:
                yield _key(op, shape, r["weights"])


def _generate(shapes, radii, ops=OPS):
    for r in radii:
        for op in ops:
            for shape in shapes:
                for sign in (1, -1) if len(shape) == 2 else (1,):
                    yield _key(op, shape, (r, sign * r)[: len(shape)])


def _refine(best, step):
    for _, (op, shape, ws) in best:
        for j in range(len(ws)):
            for direction in (-1, 1):
                values = list(ws)
                values[j] += step * direction
                if values[0] > 0 and all(0 < abs(q) <= 32 for q in values):
                    yield _key(op, shape, values)


def evolve(
    x,
    y,
    *,
    oracle=None,
    epsilon=None,
    bounds=None,
    budget=384,
    memory=(),
    policy="adaptive",
    query_cost=0.0005,
    fit_cost=0.00001,
):
    """Normalized costs price a measurement and a candidate in units of
    the baseline RMSE. These are explicit decision weights, not wall time."""
    start = perf_counter()
    cpu = process_time()
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (
        x.ndim != 2
        or x.shape[1] != 2
        or y.ndim != 2
        or not 1 <= y.shape[1] <= 32
        or len(x) != len(y)
        or len(x) < 20
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("需至少 20 行、两个输入和 1 至 32 列有限响应。")
    if (
        policy not in ("base", "always", "fixed", "adaptive")
        or not isinstance(budget, int)
        or not 0 <= budget <= 8192
    ):
        raise ValueError("策略或候选预算无效。")
    if any(not math.isfinite(v) or v < 0 for v in (fit_cost, query_cost)):
        raise ValueError("成本必须为非负有限数。")
    k = len(x) // 6
    train = x[: -2 * k]
    targets = y[: -2 * k]
    tune = x[-2 * k : -k]
    labels = y[-2 * k : -k]
    frozen = _fit(train, targets)
    err = _rmse(predict(frozen, tune), labels)
    result = dict(
        frozen,
        baseline=frozen,
        linearizations=0,
        policy=policy,
        decision="baseline",
        trace=[],
        probes=[],
        diagnosis="unobserved",
        validation=dict(baseline=err),
        queries=0,
        attempts=0,
        reused=False,
        noise_bound=epsilon,
        grammar="linear slots; unary transforms; variable substitution, multiplication, contraction, pairing and coefficient mutation",
    )
    rng = np.random.default_rng(113019)
    receipt = []

    def finish(reason):
        result["decision"] = reason
        result["cost"] = dict(
            queries=result["queries"],
            candidates=result["attempts"],
            linearizations=result["linearizations"],
            elapsed_ms=(perf_counter() - start) * 1000,
            cpu_ms=(process_time() - cpu) * 1000,
            decision_weight=fit_cost * result["attempts"]
            + query_cost * result["queries"],
        )
        result["experiments"] = receipt
        return result

    result["domain"] = dict(
        train_min=train.min(0).tolist(),
        train_max=train.max(0).tolist(),
        intervention_bounds=np.asarray(bounds, float).tolist()
        if oracle is not None
        else None,
    )
    if policy == "base":
        return finish("baseline")
    if epsilon is not None and (not np.isfinite(epsilon) or epsilon < 0):
        raise ValueError("误差界无效。")
    if oracle is not None:
        box = np.asarray(bounds, float).T
        if (
            box.shape != (2, 2)
            or np.any(box[0] >= box[1])
            or not np.isfinite(box).all()
        ):
            raise ValueError("主动测量需要给出两组有效干预范围。")
        if epsilon is not None:
            result["probes"] = _probe(oracle, box, epsilon, y.shape[1], rng)
            result["queries"] = 4 * len(result["probes"])
            result["diagnosis"] = (
                "additive_refuted"
                if result["probes"][-1]["witness"]
                else "inconclusive"
            )
    if (
        result["diagnosis"] != "additive_refuted"
        and policy != "always"
        and epsilon is not None
        and err <= 2 * epsilon
    ):
        return finish("no_evidence")
    if not budget:
        return finish("budget_exhausted")
    if oracle is not None:
        # Challenge the baseline with independent inputs within the allowed domain.
        points = rng.uniform(*box, size=(16, 2))
        response = _draw(oracle, points, y.shape[1])
        result["queries"] += len(points)
        receipt.append(dict(role="development", x=points.tolist(), y=response.tolist()))
        tune = np.vstack((tune, points))
        labels = np.vstack((labels, response))
    base = _rmse(predict(frozen, tune), labels)
    result["validation"]["development_base"] = base
    seen = set()
    ranked = []

    def run(stage, keys, limit):
        nonlocal ranked
        fresh = []
        for key in keys:
            if len(seen) >= budget or len(fresh) >= limit:
                break
            if key in seen:
                continue
            seen.add(key)
            fresh.append(key)
        if not fresh:
            return
        rows = _batch(train, targets, tune, labels, fresh)
        ranked = sorted(ranked + rows)[:12]
        result["attempts"] = len(seen)
        result["trace"].append(
            dict(
                stage=stage,
                count=len(fresh),
                best=ranked[0][0],
                rule=_rule(ranked[0][1]),
            )
        )

    stop = max((epsilon or 0.0) * 1.5, base * 0.001, 1.0e-10)
    old = []
    minted = set()
    if policy == "adaptive":
        for r in list(memory)[-12:]:
            old.append(_key(r["op"], r["terms"], r["weights"]))
        if old:
            run("transfer", old, 12)
            if ranked[0][0] > stop:
                minted = set(list(_instantiate(list(memory)[-4:]))[:24]) - set(old)
                run("instantiate", sorted(minted), 24)
    affine = ((0,), (1,))
    if policy in ("fixed", "always"):
        # Nonadaptive dictionary with the same maximum number of fits.
        run("fixed", _generate([affine], np.geomspace(0.2, 10, 8)), budget // 4)
        fixed = [(i / 8, j / 8) for i in range(1, 13) for j in range(-16, 17) if j]
        rng.shuffle(fixed)
        run("fixed", (_key(op, affine, w) for w in fixed for op in OPS), budget)
    else:
        if not ranked or ranked[0][0] > stop:
            run(
                "seed",
                _generate([affine], [1.0, 0.5, 2.0, 4.0, 0.25, 8.0]),
                min(72, max(1, budget // 4)),
            )
        from .concepts import edits

        dev_x = np.vstack((train, tune))
        dev_y = np.vstack((targets, labels))
        if ranked and ranked[0][0] > stop and len(seen) + 24 <= budget:
            # Refine diverse simple parents before products can displace them.
            # The original affine slots suffice for a local parameter update.
            shortlist = [row for row in ranked if row[1][1] == affine]
            if shortlist:
                parents = shortlist[:8]
                result["linearizations"] += len(parents)
                run("profile_seed", edits(dev_x, dev_y, parents, False), 16)
        if ranked and ranked[0][0] > stop:
            shapes = _rewrite(ranked)
            run(
                "rewrite",
                _generate(shapes, [1.0, 2.0, 0.5, 4.0, 0.25, 8.0]),
                min(168, budget // 2),
            )
        # Prefer a simpler explanation at the measured noise floor. A failed
        # coefficient update opens a new slot instead of enlarging the grid.
        grow = False
        for _ in range(10):
            if not ranked or ranked[0][0] <= stop or len(seen) >= budget:
                break
            before = ranked[0][0]
            # Preserve distinct operator/slot families in the beam.
            parents = []
            families = set()
            for item in ranked:
                family = item[1][:2]
                if family not in families:
                    families.add(family)
                    parents.append(item)
                if len(parents) >= 4:
                    break
            result["linearizations"] += len(parents)
            run("grow" if grow else "profile", edits(dev_x, dev_y, parents, grow), 8)
            stalled = ranked[0][0] >= before * 0.995
            if grow and stalled:
                break
            grow = stalled
        step = 1.0
        while ranked and ranked[0][0] > stop and len(seen) < budget:
            prev = len(seen)
            before = ranked[0][0]
            run("refine", _refine(ranked[:4], step), 16)
            if len(seen) == prev or ranked[0][0] >= before * 0.995:
                step /= 2
            if step < 0.001:
                break
    if not ranked:
        return finish("budget_exhausted")
    val, key = ranked[0]
    rule = _rule(key)
    result["proposal"] = rule
    result["reused"] = key in old
    result["generated_by_memory"] = key in minted
    result["validation"]["development_candidate"] = val
    if val >= 0.95 * base:
        return finish("budget_exhausted" if len(seen) == budget else "rejected")
    alt = _fit(train, targets, rule)
    # Lock the candidate. The last split may veto but cannot choose another.
    checks = [("reserved", x[-k:], y[-k:])]
    if policy == "adaptive":
        from .concepts import challenge

        domain = box if oracle is not None else (train.min(0), train.max(0))
        pool = rng.uniform(*domain, size=(120, 2))
        disagreement, result["challenge"] = challenge(
            train, targets, ranked, frozen, pool[12:]
        )
    elif oracle is not None:
        pool = rng.uniform(*box, size=(120, 2))
        disagreement = np.linalg.norm(
            predict(alt, pool[12:]) - predict(frozen, pool[12:]), axis=1
        )
    if oracle is not None:
        test = np.vstack((pool[:12], pool[12:][np.argsort(-disagreement)[:8]]))
        truth = _draw(oracle, test, y.shape[1])
        result["queries"] += len(test)
        receipt.append(dict(role="veto", x=test.tolist(), y=truth.tolist()))
        checks.extend(
            [("fresh", test[:12], truth[:12]), ("disagreement", test[12:], truth[12:])]
        )
    penalty = (
        0.05
        + fit_cost * len(seen)
        + query_cost * result["queries"]
        + 0.003 * sum(map(len, key[1]))
    )
    vetoes = []
    for label, u, v in checks:
        loss = _rmse(predict(alt, u), v)
        prior = _rmse(predict(frozen, u), v)
        result["validation"][label] = dict(baseline=prior, candidate=loss)
        if policy == "adaptive":
            # Check the tail only after freezing. No retry with a runner-up.
            def tail(m):
                errors = np.sqrt(np.mean((predict(m, u) - v) ** 2, axis=1))
                return float(np.mean(np.sort(errors)[-max(1, len(errors) // 4) :]))

            old_tail, new_tail = tail(frozen), tail(alt)
            result["validation"][label].update(
                tail_baseline=old_tail, tail_candidate=new_tail
            )
            if new_tail > 1.1 * old_tail + 2 * (epsilon or 0.0):
                vetoes.append(label + "_tail")
        if policy != "always" and (
            loss >= prior * (1 - penalty) or not np.isfinite(loss)
        ):
            vetoes.append(label)
    if vetoes:
        result["vetoes"] = vetoes
        return finish("rolled_back")
    result.update(alt)
    result["baseline_coefficients"] = frozen["coefficients"]
    result["generator"] = dict(
        slots=rule["terms"],
        op=rule["op"],
        coefficients="free",
        parent="seed" if key[1] == affine else "mutation",
    )
    return finish("accepted")
