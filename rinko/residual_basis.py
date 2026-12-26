"""Training-only shared basis induction with auditable, transferable expression trees.

The primitives and search budget are fixed here. Training chooses the subexpressions
and depth, and recomputes all normalization and coefficients on each task.
"""

import numpy as np

_UNARY = {"sin": np.sin, "cos": np.cos, "tanh": np.tanh, "square": np.square}
_BINARY = {"mul": np.multiply, "add": np.add, "sub": np.subtract}
_ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError)


def _matrix(a):
    a = np.asarray(a, float)
    if a.ndim != 2 or not a.size or not np.all(np.isfinite(a)):
        raise ValueError("需要非空有限二维观测")
    return a


def _parse(expr, d, level=0):
    if level > 6 or not isinstance(expr, (tuple, list)) or not expr:
        raise ValueError("构造树无效或过深")
    op, *args = expr
    if isinstance(op, str):
        if (
            op in ("raw", "z")
            and len(args) == 1
            and type(args[0]) is int
            and 0 <= args[0] < d
        ):
            return (op, args[0])
        if (op in _UNARY and len(args) == 1) or (op in _BINARY and len(args) == 2):
            return (op, *(_parse(a, d, level + 1) for a in args))
    raise ValueError("未知操作、维度或参数个数")


def _tree_size(expr):
    return 1 + sum(_tree_size(a) for a in expr[1:] if isinstance(a, tuple))


def _column(expr, x, z):
    op, *args = expr
    if op == "z":
        return z[:, args[0]]
    if op == "raw":
        return x[:, args[0]]
    return (_UNARY.get(op) or _BINARY[op])(*(_column(a, x, z) for a in args))


def _normalizer(x):
    scale = x.std(0)
    return x.mean(0), np.where(scale > 0, scale, 1.0)


def _design(x, trees, center, scale):
    z = (x - center) / scale
    return np.column_stack([z] + [_column(e, x, z) for e in trees])


def _regress(a, y):
    m, s = _normalizer(a)
    w = np.linalg.lstsq((a - m) / s, y - y.mean(0), rcond=1e-9)[0] / s[:, None]
    return w, y.mean(0) - m @ w


def _loss(a, y, cuts, scale):
    scores = []
    for start, end in zip(cuts, cuts[1:]):
        w, b = _regress(a[:start], y[:start])
        err = (a[start:end] @ w + b - y[start:end]) / scale
        scores.append(float(np.mean(err**2)))
    return scores


def _proposals(indices, trees, prior):
    yield from prior
    raw = [("raw", i) for i in indices]
    z = [("z", i) for i in indices]
    for arg in raw + z + trees:
        for op in _UNARY:
            yield (op, arg)
    # Coordinates with no linear novelty become useful inside nonlinear maps.
    for args in [raw, z]:
        for j, u in enumerate(args):
            for v in args[:j]:
                for op in _BINARY:
                    inner = (op, v, u)
                    if op == "mul":
                        yield inner
                    for f in _UNARY:
                        yield (f, inner)
    for j, expr in enumerate(trees):
        for v in z + trees[:j]:
            yield ("mul", v, expr)
            yield ("square", ("sub", v, expr))


def _screen(x, z, design, residual, proposals):
    # Orthogonal projection removes directions already in the current span.
    columns = []
    valid = []
    for e in proposals:
        if _tree_size(e) > 24:
            continue
        try:
            with np.errstate(over="raise", invalid="raise"):
                a = _column(e, x, z)
                norm = np.linalg.norm(a)
                if norm > 0 and np.isfinite(norm):
                    columns.append(a / norm)
                    valid.append(e)
        except ArithmeticError:
            continue
    if not columns:
        return []
    candidates = np.column_stack(columns)
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    q = u[:, s > s[0] * 1e-9]
    novelty = candidates - q @ (q.T @ candidates)
    norm = np.linalg.norm(novelty, axis=0)
    gains = np.sum((novelty.T @ residual) ** 2, axis=1) / np.maximum(norm, 1e-9) ** 2
    return [
        (valid[i], float(gains[i]))
        for i in np.argsort(-gains, kind="stable")
        if norm[i] > 1e-8
    ]


def _prior(prior, d):
    accepted = []
    for item in prior:
        if not isinstance(item, dict) or item.get("dim") != d:
            return [], "dimension_conflict"
        try:
            accepted.append(_parse(item.get("expr"), d))
        except ValueError:
            return [], "invalid_recipe"
        if len(accepted) > 16:
            return [], "prior_budget_exceeded"
    return accepted, "offered" if accepted else "none"


def _json_tree(expr):
    return [_json_tree(t) if isinstance(t, tuple) else t for t in expr]


def fit(x, y, *, budget=6, prior=()):
    x, y = _matrix(x), _matrix(y)
    if len(x) != len(y):
        raise ValueError("输入和输出行数不一致")
    if type(budget) is not int or not 0 <= budget <= 16:
        raise ValueError("构造预算应为 0 至 16 的整数")
    n, d = x.shape
    seeds, status = _prior(prior, d)
    trees = []
    evidence = []
    trials = 0
    cuts = [3 * n // 5, 4 * n // 5, n]
    cut = cuts[0]
    stop = "budget"
    if n < 12 or cut <= d + 2:
        stop = "insufficient_rows"
    else:
        center, scale = _normalizer(x[:cut])
        z = (x - center) / scale
        _, ys = _normalizer(y[:cut])
        best = _loss(z, y, cuts, ys)
        sample = np.linspace(0, cut - 1, min(cut, 512), dtype=int)
        for _ in range(budget):
            a = _design(x, trees, center, scale)
            if cut <= a.shape[1] + 2:
                stop = "rank_budget"
                break
            w, b = _regress(a[:cut], y[:cut])
            residual = ((y[:cut] - (a[:cut] @ w + b)) / ys)[sample]
            if np.mean(residual**2) < 1e-20:
                stop = "resolved"
                break
            importance = np.linalg.norm(
                z[sample].T @ residual, axis=1
            ) + np.linalg.norm((z[sample] ** 2).T @ residual, axis=1)
            indices = sorted(np.argsort(-importance, kind="stable")[:8].tolist())
            proposals = list(
                dict.fromkeys(
                    e for e in _proposals(indices, trees, seeds) if e not in trees
                )
            )
            trials += len(proposals)
            ranked = _screen(
                x[sample],
                z[sample],
                np.column_stack((np.ones(len(sample)), a[sample])),
                residual,
                proposals,
            )
            # Priors compete on fresh data, even if a short screening sample missed them.
            shortlist = ranked[:8] + [(e, g) for e, g in ranked[8:] if e in seeds]
            row = dict(
                before=best,
                generated=len(proposals),
                independent=len(ranked),
                trials=[],
                accepted=None,
            )
            evidence.append(row)
            winner = None
            for tree, gain in shortlist:
                entry = dict(expr=_json_tree(tree), gain=gain, prior=tree in seeds)
                row["trials"].append(entry)
                try:
                    _parse(tree, d)
                    with np.errstate(invalid="raise", divide="raise", over="raise"):
                        scores = _loss(
                            np.column_stack((a, _column(tree, x, z))), y, cuts, ys
                        )
                    # Require improved aggregate transfer without a severe block regression.
                    penalty = np.log1p(len(proposals)) / cut
                    metric = np.mean(scores) * (1 + penalty * _tree_size(tree) / 4)
                    eligible = bool(
                        metric < np.mean(best) and max(scores) <= max(best) * 1.02
                    )
                    entry.update(validation=scores, eligible=eligible)
                    if eligible and (winner is None or metric < winner[0]):
                        winner = (metric, tree, scores)
                except _ERRORS as exc:
                    entry.update(eligible=False, reason=str(exc))
            if winner is None:
                stop = "no_validation_gain" if shortlist else "no_new_direction"
                break
            _, chosen, best = winner
            trees.append(chosen)
            row["accepted"] = _json_tree(chosen)
    offset, scale = _normalizer(x)
    design = _design(x, trees, offset, scale)
    w, b = _regress(design, y)
    return dict(
        kind="residual_basis",
        input_dim=d,
        output_dim=y.shape[1],
        fitted_rows=n,
        parameters=int(w.size + b.size),
        offset=offset.tolist(),
        scale=scale.tolist(),
        weights=w.tolist(),
        bias=b.tolist(),
        recipe=[dict(dim=d, expr=_json_tree(t)) for t in trees],
        prior_status=status,
        prior_reused=sum(t in seeds for t in trees),
        evidence=evidence,
        cuts=cuts,
        stop=stop,
        budget=budget,
        generated=trials,
        scope="训练行内两段滚动选模，最后用全部训练行重估。需外部检验。",
    )


def predict(model, x):
    x = _matrix(x)
    if x.shape[1] != model["input_dim"]:
        raise ValueError("输入维度与模型不符")
    trees, status = _prior(model["recipe"], x.shape[1])
    if status not in ("none", "offered"):
        raise ValueError(status)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        a = _design(x, trees, np.asarray(model["offset"]), np.asarray(model["scale"]))
        out = a @ model["weights"] + model["bias"]
    if out.shape != (len(x), model["output_dim"]) or not np.all(np.isfinite(out)):
        raise ValueError("输出形状错误或非有限")
    return out


def render(model, names):
    d = model["input_dim"]
    if len(names) != d:
        raise ValueError("变量名与输入维度不符")

    def text(expr):
        op, *args = expr
        if op == "raw":
            return str(names[args[0]])
        if op == "z":
            i = args[0]
            return f"(({names[i]}{-model['offset'][i]:+.17g})/{model['scale'][i]:.17g})"
        if op in _BINARY:
            mark = {"mul": "*", "sub": "-", "add": "+"}[op]
            return "(" + text(args[0]) + mark + text(args[1]) + ")"
        if op == "square":
            return f"({text(args[0])})^2"
        return f"{op}({text(args[0])})"

    labels = [text(("z", i)) for i in range(d)] + [
        text(_parse(q["expr"], d)) for q in model["recipe"]
    ]
    return [
        f"{b:.17g}"
        + "".join(f"{w:+.17g}*{label}" for w, label in zip(row, labels) if w)
        for b, row in zip(model["bias"], np.asarray(model["weights"]).T)
    ]
