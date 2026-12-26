"""Original-unit vector fields. No symbolic cancellation threshold is used."""

from itertools import product
from math import fsum
import numpy as np

from . import modal


def weights(model):
    s = model["object"]
    return np.array(model["remainder"], float) + np.outer(
        s["coefficients"], s["loadings"]
    )


def signature(model):
    """Return feature definitions and the coefficient matrix in physical units."""
    w = weights(model)
    d = len(model["names"])
    tau = model["time_unit"]
    loc = model["location"]
    scale = model["scale"]
    row = np.asarray(scale) / tau ** model["order"]
    coeff = {}

    def add(term, v):
        coeff.setdefault(term, []).append(v)

    for k, seq in enumerate(model["basis"]):
        if not np.any(w[k]):
            continue
        kind = model["kind"]
        if kind == "modal":
            if k == len(w) - 1:
                op = model["ridge"]["op"]
                direction = tuple(model["ridge"]["weights"])
                if op in ("identity", "square", "cube"):
                    for combo in product(
                        np.flatnonzero(direction).tolist(),
                        repeat={"identity": 1, "square": 2, "cube": 3}[op],
                    ):
                        add(
                            ("product", tuple(sorted(combo))),
                            w[k] * np.prod([direction[i] for i in combo]),
                        )
                else:
                    add((op, direction), w[k])
                continue
            op = model["local_ops"][k] if k < d else "identity"
            if op in ("identity", "square", "cube"):
                add(
                    ("product", (k,) * {"identity": 1, "square": 2, "cube": 3}[op]),
                    w[k],
                )
            else:
                add((op, tuple(float(i == k) for i in range(d))), w[k])
            continue
        if kind == "weak" and model["operators"][k] != "product":
            if any(loc) or any(sd != 1 for sd in scale):
                raise ValueError("三角基底需要显式原始坐标。")
            add(
                (model["operators"][k], tuple(float(i == seq[0]) for i in range(d))),
                w[k] * row,
            )
            continue
        # Affine position and linear velocity substitutions, with multiplicity.
        factors = [
            [(j, 1 / scale[j]), (None, -loc[j] / scale[j])]
            if j < d
            else [(j, tau / scale[j - d])]
            for j in seq
        ]
        for choice in product(*factors):
            key = tuple(sorted(i for i, _ in choice if i is not None))
            a = 1.0
            for _, b in choice:
                a *= b
            if a:
                add(("product", key), w[k] * row * a)
    keys = sorted(coeff)
    mat = np.asarray([[fsum(c) for c in zip(*coeff[key])] for key in keys]).reshape(
        -1, d
    )
    return keys, mat


def features(keyset, state):
    x = np.atleast_2d(state)
    columns = []
    for op, t in keyset:
        if op == "product":
            columns.append(np.prod(x[:, t], axis=1))
        else:
            columns.append(modal.OPS[op](x[:, : len(t)] @ t))
    return np.column_stack(columns) if columns else np.empty((len(x), 0))


def label(key, names):
    op, seq = key
    if op == "product":
        variables = list(names) + [f"d({name})/dt" for name in names]
        return "*".join(variables[i] for i in seq)
    arg = "".join(
        (("+" if c > 0 else "-") if abs(c) == 1 else f"{c:+.17g}*") + n
        for c, n in zip(seq, names)
        if c
    ).lstrip("+")
    return f"exp(-({arg})^2)" if op == "gaussian" else f"{op}({arg})"


def complexity(model):
    # Count effective coefficients, not redundant SVD loadings. For rank-one
    # forcing only one scale is identifiable between the two factors.
    keys, w = signature(model)
    return counts(keys, w, model)


def counts(keys, w, model, ties=0):
    k = int(np.count_nonzero(w))
    width = np.count_nonzero(w, axis=1)
    cost = sum(
        max(0, len(term) - 1) if op == "product" else 1 + int(np.count_nonzero(term))
        for (op, term), n in zip(keys, width)
        if n
    )
    free = k - int(ties)
    if model["kind"] == "shared":
        full = int(np.count_nonzero(width))
        free = min(free, max(0, full - 1) + 2 * len(model["names"]) - 1)
    if model["kind"] == "modal":
        free += int(np.count_nonzero(model["ridge"]["weights"]))
    return dict(
        terms=k,
        parameters=free,
        cost=int(cost + k + 2 * free),
        basis_terms=int(np.count_nonzero(width)),
    )


def describe(model, ties=0):
    names = model["names"]
    keys, w = signature(model)
    labels = [label(k, names) for k in keys]
    expr = {}
    for j, n in enumerate(names):
        lhs = f"d({n})/dt" if model["order"] == 1 else f"d²({n})/dt²"
        expr[lhs] = (
            "".join(
                f"{a:+.17g}" + ("*" + label_text if label_text else "")
                for a, label_text in zip(w[:, j], labels)
                if a
            ).lstrip("+")
            or "0"
        )
    shared = [
        dict(expression=label_text, outputs=[names[j] for j in np.flatnonzero(row)])
        for label_text, row in zip(labels, w)
        if label_text and np.count_nonzero(row) > 1
    ]
    return dict(
        **counts(keys, w, model, ties),
        equations=expr,
        shared=shared,
        coefficients=w.tolist(),
        features=labels,
        order=model["order"],
        kind=model["kind"],
        normalized_nonzero=int(np.count_nonzero(weights(model))),
        split_nonzero=int(
            np.count_nonzero(model["remainder"])
            + np.count_nonzero(model["object"]["loadings"])
            + np.count_nonzero(model["object"]["coefficients"])
        ),
    )


def equivalence(model, t, x):
    """Evaluate the rendered coefficients and original executable on observed and off-path states."""
    from .shared_dynamics import _compile

    keys, w = signature(model)
    d = x.shape[1]
    loc, scale, unit = (
        np.array(model["location"]),
        np.array(model["scale"]),
        model["time_unit"],
    )
    order = model["order"]
    y = x
    if order == 2:
        y = np.column_stack((x, np.gradient(x, t, axis=0)))
    q = y[np.linspace(0, len(y) - 1, min(len(y), 24), dtype=int)]
    q = np.vstack((q, q + 0.013 * np.std(y, axis=0)))
    comp = _compile(model)
    z = (q[:, :d] - loc) / scale
    if order == 2:
        z = np.column_stack((z, q[:, d:] * unit / scale))
    original = np.asarray([comp(s)[-d:] for s in z]) * scale / unit**order
    rebuilt = features(keys, q) @ w
    error = abs(original - rebuilt)
    relative = float(np.max(error / np.maximum(1, np.abs(original))))
    return dict(
        checked=len(q),
        max_abs=float(error.max()),
        scaled_error=relative,
        passed=relative <= 1e-8,
        scope="原坐标向量场与执行器数值核对，不代表物理验证",
    )


def prefer(rows):
    """Choose lower description cost only within a narrow prediction band."""
    from .kernel import decide, ticket

    cards = [
        ticket(
            str(i),
            [r["rmse"]],
            r["complexity"]["parameters"],
            "field",
            work=r["complexity"]["cost"],
        )
        for i, r in enumerate(rows)
    ]
    return rows[int(decide(cards, band=0.01)["selected"])]
