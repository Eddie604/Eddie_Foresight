"""Typed scalar expression DAG with linear readout and shared parameter slots.

A method adapter owns the clock, initial data and validation. Graphs only see
numeric input rows. No generated source or display text is interpreted.
"""

from collections import Counter
from math import fsum, pi
import numpy as np

from .records import fingerprint

_UNARY = {
    "sin": np.sin,
    "cos": np.cos,
    "tanh": np.tanh,
    "sqrt": np.sqrt,
    "log": np.log,
    "exp": np.exp,
    "abs": np.abs,
    "sqrt_pos": lambda v: np.sqrt(np.maximum(v, 0)),
    "gaussian": lambda v: np.exp(-(v**2)),
}
_BINARY = {"mul": np.multiply, "add": np.add, "sub": np.subtract, "div": np.divide}


def var(i):
    return ("input", int(i))


def const(c):
    return ("const", float(c))


def product(args):
    args = list(args)
    if not args:
        return const(1)
    tree = args[0]
    for child in args[1:]:
        tree = ("mul", tree, child)
    return tree


def canonical(tree, depth=0):
    if depth > 32:
        raise ValueError("表达式深度超限")
    op, *args = tree
    if op == "input" and len(args) == 1 and type(args[0]) is int:
        return var(args[0])
    if op == "const" and len(args) == 1 and np.isfinite(args[0]):
        return const(args[0])
    children = [canonical(a, depth + 1) for a in args]
    if op in ("sq", "square") and len(children) == 1:
        op = "mul"
        children *= 2
    if op == "mul" and len(children) == 2:

        def factors(arg):
            if arg[0] == "mul":
                yield from factors(arg[1])
                yield from factors(arg[2])
            else:
                yield arg

        return product(sorted(t for child in children for t in factors(child)))
    if op == "add":
        children.sort()
    if (op in _UNARY and len(children) == 1) or (op in _BINARY and len(children) == 2):
        return (op, *children)
    raise ValueError("未定义的数学节点")


def build(inputs, outputs, trees, weights, *, links=(), transform="linear", extra=0):
    w = np.asarray(weights, float)
    if (
        w.shape != (len(trees), len(outputs))
        or not np.isfinite(w).all()
        or transform not in ("linear", "exp")
    ):
        raise ValueError("表达式矩阵不匹配")
    grouped = {}
    canonical_trees = [canonical(t) for t in trees]
    for i, t in enumerate(canonical_trees):
        grouped.setdefault(t, []).append(i)
    keys = list(grouped)
    c = np.array(
        [[fsum(w[grouped[t], j]) for j in range(len(outputs))] for t in keys]
    ).reshape(len(keys), len(outputs))
    nodes = []
    ids = {}

    def intern(t):
        if t in ids:
            return ids[t]
        op, *args = t
        if op == "input" and not 0 <= args[0] < len(inputs):
            raise ValueError("无效的输入位置")
        item = [op, *args] if op in ("input", "const") else [op, *map(intern, args)]
        ids[t] = len(nodes)
        nodes.append(item)
        return ids[t]

    # Retain inactive domain checks, e.g. x/x - x/x remains undefined at 0.
    roots = [intern(t) for t in keys]
    parents = {}
    bindings = []
    for row in links:
        if row.get("status", "候选") != "候选":
            continue

        def remap(pos):
            i, j = pos
            return (keys.index(canonical_trees[i]), j)

        a = remap(row["dependent"])
        b = remap(row["base"])
        ratio = float(row["ratio"])
        if a == b or a in parents or b in parents or not c[a] or not c[b]:
            continue
        if not np.isclose(c[a], ratio * c[b], rtol=5e-14, atol=0):
            continue
        parents[a] = (b, ratio)
        bindings.append(dict(dependent=list(a), base=list(b), ratio=ratio))
    slots = {}
    terms = []
    for pos in np.argwhere(c):
        point = tuple(map(int, pos))
        ref, factor = parents.get(point, (point, 1.0))
        slot = slots.setdefault(ref, len(slots))
        terms.append([*point, slot, factor])
    graph = dict(
        version=1,
        inputs=list(inputs),
        outputs=list(outputs),
        nodes=nodes,
        roots=roots,
        values=[float(c[p]) for p in slots],
        readout=terms,
        bindings=bindings,
        transform=transform,
        extra_parameters=int(extra),
        source_terms=int(np.count_nonzero(w)),
        merged_rows=len(trees) - len(keys),
        cancelled=int(np.count_nonzero(w)) - len(terms),
    )
    return graph


def matrix(g):
    result = np.zeros((len(g["roots"]), len(g["outputs"])))
    for i, j, slot, ratio in g["readout"]:
        result[i, j] = g["values"][slot] * ratio
    return result


def evaluate(g, x):
    x = np.atleast_2d(np.asarray(x, float))
    if x.shape[1] != len(g["inputs"]) or not np.isfinite(x).all():
        raise ValueError("输入维度或数值无效")
    values = []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for op, *args in g["nodes"]:
            if op == "input":
                v = x[:, args[0]]
            elif op == "const":
                v = np.full(len(x), args[0])
            elif op in _UNARY:
                v = _UNARY[op](values[args[0]])
            else:
                v = _BINARY[op](values[args[0]], values[args[1]])
            values.append(v)
        y = np.zeros((len(x), len(g["outputs"])))
        for i, j, slot, r in g["readout"]:
            y[:, j] += values[g["roots"][i]] * (g["values"][slot] * r)
        if g["transform"] == "exp":
            y = np.exp(y)
    if not np.isfinite(y).all():
        raise ArithmeticError("表达式非有限")
    return y


def describe(g):
    used = Counter(g["roots"][i] for i, *_ in g["readout"])
    for op, *args in g["nodes"]:
        if op not in ("input", "const"):
            used.update(args)
    defs = {}
    labels = []

    def define(prefix, value):
        j = len(defs) + 1
        while f"{prefix}{j}" in g["inputs"] + g["outputs"] or f"{prefix}{j}" in defs:
            j += 1
        name = f"{prefix}{j}"
        defs[name] = value
        return name

    for i, (op, *args) in enumerate(g["nodes"]):
        if op == "input":
            name = g["inputs"][args[0]]
        elif op == "const":
            name = f"{args[0]:.17g}"
        else:
            a = labels[args[0]]
            if op in _BINARY:
                sign = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[op]
                name = f"({a}{sign}{labels[args[1]]})"
            elif op == "gaussian":
                name = f"exp(-({a})²)"
            elif op == "sqrt_pos":
                name = f"sqrt(max(0,{a}))"
            else:
                name = f"{op}({a})"
            if used[i] > 1:
                name = define("u", name)
        labels.append(name)
    labels = [labels[i] for i in g["roots"]]
    counts = Counter(slot for _, _, slot, _ in g["readout"])
    aliases = {
        s: define("p", f"{g['values'][s]:.17g}") for s in counts if counts[s] > 1
    }
    equations = {}
    for j, key in enumerate(g["outputs"]):
        terms = []
        for i, k, s, r in g["readout"]:
            if k != j:
                continue
            if s in aliases:
                text = ({1: "+", -1: "-"}.get(r, f"{r:+.17g}*")) + aliases[s]
            else:
                text = f"{g['values'][s] * r:+.17g}"
            terms.append(text + ("*" + labels[i] if labels[i] != "1" else ""))
        rhs = "".join(terms).lstrip("+") or "0"
        equations[key] = f"exp({rhs})" if g["transform"] == "exp" else rhs
    return dict(
        definitions=defs,
        equations=equations,
        features=labels,
        terms=len(g["readout"]),
        parameters=len(g["values"]) + g["extra_parameters"],
        bindings=g["bindings"],
        merged_rows=g["merged_rows"],
        cancelled=g["cancelled"],
        source_terms=g["source_terms"],
        nodes=len(g["nodes"]),
        graph_id=fingerprint(g),
    )


def verify(g, x, expected):
    y = evaluate(g, x)
    expected = np.asarray(expected, float)
    if y.shape != expected.shape or not np.isfinite(expected).all():
        raise ValueError("校验样本无效")
    delta = abs(y - expected)
    error = float(np.max(delta / np.maximum(1, abs(expected))))
    return dict(
        passed=error < 1e-8, scaled_error=error, max_abs=float(delta.max()), rows=len(x)
    )


def residual_trees(m):
    def expand(t):
        op, *args = t
        if op == "raw":
            return var(args[0])
        if op == "z":
            i = args[0]
            return ("div", ("sub", var(i), const(m["offset"][i])), const(m["scale"][i]))
        return (op, *map(expand, args))

    return (
        [const(1)]
        + [expand(("z", i)) for i in range(m["input_dim"])]
        + [expand(r["expr"]) for r in m["recipe"]]
    )


def coefficients(m):
    """Undo the affine preconditioner before comparing or tying slopes."""
    d = m["input_dim"]
    w = np.vstack((m["bias"], m["weights"]))
    w[1 : d + 1] /= np.asarray(m["scale"])[:, None]
    w[0] -= np.asarray(m["offset"]) @ w[1 : d + 1]
    return w


def residual(m, inputs, outputs):
    trees = residual_trees(m)
    d = m["input_dim"]
    if m.get("physical_readout"):
        trees[1 : d + 1] = [var(i) for i in range(d)]
        w = m["physical_readout"]
    else:
        w = np.vstack((m["bias"], m["weights"]))
    return build(inputs, outputs, trees, w, links=m.get("bindings", []))


def original(programs):
    p = next(iter(programs.values()))
    trees = [const(1)]
    w = [[v["bias"] for v in programs.values()]]
    for j, m in enumerate(programs.values()):
        for term in m["terms"]:
            row = [0.0] * len(programs)
            row[j] = term["weight"]
            trees.append(term["expr"])
            w.append(row)
    suffix = "变化率" if p["mode"] == "rate" else ""
    return build(p["inputs"], [k + suffix for k in programs], trees, w)


def response(m):
    u, v = m["method"].split("/") if "/" in m["method"] else ("linear", "linear")
    x = var(0)
    if m["method"] == "residual":
        return residual(m["basis_model"], [m["input"]], [m["target"]])
    if m["method"] == "mean":
        return build([m["input"]], [m["target"]], [const(1)], [[m["level"]]])
    tree = x if u == "linear" else ("div", const(1), x) if u == "reciprocal" else (u, x)
    return build(
        [m["input"]],
        [m["target"]],
        [const(1), tree],
        [[m["bias"]], [m["slope"]]],
        transform="exp" if v == "log" else "linear",
    )


def discrete(m):
    names = m["names"]
    if m["kind"] == "residual":
        return residual(
            m["basis_model"],
            names + ["Δ" + n for n in names],
            ["下一步Δ" + n for n in names],
        )
    if m["kind"] == "relative":
        # One state transition. The delay encoder and output scaling remain in the adapter.
        r = m["rank"]
        basis = np.array(m["basis"])
        matrix = np.array(m["transition"])
        decoded = matrix @ basis[:, -len(names) :] * m["scale"]
        return build(
            [f"latent{i}" for i in range(r)],
            [f"next_latent{i}" for i in range(r)] + ["下一步Δ" + n for n in names],
            [var(i) for i in range(r)],
            np.column_stack((matrix, decoded)),
        )
    if m["kind"] == "phase":
        t = ("sub", var(0), const(m["t0"]))
        theta = ("mul", const(2 * pi * m["frequency"]), t)
        trees = [const(1)] + [
            (op, ("mul", const(k), theta))
            for k in range(1, m["harmonics"] + 1)
            for op in ("cos", "sin")
        ]
        return build(["t"], names, trees, m["coefficients"], extra=1)
    if m["kind"] == "linear_ar2":
        return build(
            names + ["上一时刻" + n for n in names],
            ["下一步" + n for n in names],
            [const(1)] + [var(i) for i in range(2 * len(names))],
            m["coefficients"],
            links=m.get("bindings", []),
        )
    if m["kind"] == "mean":
        return build(names, ["下一步" + n for n in names], [const(1)], [m["level"]])
    if m["kind"] in ("lag", "persistence"):
        return build(
            [f"{n}[i+1-{m.get('lag', 1)}]" for n in names],
            ["下一步" + n for n in names],
            [var(i) for i in range(len(names))],
            np.eye(len(names)),
            extra=int(m["kind"] == "lag"),
        )
    return None
