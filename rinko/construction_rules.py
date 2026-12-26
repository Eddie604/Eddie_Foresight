"""Mine reusable one-hole contexts from the outcomes of prior constructions."""

from itertools import permutations, islice
from collections import defaultdict
import numpy as np
from . import residual_basis as rb


def _contexts(tree):
    if tree[0] in ("z", "raw"):
        return
    for i, child in enumerate(tree[1:], 1):
        for inner, operand in [(("hole",), child), *_contexts(child)]:
            result = list(tree)
            result[i] = inner
            yield tuple(result), operand


def _fill(tree, arg):
    if tree[0] == "hole":
        return arg
    if tree[0] in ("z", "raw"):
        return tree
    return (tree[0], *(_fill(a, arg) for a in tree[1:]))


def mine(records):
    """Require two distinct successful operands and independent source IDs."""
    past = defaultdict(list)
    library = {}
    for source in records:
        for item in source.get("recipe", []):
            try:
                tree = rb._parse(item["expr"], item["dim"])
            except (ValueError, KeyError, TypeError):
                continue
            if not source.get("lost"):
                library[tree] = source["token"]
            for ctx, arg in _contexts(tree):
                if rb._tree_size(ctx) < 3:
                    continue
                past[ctx].append((source["token"], arg, source.get("lost", False)))
    rules = []
    for ctx, examples in past.items():
        positives = {a for a, _, lost in examples if not lost}
        inputs = {arg for _, arg, lost in examples if not lost}
        negatives = {a for a, _, lost in examples if lost}
        if min(len(positives), len(inputs)) < 2 or len(negatives) >= len(positives):
            continue
        for arg, token in library.items():
            if arg in inputs:
                continue
            generated = _fill(ctx, arg)
            if generated in library or rb._tree_size(generated) > 20:
                continue
            rules.append(
                (
                    generated,
                    dict(
                        context=rb._json_tree(ctx),
                        sources=sorted(positives),
                        failed=sorted(negatives),
                        operand=token,
                    ),
                )
            )
            if len(rules) >= 48:
                return rules
    return rules


def retrieve(policy, x, y):
    d = x.shape[1]
    records = policy.get("imports", [])
    if not records:
        return []
    n = 3 * len(x) // 5
    if n <= d + 2:
        return []
    sample = np.linspace(0, n - 1, min(n, 256), dtype=int)
    a = x[sample]
    b = y[sample]
    mu, s = rb._normalizer(a)
    z = (a - mu) / s
    mu_y, sy = rb._normalizer(b)
    target = (b - mu_y) / sy
    u, sing, _ = np.linalg.svd(
        np.column_stack((np.ones(len(z)), z)), full_matrices=False
    )
    q = u[:, sing > sing[0] * 1e-9]
    residual = target - q @ (q.T @ target)
    sources = []
    rejected = set()
    for entry in records:
        for item in entry.get("recipe", []):
            try:
                tree = rb._parse(item["expr"], item["dim"])
            except (ValueError, KeyError, TypeError):
                continue
            if entry.get("lost"):
                rejected.add(tree)
            else:
                rejected.discard(tree)
                sources.append((tree, entry["scope"], entry["token"], None))
    rules = [(t, "induced", r["operand"], r) for t, r in mine(records)]

    def apply(t, mapping):
        if t[0] in ("raw", "z"):
            return t[0], mapping[t[1]]
        return (t[0], *(apply(e, mapping) for e in t[1:]))

    def variables(t):
        if t[0] in ("raw", "z"):
            yield t[1]
        else:
            for e in t[1:]:
                yield from variables(e)

    candidates = {}
    # Bound both the number of trees and the number of injective coordinate maps.
    for tree, scope, token, rule in rules + sources[-64:]:
        if tree in rejected:
            continue
        keys = sorted(set(variables(tree)))
        if len(keys) > d:
            continue
        for image in islice(permutations(range(d), len(keys)), 48):
            mapping = dict(zip(keys, image))
            expr = apply(tree, mapping)
            if expr in candidates:
                continue
            try:
                rb._parse(expr, d)
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    column = rb._column(expr, a, z)
                    vec = column - q @ (q.T @ column)
                    norm = np.linalg.norm(vec)
                    if norm <= 1e-9 * np.linalg.norm(column):
                        continue
                    gain = float(np.linalg.norm((vec / norm) @ residual) ** 2)
                    if not np.isfinite(gain):
                        continue
            except (ArithmeticError, ValueError):
                continue
            candidates[expr] = dict(
                source=scope,
                token=token,
                mapping={str(k): v for k, v in mapping.items()},
                recipe=dict(dim=d, expr=rb._json_tree(expr)),
                prefix_gain=gain,
                rule=rule,
            )
    return sorted(candidates.values(), key=lambda r: -r["prefix_gain"])[:8]
