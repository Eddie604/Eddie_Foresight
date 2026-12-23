"""Induce a bounded grammar from signed rewards for commutative kernel trees.

Only the two binary operations and the eight terminals are supplied. Each call
rebuilds rules from observed rewards, so declining support can revise or remove
a production without modifying global state.
"""

from __future__ import annotations

import math
import random
from itertools import combinations

Tree = int | tuple[str, "Tree", "Tree"]
Pattern = int | str | tuple[str, "Pattern", "Pattern"]


def _size(t: Pattern) -> int:
    return 1 if not isinstance(t, tuple) else _size(t[1]) + _size(t[2])


def _node(op, a, b):
    # Both operations commute. A binary mean cannot be flattened associatively.
    if op == "+" and a == b:
        return a
    return (op, a, b) if repr(a) < repr(b) else (op, b, a)


def _normalize(t: Tree) -> Tree:
    if type(t) is int and 0 <= t < 8:
        return t
    if not isinstance(t, tuple) or len(t) != 3 or t[0] not in ("+", "*"):
        raise ValueError("expected kernel index 0..7 or binary kernel expression")
    return _node(t[0], _normalize(t[1]), _normalize(t[2]))


def _generalize(a: Tree, b: Tree) -> Pattern:
    """One common pattern. Equal disagreements share a variable."""
    holes = {}

    def visit(x, y):
        if x == y:
            return x
        if isinstance(x, tuple) and isinstance(y, tuple) and x[0] == y[0]:
            _, u, v = x
            _, s, t = y
            # Align common children even when sorting put them on opposite sides.
            if (u == t) + (v == s) > (u == s) + (v == t):
                s, t = t, s
            return x[0], visit(u, s), visit(v, t)
        return holes.setdefault((x, y), f"${len(holes)}")

    return visit(a, b)


def _match(p, x, env):
    """Backtrack over commuted operands with consistent hole bindings."""
    if isinstance(p, str):
        if p not in env:
            yield {**env, p: x}
        elif env[p] == x:
            yield env
    elif isinstance(p, int):
        if p == x:
            yield env
    elif isinstance(x, tuple) and p[0] == x[0]:
        _, a, b = x
        for left, right in ((a, b), (b, a)):
            for binding in _match(p[1], left, env):
                yield from _match(p[2], right, binding)
            if a == b:
                break


def _bind(p: Pattern, env: dict[str, Tree]) -> Tree:
    if isinstance(p, str):
        return env[p]
    if isinstance(p, int):
        return p
    return _node(p[0], _bind(p[1], env), _bind(p[2], env))


def _show(p: Pattern) -> str:
    if isinstance(p, tuple):
        return f"({_show(p[1])}{p[0]}{_show(p[2])})"
    return str(p)


def _rules(scores):
    # Repeated observations of a single tree cannot invent a schema.
    best = sorted((t for t in scores if scores[t] > 0), key=scores.get, reverse=True)
    patterns = {_generalize(a, b) for a, b in combinations(best[:12], 2)}
    compact = {}
    for p in sorted(patterns, key=_show):
        if not isinstance(p, tuple):
            continue
        if isinstance(p[1], str) and isinstance(p[2], str) and p[1] != p[2]:
            continue  # This production only restates the original grammar.
        support = tuple(t for t in scores if next(_match(p, t, {}), None) is not None)
        n = sum(scores[t] > 0 for t in support)
        gain = math.fsum(scores[t] for t in support)
        if n >= 2 and gain > 0:
            # Merge only for this window. Equal empirical support is not a proof
            # of global equivalence. Prefer shorter patterns on the same data.
            item = (_size(p), _show(p), p, n, gain)
            if support not in compact or item[:2] < compact[support][:2]:
                compact[support] = item

    ranked = sorted(compact.values(), key=lambda r: (-r[4], r[0], r[1]))
    return [
        (p, f"{label} n+={n} gain={gain:.5g}") for _, label, p, n, gain in ranked[:4]
    ]


def _draw(rng, leaves):
    if leaves == 1:
        return rng.randrange(8)
    split = rng.randrange(1, leaves)
    return _node(rng.choice("+*"), _draw(rng, split), _draw(rng, leaves - split))


def propose(
    history: list[tuple[Tree, float]], seed: int, count: int
) -> tuple[list[Tree], list[str]]:
    """Return novel candidates and active rules, using only the supplied past.

    Half-life is 16 observations, with a 64-observation window for induction.
    Previously evaluated trees remain excluded even after the window expires.
    """
    if count < 0:
        raise ValueError("negative count")
    rng = random.Random(seed)
    seen, scores = set(), {}
    for age, (tree, reward) in enumerate(reversed(history)):
        t = _normalize(tree)
        if not math.isfinite(reward) or _size(tree) > 8:
            raise ValueError("expected a finite reward and at most eight leaves")
        seen.add(t)
        if age < 64:
            scores[t] = scores.get(t, 0.0) + reward * 2 ** (-age / 16)
    rules = _rules(scores)
    donors = [t for t in scores if scores[t] > 0 and _size(t) < 8]
    out = []
    for attempt in range(100 * count):
        if len(out) == count:
            break
        if attempt >= 20 * count or len(out) % 6 == 5 or (not rules and not donors):
            t = _draw(rng, rng.randint(2, 8))
        elif rules:
            pattern, _ = rules[attempt % len(rules)]
            # A new result can fill a hole in the next production. All
            # occurrences of the same hole receive exactly the same subtree.
            env = {f"${i}": rng.randrange(8) for i in range(8)}
            if out and attempt % 3 != 0:
                env["$0"] = out[-1]
            elif donors and attempt % 6 == 3:
                env["$0"] = rng.choice(donors)
            t = _bind(pattern, env)
        else:
            t = _node(rng.choice("+*"), rng.choice(donors), rng.randrange(8))
        if isinstance(t, tuple) and _size(t) <= 8 and t not in seen:
            out.append(t)
            seen.add(t)
    return out, [label for _, label in rules]


def evolve(x, y, **options):
    """Induce directly observed response functions, separate from kernel trees."""
    if "acquisition" in options:
        from .acquisition import pooled
        return pooled(x, y, **options)

    from .response_rules import evolve as learn

    return learn(x, y, **options)


def predict(model, x):
    """Apply the joint response without a new search."""
    if model.get("engine") == "sequential":
        from .admission import predict as deployed
        return deployed(model, x)
    from .response_rules import predict as evaluate

    return evaluate(model, x)
