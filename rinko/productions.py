"""Learn bounded rewrite schemata from observed repairs, without evaluating text.

A pair of distinct improved expressions can seed a schema. A future experiment
can veto it. To recover after a veto requires two fresh, distinct successes.
The caller supplies the evidence and is responsible for prequential scoring.
"""

import math
from collections import defaultdict
from itertools import combinations, islice
from statistics import fmean

from .records import fingerprint

UNARY = {"sin", "cos", "tanh", "square", "abs", "gaussian"}
BINARY = {"mul", "add", "sub"}
DEPTH, NODES = 5, 15
WINDOW, BEAM = 8, 12


def _tree(x, depth=0, pattern=False):
    if depth > DEPTH:
        raise ValueError("表达式过深")
    if type(x) is int and x in (0, 1):
        return x
    if pattern and isinstance(x, str) and x in ("$0", "$1"):
        return x
    if not isinstance(x, (list, tuple)) or not x or not isinstance(x[0], str):
        raise ValueError("无效的表达式")
    op = x[0]
    if not ((op in UNARY and len(x) == 2) or (op in BINARY and len(x) == 3)):
        raise ValueError("无效的构造操作")
    children = [_tree(t, depth + 1, pattern) for t in x[1:]]
    if op in ("mul", "add"):
        children.sort(key=repr)
    result = (op, *children)
    if depth == 0 and sum(1 for _ in _parts(result)) > NODES:
        raise ValueError("表达式节点过多")
    return result


def _parts(t):
    yield t
    if isinstance(t, tuple):
        for child in t[1:]:
            yield from _parts(child)


def _data(t):
    return [t[0], *map(_data, t[1:])] if isinstance(t, tuple) else t


def _holes(t):
    return {k for k in _parts(t) if isinstance(k, str)}


def _infer(a, b):
    """Joint anti-unification preserves recurring disagreements on both sides."""
    slots = {}

    def common(x, y):
        if x == y:
            return x
        if isinstance(x, tuple) and isinstance(y, tuple) and x[0] == y[0]:
            if x[0] in ("mul", "add"):
                if (x[1] == y[2]) + (x[2] == y[1]) > (x[1] == y[1]) + (x[2] == y[2]):
                    y = (y[0], y[2], y[1])
            return (x[0], *(common(u, v) for u, v in zip(x[1:], y[1:])))
        return slots.setdefault((x, y), "$" + str(len(slots)))

    p, x = a
    q, y = b
    if x == y:
        return
    rhs = common(x, y)
    names = _holes(rhs)
    if not names or len(names) > 2 or not isinstance(rhs, tuple):
        return
    # Avoid restating a single primitive with independent inputs.
    if not any(isinstance(c, tuple) for c in rhs[1:]) and not (
        len(rhs) == 3 and rhs[1] == rhs[2]
    ):
        return
    rhs = _tree(rhs, pattern=True)
    if p is not None and q is not None and p != q:
        lhs = common(p, q)
        if _holes(lhs) == names and lhs != rhs:
            return _tree(lhs, pattern=True), rhs
    # With no shared precondition, induce only an output pattern. An extra
    # slot is bound from the caller's parents, never from hidden responses.
    return "$0", rhs


def _matches(pattern, tree, env):
    if isinstance(pattern, str):
        if env.get(pattern, tree) == tree:
            yield {**env, pattern: tree}
    elif isinstance(pattern, int):
        if pattern == tree:
            yield env
    elif isinstance(tree, tuple) and pattern[0] == tree[0]:
        if len(tree) == 2:
            yield from _matches(pattern[1], tree[1], env)
            return
        pairs = [tree[1:]]
        if tree[0] in ("add", "mul") and tree[1] != tree[2]:
            pairs.append(tree[1:][::-1])
        for left, right in pairs:
            for binding in _matches(pattern[1], left, env):
                yield from _matches(pattern[2], right, binding)


def _fill(t, env):
    if isinstance(t, tuple):
        return (t[0], *(_fill(c, env) for c in t[1:]))
    return env[t] if isinstance(t, str) else t


def _edits(lhs, rhs, tree, choices):
    # Apply a single production at one site, including inside a larger parent.
    for env in _matches(lhs, tree, {}):
        if "$1" in _holes(rhs) and "$1" not in env:
            for alt in choices:
                yield _fill(rhs, {**env, "$1": alt})
        else:
            yield _fill(rhs, env)
    if isinstance(tree, tuple):
        for i in range(1, len(tree)):
            for child in _edits(lhs, rhs, tree[i], choices):
                yield (*tree[:i], child, *tree[i + 1 :])


def proposals(memory, parents, limit=32):
    """Round-robin expansion, deduplicating commuted aliases and past trials."""
    if type(limit) is not int or limit < 0:
        raise ValueError("无效的生成预算")
    limit = min(limit, 128)
    roots = list(dict.fromkeys(_tree(p) for p in islice(parents, 32)))
    if not roots or not limit:
        return []
    seen = set(roots)
    seen.update(_tree(r["expr"]) for r in memory.get("evidence", ()))
    rules = [
        (_tree(r["lhs"], pattern=True), _tree(r["rhs"], pattern=True), r["id"])
        for r in memory.get("rules", ())
        if r["active"]
    ][:BEAM]
    result = []
    # Generated trees can feed a second round. Never recurse without a bound.
    for _ in range(2):
        following = []
        streams = [
            (key, parent, islice(_edits(lhs, rhs, parent, [0, 1, *roots[:4]]), 16))
            for parent in roots[:32]
            for lhs, rhs, key in rules
        ]
        while streams:
            keep = []
            for key, parent, stream in streams:
                for item in stream:
                    try:
                        expr = _tree(item)
                    except ValueError:
                        continue
                    if expr in seen:
                        continue
                    seen.add(expr)
                    result.append(dict(expr=_data(expr), parent=_data(parent), id=key))
                    if len(result) >= limit:
                        return result
                    following.append(expr)
                    keep.append((key, parent, stream))
                    break
            streams = keep
        roots = following
    return result


def update(memory, observations):
    """Return a JSON-safe snapshot. Repeated feedback for one rule in a batch
    contributes one signed mean, not one vote per sibling expression.
    """
    step = memory.get("rounds", 0) + 1
    previous = {r["id"]: r for r in memory.get("rules", [])}
    votes = defaultdict(list)
    fresh = {}
    for item in observations:
        expr = _tree(item["expr"])
        p = item.get("parent")
        parent = _tree(p) if p is not None else None
        gain = float(item["reward"])
        if not math.isfinite(gain):
            raise ValueError("需要有限反馈")
        key = item.get("id")
        if key in previous:
            votes[key].append(gain)
        fresh.setdefault((parent, expr, key), []).append(gain)
    evidence = [r for r in memory.get("evidence", ()) if step - r["round"] < WINDOW]
    entries = [
        dict(parent=_data(p), expr=_data(x), reward=fmean(v), round=step, id=key)
        for (p, x, key), v in fresh.items()
    ]
    evidence.extend(sorted(entries, key=lambda r: -abs(r["reward"]))[:24])
    # Restrict induction to recent, distinct successes. Keep the immutable
    # evidence separately so a withdrawn production cannot erase its failures.
    donors = {}
    considered = set()
    for i in reversed(range(len(evidence))):
        r = evidence[i]
        # Credit for an emitted program belongs to its originating rule.
        # Recycling that feedback as an independent seed could recreate a
        # vetoed rewrite with the same RHS and a weaker precondition.
        if r.get("id") is not None:
            continue
        x = _tree(r["expr"])
        if x in considered:
            continue
        considered.add(x)
        if r["reward"] <= 0:
            continue
        p = _tree(r["parent"]) if r["parent"] is not None else None
        donors.setdefault(x, (i, (p, x)))
        if len(donors) >= 20:
            break
    support = defaultdict(set)
    for (i, a), (j, b) in combinations(donors.values(), 2):
        pair = _infer(a, b)
        if pair is not None:
            support[pair].update([i, j])

    rules = {}
    for (lhs, rhs), indices in support.items():
        key = fingerprint([lhs, rhs])
        rules[key] = dict(
            id=key, lhs=_data(lhs), rhs=_data(rhs), witnesses=sorted(indices)
        )
    for key, r in previous.items():
        if key not in rules and step - r["last_support"] < WINDOW:
            rules[key] = dict(id=key, lhs=r["lhs"], rhs=r["rhs"], witnesses=[])

    # Preserve recent vetoes even if an inactive rule falls out of the beam.
    blocked = {k: v for k, v in memory.get("blocked", {}).items() if step - v < WINDOW}
    hits = vetoes = 0
    for key, r in rules.items():
        prior = previous.get(key, {})
        v = fmean(votes[key]) if votes[key] else 0.0
        hits += int(v > 0)
        vetoes += int(v < 0)
        if v < 0:
            blocked[key] = step
        last_veto = blocked.get(key, 0)
        rows = [evidence[i] for i in r["witnesses"]]
        recent = [x for x in rows if x["round"] > last_veto]
        # A compact score ranks enabled rules. A fresh veto is a hard stop,
        # even when the historical mean remains positive.
        credit = prior.get("credit", 0.0) * 0.8 + v
        score = sum(x["reward"] * 0.8 ** (step - x["round"]) for x in recent) + credit
        r.update(
            support=len(recent),
            active=len(recent) >= 2 and score > 0,
            score=score,
            credit=credit,
            hits=prior.get("hits", 0) + int(v > 0),
            vetoes=prior.get("vetoes", 0) + int(v < 0),
            last_veto=last_veto,
            last_support=max(
                (x["round"] for x in rows), default=prior.get("last_support", step)
            ),
        )
    ranked = sorted(
        rules.values(), key=lambda r: (not r["active"], -r["score"], r["id"])
    )
    active = [r for r in ranked if r["active"]][:BEAM]
    retired = [r for r in ranked if not r["active"]][:BEAM]
    return dict(
        rounds=step,
        evidence=evidence,
        blocked=blocked,
        rules=active + retired,
        hits=memory.get("hits", 0) + hits,
        vetoes=memory.get("vetoes", 0) + vetoes,
    )


def summary(memory):
    """Witness indices refer to the current snapshot's evidence array."""
    rules = memory.get("rules", [])
    active = sum(int(r["active"]) for r in rules)
    return dict(
        rounds=memory.get("rounds", 0),
        active=active,
        retired=len(rules) - active,
        hits=memory.get("hits", 0),
        vetoes=memory.get("vetoes", 0),
        rules=rules,
    )
