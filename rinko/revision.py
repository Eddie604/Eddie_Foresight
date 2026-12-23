"""Counterexample-driven specialization of withdrawn productions.

Run competing edits in shadow on the NEXT real batch, without changing
the frozen acquisition policy or feeding probe labels to the regressor.
"""

from time import perf_counter
from statistics import fmean
import numpy as np

from . import admission, investigation, productions as grammar, response_space as rs


def _attributes(expr):
    if type(expr) is int:
        return {"nodes": 1, "depth": 0, f"input[{expr}]": 1}
    children = [_attributes(c) for c in expr[1:]]
    counts = {k: sum(c.get(k, 0) for c in children) for k in set().union(*children)}
    counts["depth"] = 1 + max(c["depth"] for c in children)
    counts["nodes"] += 1
    counts[expr[0]] = 1 + counts.get(expr[0], 0)
    return counts


def accepts(condition, expr):
    v = _attributes(expr).get(condition["feature"], 0)
    return (v <= condition["threshold"]) == condition["at_most"]


def specialize(samples):
    # Split on a property of the emitted tree. Score distinct edits only.
    rows = {}
    for row in samples:
        rows[rs.key(row["expr"])] = row
    attrs = [(_attributes(x), r["reward"]) for x, r in rows.items()]
    best = None
    for feature in sorted({k for a, _ in attrs for k in a}):
        values = [a.get(feature, 0) for a, _ in attrs]
        for threshold in sorted(set(values))[:-1]:
            for at_most in (True, False):
                take = [(v <= threshold) == at_most for v in values]
                good = [r for (_, r), yes in zip(attrs, take) if yes]
                bad = [r for (_, r), yes in zip(attrs, take) if not yes]
                if sum(v > 0 for v in good) < 2 or fmean(good) <= 0 or fmean(bad) >= 0:
                    continue
                rank = len(good) * len(bad) * (fmean(good) - fmean(bad)) ** 2
                if best is None or rank > best[0]:
                    best = (
                        rank,
                        dict(feature=feature, threshold=threshold, at_most=at_most),
                    )
    return best[1] if best else None


def _propose(old, state, rule):
    last = state["history"][-1]
    key = rule["id"]
    donors = [old["memory"]["evidence"][i] for i in rule["witnesses"]]
    votes = [o for o in last["changes"] if o["id"] == key]
    rows = donors + votes
    cond = specialize(rows)
    record = dict(
        round=len(state["history"]),
        rule=key,
        lhs=rule["lhs"],
        rhs=rule["rhs"],
        trained_on=len(rows),
        condition=cond,
        status="inconclusive",
        gain=None,
        control_gain=None,
    )
    if not cond:
        record["reason"] = "no separating condition"
        return record
    if not state.get("pending"):
        record.update(status="pending", reason="no remaining budget")
        return record
    # Only novel instantiations can test the proposed restriction.
    memory = dict(evidence=state["memory"]["evidence"] + rows, rules=[rule])
    parents = (
        state["parents"]
        + [0, 1]
        + [e["parent"] for e in rows if e.get("parent") is not None]
    )
    parents += [rs.tree(k) for k in rs.seed_trees()]
    items = grammar.proposals(memory, parents, limit=128)
    z = investigation._normalize(state["bounds"], np.asarray(state["x"]))
    model = state["model"]
    y = (np.asarray(state["y"]) - model["center"]) / model["scale"]
    for side, name in ((True, "restricted"), (False, "excluded")):
        subset = [e for e in items if accepts(cond, e["expr"]) == side]
        record[name] = rs.probes(z, y, [], subset[:12])[:4]
    if not record["restricted"]:
        record["reason"] = "no independent matching probes"
    else:
        record["status"] = "pending"
    return record


def _score(record, state, y):
    z = investigation._normalize(state["bounds"], np.asarray(state["pending"]["x"]))
    m = state["model"]
    values = (np.asarray(y, float) - m["center"]) / m["scale"]
    floor = float(np.mean(state["diagnosis"]["noise_floor"]))
    for name, key in (("restricted", "gain"), ("excluded", "control_gain")):
        scored = rs.evaluate_probes(record[name], z, values, floor)
        record[name + "_scores"] = scored
        if scored:
            record[key] = fmean(e["reward"] for e in scored)
    gain, control = record["gain"], record["control_gain"]
    if gain <= 0 or (control is not None and gain <= control):
        record["status"] = "rejected"
    elif control is not None:
        record["status"] = "supported"
    else:
        record.update(status="inconclusive", reason="no comparison")


def start(x, y, **kwargs):
    state = admission.start(x, y, **kwargs)
    state["revisions"] = []
    return state


def feedback(previous, y):
    state = admission.feedback(previous, y)
    records = state.setdefault("revisions", [])
    for record in records:
        if record["status"] == "pending" and "restricted" in record:
            _score(record, previous, y)
    vetoed = state["history"][-1]["vetoed"]
    for rule in previous["memory"].get("rules", []):
        if rule["active"] and rule["id"] in vetoed:
            records.append(_propose(previous, state, rule))
    return state


def run(x, y, *, oracle=None, **kwargs):
    begin = perf_counter()
    state = start(x, y, **kwargs)
    while oracle is not None and state.get("pending"):
        points = state["pending"]["x"]
        state = feedback(
            state, [np.asarray(oracle(a, b), float).copy() for a, b in points]
        )
    state["elapsed_ms"] = round(1000 * (perf_counter() - begin), 3)
    return state
