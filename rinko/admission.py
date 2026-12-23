"""Compare expanding expressions with a fixed library on the same interventions.

The experimental policy still plans using its own beliefs. The deployment
decision is separate so that the comparison cannot change the measured points.
"""

from time import perf_counter

import numpy as np

from . import investigation as exp, response_space as rs
from .records import fingerprint


def _signatures(model):
    """Ignore coefficient updates but require identical active expression support."""
    sy = model["symbolic"]
    return [
        fingerprint(
            sorted(
                repr(expr) for expr, c in zip(sy["expr"], coefs[1:]) if abs(c) > 1e-10
            )
        )
        if enabled
        else "kernel"
        for enabled, coefs in zip(model["use_expression"], np.asarray(sy["coef"]).T)
    ]


def _shadow(state):
    """Use the same sample set, folds, noise assumptions and kernel branch."""
    m = state["model"]
    z = exp._normalize(state["bounds"], np.asarray(state["x"]))
    v = (np.asarray(state["y"]) - m["center"]) / m["scale"]
    basic = [dict(expr=rs.tree(t), parent=None, id=None) for t in rs.seed_trees()]
    fold = exp._round_rng(state, 11).permutation(len(z)) % 4
    noise = np.asarray(state["diagnosis"]["noise_floor"])
    sy, loss, _ = rs.symbolic(z, v, basic, fold, noise)
    k = np.asarray(state["diagnosis"]["kernel_loo_mse"])
    use = loss + noise * 0.1 < 0.92 * k
    audits = state["admission"]["batches"]
    if audits:
        prior = np.mean([r["fixed_losses"] for r in audits[-2:]], axis=0)
        use &= (prior[1] <= 1.5 * prior[0] + 4 * noise) | (loss < noise * 1.5)
    return dict(m, symbolic=sy, use_expression=use.tolist())


def _choose(state):
    shadow = _shadow(state)
    gate = state["admission"]
    gate["fixed"] = shadow
    signatures = _signatures(state["model"])
    fixed = _signatures(shadow)
    admitted = []
    reasons = []
    for j, sig in enumerate(signatures):
        # A newly selected expression cannot inherit credit from an older tree.
        votes = [
            r["gain"][j]
            for r in gate["batches"][-3:]
            if r["support"][j] == sig and r["fixed_support"][j] == fixed[j]
        ]
        if sig == fixed[j]:
            ok = False
            reason = "相同结构，保留固定分支"
        elif not votes:
            ok = False
            reason = "新结构尚无后续实测"
        elif votes[-1] <= 0 or np.mean(votes) < 0.05:
            ok = False
            reason = "后续实测收益不足或出现退步"
        else:
            ok = True
            reason = "相同结构在后续实测中占优"
        admitted.append(ok)
        reasons.append(reason)
    gate.update(
        admitted=admitted, reasons=reasons, support=signatures, fixed_support=fixed
    )
    if "pending" in state:
        points = np.asarray(state["pending"]["x"])
        p = exp.predict(dict(state, model=shadow), points)
        gate["frozen_fixed"] = p.tolist()
        gate["frozen_output"] = np.where(
            admitted, state["pending"]["forecast"], p
        ).tolist()
    else:
        state["stats"]["admitted_channels"] = sum(admitted)
    return state


def start(x, y, *, arm="guarded", **options):
    guarded = arm in ("guarded", "random", "guarded_coverage")
    method = {
        "guarded": "adaptive",
        "guarded_coverage": "coverage",
        "raw_random": "random",
    }.get(arm, arm)
    state = exp.plan(exp.start(x, y, acquisition=method, **options))
    state["arm"] = arm
    if guarded:
        state["admission"] = dict(batches=[])
        _choose(state)
    return state


def feedback(previous, y):
    """Score the actual deployed output as well as both frozen challengers."""
    next_state = exp.observe(previous, y)
    if "admission" not in next_state:
        return exp.plan(next_state)
    gate = next_state["admission"]
    y = np.asarray(y, float)
    fixed = np.asarray(gate.pop("frozen_fixed"))
    actual = np.asarray(gate.pop("frozen_output"))
    m = gate.pop("fixed")
    pending = previous["pending"]
    z = exp._normalize(previous["bounds"], np.asarray(pending["x"]))
    sy = m["center"] + np.asarray(m["scale"]) * rs.run_symbolic(m["symbolic"], z)
    mse = lambda a: np.mean(((a - y) / m["scale"]) ** 2, axis=0)
    base, new = mse(fixed), mse(pending["forecast"])
    noise = np.asarray(previous["diagnosis"]["noise_floor"])
    gain = (base - new) / (base + new + 2 * noise)
    gate["batches"].append(
        dict(
            support=gate["support"],
            fixed_support=gate["fixed_support"],
            admitted=gate["admitted"],
            reasons=gate["reasons"],
            forecast=actual.tolist(),
            fixed_forecast=fixed.tolist(),
            fixed_losses=[next_state["losses"][-1][0], mse(sy).tolist()],
            gain=gain.tolist(),
            rmse=np.sqrt(np.mean((actual - y) ** 2, axis=0)).tolist(),
        )
    )
    return _choose(exp.plan(next_state))


def predict(state, x):
    proposed = exp.predict(state, x)
    gate = state.get("admission")
    if not gate:
        return proposed
    base = exp.predict(dict(state, model=gate["fixed"]), x)
    return np.where(gate["admitted"], proposed, base)


def run(x, y, *, oracle=None, **options):
    begin = perf_counter()
    state = start(x, y, **options)
    while oracle is not None and state.get("pending"):
        points = state["pending"]["x"]
        rows = [np.asarray(oracle(a, b), float).copy() for a, b in points]
        state = feedback(state, rows)
    state["elapsed_ms"] = round((perf_counter() - begin) * 1000, 3)
    return state
