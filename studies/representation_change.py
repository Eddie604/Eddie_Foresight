"""Known-map replay and induced context probes. Both deliberately controlled."""

import json
from pathlib import Path
from time import perf_counter
import numpy as np
from rinko import (
    representation_change as rc,
    kernel,
    shared_dynamics as sd,
    simplification,
)
from .algebra_holdout import worlds


def execute():
    _, train, pairs, _, _ = next(worlds())
    t = np.asarray(train["t"])
    x = np.asarray(train["x"])
    p = [1, 0]
    s = np.array([0.01, 27.0])
    clock = 4.0
    start = perf_counter()
    model = sd.discover(t, x, train["names"], units=train["units"])
    alt = rc.reframe(model, s, p, clock)
    actual = sd.simulate(
        alt, np.array(pairs["fresh"])[:, p] * s, np.array(pairs["steps"]) * clock
    )
    original = sd.simulate(model, pairs["fresh"], pairs["steps"])
    if not all(m["status"] == "complete" for m in [actual, original]):
        raise ArithmeticError("rollout")
    delta = np.asarray(actual["rows"]) / s - np.asarray(original["rows"])[:, p]
    return dict(
        max_abs=float(np.max(abs(delta))),
        ms=1000 * (perf_counter() - start),
        restored=kernel.identity(simplification.rollback(alt))
        == kernel.identity(model),
        before=model["math"]["bindings"],
        after=alt["math"]["bindings"],
        proof=alt["audit"]["evidence"],
    )


def contexts():
    # Seed records exercise the rule miner in isolation; they are not training performance.
    r = ["raw", 0]
    trees = [["sin", ["cos", ["tanh", r]]], ["sin", ["cos", ["sin", r]]], ["square", r]]

    def entry(i, tree, lost=False):
        return dict(
            scope="response:1",
            lost=lost,
            token=f"fixture{i}",
            recipe=[dict(dim=1, expr=tree)],
        )

    hist = [entry(i, v) for i, v in enumerate(trees)]
    rng = np.random.default_rng(74611)
    x = rng.uniform(-1.6, 1.6, (192, 5))
    y = np.sin(np.cos(x[:, 4:] ** 2)) + 0.23 * x[:, :1]
    out = {}
    for variant, db in [
        ("empty", []),
        ("prior", hist),
        (
            "counterexamples",
            hist + [entry(i + 3, v, True) for i, v in enumerate(trees[:2])],
        ),
    ]:
        start = perf_counter()
        model = kernel.construct(
            x[:128],
            y[:128],
            dict(budget=1),
            dict(scope="field:5", history=[], imports=db),
        )
        from rinko.math_graph import evaluate

        pred = evaluate(model["graph"], x[128:])
        out[variant] = dict(
            rmse=float(np.sqrt(np.mean((pred - y[128:]) ** 2))),
            ms=1000 * (perf_counter() - start),
            trace=model["transfer"],
            contract=model["evolution"],
        )
    return out


if __name__ == "__main__":
    result = dict(chart=execute(), rules=contexts())
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    print(result["chart"])
    print([(k, r["rmse"], r["trace"]["used"]) for k, r in result["rules"].items()])
