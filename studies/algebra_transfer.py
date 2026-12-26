"""Mechanism probes with deliberately shared structure, separate from blind tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import numpy as np
from rinko import kernel, horizon, shared_dynamics as sd
from rinko.cognition import ResearchDesk
from rinko.math_options import switches


def teach(path):
    x = np.random.default_rng(291).permutation(np.linspace(-2.1, 2.1, 98))
    y = np.sin(x * x) + 0.6 * x * x + 0.3 * x
    desk = ResearchDesk(path)
    desk.ask("静态分析\nU,V\n" + "\n".join(f"{i},{j}" for i, j in zip(x, y)))
    return ResearchDesk(path)


def series(kind, n=136):
    v = [0.26]
    for _ in range(n - 1):
        x = v[-1]
        v.append(
            5.6 * np.cos(np.cos(x)) - 4.32 if kind == "nested" else 3.85 * x * (1 - x)
        )
    return np.array(v)[:, None]


def trajectory():
    t = np.arange(165) * 0.024
    x = [-1.65]

    def f(u):
        return 0.7 + 0.43 * np.cos(np.cos(u))

    for h in np.diff(t):
        u = x[-1]
        a = f(u)
        b = f(u + h * a / 2)
        c = f(u + h * b / 2)
        d = f(u + h * c)
        x.append(u + h * (a + 2 * b + 2 * c + d) / 6)
    return t, np.array(x)[:, None]


def run(desk, kind, warm, budget, ablation=True):
    t, x = trajectory() if kind == "field" else (np.arange(136.0), series(kind))
    cut = len(t) - 16
    start = perf_counter()
    with switches(transfer=warm, ablation=ablation):
        p = kernel.setup(desk, dict(temporal=True, names=["v"], programs={}))
        if kind == "field":
            m = sd.discover(t[:cut], x[:cut], ["v"], policy=p)
            trace = m["audit"].get("transfer")
            out = sd.simulate(m, x[cut - 2 : cut], np.diff(t[cut - 2 :]))
        else:
            m = horizon._fit(
                "residual", t[:cut], x[:cut], ["v"], (), dict(budget=budget), p
            )
            trace = m["basis_model"]["transfer"]
            out = horizon.replay(m, t[:cut], x[:cut], np.diff(t[cut - 2 :]))
    elapsed = 1000 * (perf_counter() - start)
    rmse = (
        float(np.sqrt(np.mean((out["rows"] - x[cut:]) ** 2)))
        if out["status"] == "complete"
        else None
    )
    return dict(
        task=kind,
        ablation=ablation,
        terms=m.get("math", {}).get(
            "terms", len(m.get("graph", {}).get("readout", []))
        ),
        parameters=m.get("math", {}).get("parameters", m.get("parameters")),
        pruning=m.get("basis_model", {}).get("ablation", []),
        transfer=warm,
        budget=budget,
        kind=m["kind"],
        trace=trace,
        rmse=rmse,
        ms=elapsed,
        status=out["status"],
    )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "memory.json"
        start = perf_counter()
        desk = teach(path)
        result = dict(
            source=desk.bank["method_outcomes"][-1],
            source_ms=1000 * (perf_counter() - start),
            bytes=path.stat().st_size,
            rows=[],
        )
        for kind, budget in [
            ("nested", 1),
            ("nested", 6),
            ("logistic", 6),
            ("field", None),
        ]:
            for warm in [False, True]:
                row = run(desk, kind, warm, budget)
                print(
                    {k: v for k, v in row.items() if k != "trace"},
                    str(row["trace"])[:270],
                )
                result["rows"].append(row)
        result["rows"].append(run(desk, "field", True, None, False))
        Path(__file__).with_suffix(".json").write_text(
            json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf8",
        )
