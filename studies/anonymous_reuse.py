"""Prompted donors -> anonymous recipients. No test labels enter the recipient."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
from rinko.cognition import ResearchDesk
from rinko.hypotheses import evaluate, investigate

FAMILIES = {
    "平方后取正弦": lambda x: np.sin(x * x),
    "平移的倒数": lambda x: 1 / (1 + x),
    "加一再开方": lambda x: np.sqrt(1 + x),
    "四次方": lambda x: x**4,
}


def prompt(label, x, y):
    return label + " " + " ".join(f"({a:.15g},{b:.15g})" for a, b in zip(x, y))


def one(label, f, folder):
    x = np.array([0.1, 0.45, 0.9, 1.32, 1.77, 2.1, 2.5])
    z = np.array([0.22, 0.85, 1.6, 2.38])
    t = np.array([0.37, 1.2, 1.88, 2.7])
    y = 2.5 * f(z) - 0.75
    expected = 2.5 * f(t) - 0.75
    path = folder / "study.json"
    start = perf_counter()
    donor = ResearchDesk(path).ask(prompt(label, x, f(x)))["evidence"]["experiment"]
    result = dict(
        donor=donor["candidates"][0]["code"],
        status=donor["status"],
        donor_ms=1000 * (perf_counter() - start),
    )
    for mode in ["search", "cold", "warm"]:
        start = perf_counter()
        if mode == "search":
            data = investigate(np.column_stack((z, y)).tolist(), [], [])
        else:
            desk = ResearchDesk(path if mode == "warm" else None)
            data = desk.ask(prompt("请找出这些数据的规律", z, y))["evidence"][
                "experiment"
            ]
        best = data["candidates"][0]
        pred = np.array([evaluate(best, v) for v in t])
        result[mode] = dict(
            code=best["code"],
            source=best["source"],
            tried=data["tried"],
            ms=(perf_counter() - start) * 1000,
            rmse=float(np.sqrt(np.mean((pred - expected) ** 2))),
            exact=bool(np.allclose(pred, expected, rtol=1e-6, atol=1.0e-7)),
        )
    return result


def run():
    out = {}
    for label, f in FAMILIES.items():
        with TemporaryDirectory() as tmp:
            out[label] = one(label, f, Path(tmp))
    return out


if __name__ == "__main__":
    results = run()
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    for k, v in results.items():
        print(
            k,
            v["status"],
            [(a, v[a]["code"], v[a]["exact"]) for a in ("search", "cold", "warm")],
        )
