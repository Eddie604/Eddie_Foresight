"""Interleaved families and post-commitment drift, no seed from the held-out tests."""

import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .rectangle_reference import generate
from rinko import Rinko


def run():
    agent = Rinko()
    rows = []
    rng = np.random.default_rng(83621)
    for cycle in range(5):
        for family in rng.permutation(7):
            seed = int(rng.integers(1 << 30))
            row = dict(cycle=cycle, family=int(family), seed=seed)
            for name, learner in [("cold", Rinko()), ("stream", agent)]:
                (a, b), (u, v), (x, y), oracle = generate(seed, int(family))
                start = perf_counter()
                model = learner.induce(
                    np.vstack((a, u)),
                    np.vstack((b, v)),
                    oracle=oracle,
                    epsilon=0.002,
                    bounds=[[-1.7, 1.7]] * 2,
                )
                # In some worlds the interaction ceases after model commitment.
                if cycle in (2, 4):
                    y = np.column_stack((-3 * np.sin(x[:, 0]), -1.8 * np.sin(x[:, 1])))
                before = learner.evaluate_induced(model, x)
                updated = (
                    learner.review_induced(model, x[:24], y[:24])
                    if model["rule"]
                    else model
                )
                after = learner.evaluate_induced(updated, x[24:])
                row[name] = dict(
                    before=float(np.sqrt(np.mean((before[24:] - y[24:]) ** 2))),
                    after=float(np.sqrt(np.mean((after - y[24:]) ** 2))),
                    candidates=model["attempts"],
                    queries=model["queries"],
                    reused=model["reused"],
                    emitted=model.get("generated_by_memory", False),
                    decision=updated["decision"],
                    wall_ms=(perf_counter() - start) * 1000,
                )
            rows.append(row)
    result = {}
    for key in ("cold", "stream"):
        result[key] = {
            k: float(np.mean([r[key][k] for r in rows]))
            for k in ("before", "after", "wall_ms", "candidates", "queries")
        }
        result[key].update(
            withdrawn=sum(r[key]["decision"] == "withdrawn" for r in rows),
            emitted=sum(r[key]["emitted"] for r in rows),
            reused=sum(r[key]["reused"] for r in rows),
        )
    result["stream_worse"] = sum(
        row["cold"]["after"] < row["stream"]["after"] for row in rows
    )
    return dict(summary=result, rows=rows)


if __name__ == "__main__":
    data = run()
    print(data["summary"])
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
