"""Post-disclosure reanalysis. Do not combine these results with the sealed run."""

from pathlib import Path
import json
import numpy as np
from rinko.induction import evolve, predict
from .blind_fresh import MATH, SEEDS, math_task, score, summarize
from .rule_replay import run


def repeat():
    rows = []
    for family in MATH:
        for seed in SEEDS:
            scores = {"inside": {}, "shell": {}}
            decisions = {}
            for arm in ("uniform", "coverage"):
                x, y, noise, truth, tests, rng = math_task(family, seed)

                def observe(a, b):
                    return truth(np.array([[a, b]]))[0] + rng.uniform(-noise, noise, 2)

                model = evolve(
                    x,
                    y,
                    acquisition=arm,
                    oracle=observe,
                    bounds=[[-1.7, 1.7]] * 2,
                    epsilon=noise,
                )
                for tag, points in zip(scores, tests):
                    scores[tag][arm] = score(predict(model, points), truth(points))
                decisions[arm] = dict(
                    decision=model["decision"],
                    queries=model["queries"],
                    rule=model["rule"],
                    attempts=model["attempts"],
                )
            rows.append(
                dict(family=family, seed=seed, scores=scores, decisions=decisions)
            )
    return dict(summary=summarize(rows), rows=rows)


if __name__ == "__main__":
    known = run()
    data = dict(post_disclosure=repeat(), known84=known)
    print(data["post_disclosure"]["summary"])
    print(known["summary"])
    print({k: v["adaptive"]["rmse"] for k, v in known["families"].items()})
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
