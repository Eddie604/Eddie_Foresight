"""Development replay, kept separate from scoring the new hidden-rule protocol."""

import json
from pathlib import Path
import numpy as np
from rinko.induction import evolve, predict
from .rectangle_reference import generate, FAMILIES, SEEDS


def run():
    rows = []
    for f in FAMILIES:
        memory = []
        for i, seed in enumerate(SEEDS):
            for policy in ("base", "fixed", "always", "adaptive", "reuse"):
                (a, b), (u, v), (test, truth), oracle = generate(seed, f)
                m = evolve(
                    np.vstack((a, u)),
                    np.vstack((b, v)),
                    oracle=oracle,
                    epsilon=0.002,
                    bounds=[[-1.7, 1.7]] * 2,
                    budget=384,
                    memory=memory if policy == "reuse" else [],
                    policy=policy if policy != "reuse" else "adaptive",
                )
                if policy == "reuse" and m["rule"]:
                    memory.append(m["rule"])
                rows.append(
                    dict(
                        family=f,
                        seed=seed,
                        policy=policy,
                        cost=m["cost"],
                        decision=m["decision"],
                        rule=m["rule"],
                        diagnosis=m["diagnosis"],
                        validation=m["validation"],
                        reused=m["reused"],
                        rmse=float(np.sqrt(np.mean((predict(m, test) - truth) ** 2))),
                    )
                )

    def report(group):
        return {
            policy: dict(
                rmse=float(np.mean([r["rmse"] for r in subset])),
                accepted=sum(r["decision"] == "accepted" for r in subset),
                reused=sum(r["reused"] for r in subset),
                **{
                    k: round(sum(r["cost"][k] for r in subset), 4)
                    for k in ("elapsed_ms", "cpu_ms", "candidates", "queries")
                },
            )
            for policy in ("base", "fixed", "always", "adaptive", "reuse")
            if (subset := [r for r in group if r["policy"] == policy])
        }

    return dict(
        summary=report(rows),
        families={f: report([r for r in rows if r["family"] == f]) for f in FAMILIES},
        rows=rows,
    )


if __name__ == "__main__":
    data = run()
    print(data["summary"])
    for f, row in data["families"].items():
        print(f, [round(r["rmse"], 6) for r in row.values()])
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
