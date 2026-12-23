"""Post-disclosure comparison to the archived polynomial SINDy implementation."""

import json
from pathlib import Path

import numpy as np
from .outside_cases import professional, integrate
from .blind_fresh import physics, PHYSICS, SEEDS, score, summarize
from .oscillator_ui import observations


def run():
    rows = []
    for family in PHYSICS:
        for seed in SEEDS:
            case, truth = physics(family, seed)
            dt = case["dt"]
            model = professional(np.asarray(case["x"]), dt, 20)
            scores = {}
            for label, start, target in zip(
                ("continuation", "new_state"), case["starts"], truth
            ):
                pred = integrate(model, np.asarray(start), dt, 20)
                scores[label] = dict(polynomial_sindy=score(pred, target))
            rows.append(dict(family=family, seed=seed, scores=scores))
    data = np.asarray([row.split(",")[1:] for row in observations()], float)
    m = professional(data[:61], 0.2, 20)
    p = integrate(m, data[59:61], 0.2, 20)
    return dict(
        summary=summarize(rows),
        rows=rows,
        oscillator_rmse=None
        if p is None
        else np.sqrt(np.mean((p - data[61:]) ** 2, axis=0)).tolist(),
    )


if __name__ == "__main__":
    out = run()
    print(out["summary"], out["oscillator_rmse"])
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
