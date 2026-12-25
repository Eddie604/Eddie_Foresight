"""Secondary scoring only. Keep the frozen protocol and its initial strict failures.

The original evaluator expected 'extrapolated' to refer to the entire observed
input domain. A frozen prefix model may have a smaller fitted domain. Replay
each static turn and check BOTH definitions without changing data or scoring
predictions until both turns have returned.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import representation_holdout as first


def replay(case):
    from rinko.cognition import ResearchDesk

    prompt = "研究静态关系，解释 Flux。\nSize,Flux\n" + "\n".join(
        ",".join(map(str, row)) for row in case["train"]
    )
    ask = (
        "预测 Size 分别为"
        + "、".join(f"{v:.8g}" for v in case["query"])
        + " 时的 Flux 值"
    )
    with TemporaryDirectory() as tmp:
        db = Path(tmp) / "desk.json"
        fit = ResearchDesk(db).ask(prompt)
        history = [
            dict(
                role="assistant",
                text=fit["answer"][:1600],
                research_id=fit["research_id"],
            )
        ]
        turn = ResearchDesk(db).ask(ask, history)
        return fit["evidence"]["models"]["Flux"]["split"], turn["evidence"][
            "static_query"
        ]


def main():
    saved = json.loads(first.HERE.with_suffix(".json").read_text(encoding="utf8"))
    audit = dict(seed=saved["seed"], protocol=saved["protocol"], cases={})
    for tag, case, truth in first.unseen():
        if "query" not in case:
            continue
        split, q = replay(case)
        prev = saved["cases"][tag]
        train = np.asarray(case["train"])[:, 0]
        fit = train[: sum(split[:2])] if q["method"] == "original" else train
        rows = q["rows"]
        observed = [float(train.min()), float(train.max())]
        fitted = [float(fit.min()), float(fit.max())]
        predicted = [[r["y"]] for r in rows]
        flags = [r["extrapolated"] for r in rows]

        def mask(pair):
            a, b = pair
            return [not a <= x <= b for x in case["query"]]

        points = np.allclose([r["x"] for r in rows], case["query"])
        same = np.allclose(predicted, prev["reply"]["selected"], rtol=1e-10, atol=1e-12)
        checks = dict(
            values_unchanged=bool(same),
            order_ok=bool(points),
            observed_flag_ok=[r["outside_observed"] for r in rows] == mask(observed),
            bounds_ok=bool(np.allclose(fitted, q["bounds"])),
            fits_range_semantics=flags == mask(fitted),
            full_observation_semantics=flags == mask(observed),
        )
        audit["cases"][tag] = dict(
            checks=checks,
            split=split,
            model_id=q["model_id"],
            method=q["method"],
            fitted=fitted,
            observed=observed,
            rows=rows,
            observed_flags=mask(observed),
            fitted_flags=mask(fitted),
            primary_score=prev["scores"]["selected"],
            secondary_score=first.score(
                case,
                truth,
                predicted
                if checks["fits_range_semantics"] and points and checks["bounds_ok"]
                else [],
            ),
        )
        print(tag, checks, audit["cases"][tag]["secondary_score"])
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(audit, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
