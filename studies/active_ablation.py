"""Post hoc paired ablation on the already disclosed first independent trial.

Run from the repository root with python studies/active_ablation.py.
No data from the test sets or archived predictions enter model fitting.
"""

import csv
import gzip
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import independent_active as trial  # sets CPU thread limits before importing NumPy
import numpy as np

from rinko import admission, investigation

FIRST = HERE / "independent_active_first"
ARMS = ("guarded", "no_rules", "adaptive", "shadow")
N = len(trial.FAMILIES) * trial.REPS


def run_case(i):
    name, rep, corr, eps, f, x, y, noise, tests, gold, _, seed = trial.scenario(i)
    states = {}
    for arm in ("guarded", "no_rules"):
        errors = iter(noise)

        def oracle(a, b, errors=errors):
            assert max(abs(a), abs(b)) <= trial.LIMIT
            return f(np.array([a, b])) + next(errors)

        np.random.seed(seed)
        state = admission.run(
            x.copy(),
            y.copy(),
            oracle=oracle,
            bounds=[[-trial.LIMIT, trial.LIMIT]] * 2,
            seed=seed,
            arm=arm,
            epsilon=eps,
            queries=trial.BUDGET,
        )
        assert state["queries"] == trial.BUDGET and next(errors, None) is None
        states[arm] = state

    g, nr = states.values()
    base = dict(g, model=g["admission"]["fixed"])
    outputs = {
        "guarded": admission.predict(g, tests),
        "no_rules": admission.predict(nr, tests),
        "adaptive": investigation.predict(g, tests),
        "shadow": investigation.predict(base, tests),
    }
    mask = g["admission"]["admitted"]
    np.testing.assert_array_equal(
        outputs["guarded"], np.where(mask, outputs["adaptive"], outputs["shadow"])
    )
    rows = []
    for arm, predictions in outputs.items():
        for region, target, predicted in zip(
            trial.REGIONS, np.split(gold, 2), np.split(predictions, 2)
        ):
            vals = np.sqrt(np.mean((target - predicted) ** 2, axis=0)) / np.maximum(
                target.std(0), 1e-12
            )
            score = float(vals.mean())
            assert np.isfinite(score)
            rows.append(
                {
                    "id": i,
                    "family": name,
                    "replicate": rep,
                    "correlated": corr,
                    "epsilon": eps,
                    "seed": seed,
                    "arm": arm,
                    "region": region,
                    "queries": trial.BUDGET,
                    "score": score,
                    "nrmse_1": float(vals[0]),
                    "nrmse_2": float(vals[1]),
                    "failed": int(score > trial.FAILURE),
                    "invalid": 0,
                }
            )
    evidence = g["memory"]["evidence"]
    example = None
    for born, step in enumerate(g["history"], 1):
        for rule in step["new_rules"]:
            for veto, later in enumerate(g["history"][born:], born + 1):
                if rule["id"] in later["vetoed"]:
                    probes = [p for p in later["changes"] if p["id"] == rule["id"]]
                    reward = fmean(p["reward"] for p in probes)
                    assert reward < 0
                    example = {
                        "id": i,
                        "family": name,
                        "born": born,
                        "veto": veto,
                        "rule": rule,
                        "witnesses": [evidence[j] for j in rule["witnesses"]],
                        "probes": probes,
                        "mean_reward": reward,
                        "history": g["history"],
                        "memory": g["memory"],
                        "gate_history": g["admission"]["batches"],
                    }
                    break
            if example:
                break
        if example:
            break
    trace = np.column_stack([g["x"], g["y"]])[trial.INIT :]
    details = {
        "id": i,
        "family": name,
        "admitted": mask,
        "reasons": g["admission"]["reasons"],
        "guarded": g["stats"],
        "no_rules": nr["stats"],
        "identical_queries": int(
            np.all(trace[:, :2] == np.asarray(nr["x"][trial.INIT :]), axis=1).sum()
        ),
    }
    return rows, trace, details, example


def main():
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    assert (
        digest(HERE / "independent_active.py")
        == json.loads((FIRST / "run.json").read_text())["sha256"]
    )
    with (FIRST / "cases.csv").open() as stream:
        baseline = {
            (int(r["id"]), r["region"]): r
            for r in csv.DictReader(stream)
            if r["arm"] == "adaptive"
        }
    with gzip.open(FIRST / "interventions.csv.gz", "rt") as stream:
        archived = np.array(
            [
                [float(r[k]) for k in ["a", "b", "y1", "y2"]]
                for r in csv.DictReader(stream)
                if r["arm"] == "adaptive"
            ]
        ).reshape(N, trial.BUDGET, 4)
    rows, details, examples, errors = [], [], [], []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, (case, trace, info, example) in enumerate(pool.map(run_case, range(N))):
            np.testing.assert_array_equal(archived[i], trace)
            for record in case:
                if record["arm"] == "adaptive":
                    original = baseline[i, record["region"]]
                    assert (
                        original["family"] == record["family"]
                        and int(original["seed"]) == record["seed"]
                    )
                    for k in ("score", "nrmse_1", "nrmse_2"):
                        errors.append(abs(float(original[k]) - record[k]))
            rows.extend(case)
            details.append(info)
            if example:
                examples.append(example)
    assert len(errors) == N * len(trial.REGIONS) * 3 and max(errors) <= 1e-12
    # Reuse the original scoring and paired family bootstrap unchanged.
    trial.ARMS = ARMS
    summary = trial.summarize(rows)
    assert examples
    result = {
        "design": "Post hoc, previously disclosed synthetic cases. Same points for guarded, adaptive and shadow. Independent trajectory for no_rules.",
        "sha256": {
            p.name: digest(p)
            for p in map(
                Path, [trial.__file__, investigation.__file__, admission.__file__]
            )
        },
        "audit": {
            "cases": N,
            "identical_archived_interventions": N * trial.BUDGET,
            "checked_metrics": len(errors),
            "max_absolute_metric_error": max(errors),
            "threshold": trial.FAILURE,
            "tie": trial.TIE,
            "admitted_channels": sum(sum(d["admitted"]) for d in details),
            "admitted_cases": sum(any(d["admitted"]) for d in details),
            "cases_with_later_veto": [e["id"] for e in examples],
        },
        "summary": summary,
        "details": details,
        "scores": rows,
        "example": examples[0],
    }
    (HERE / "active_ablation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(result["audit"])
    print(
        {
            k: v
            for k, v in examples[0].items()
            if k not in ("history", "memory", "gate_history")
        }
    )
    for region, report in summary.items():
        print(
            region, [(a, v["median"], v["failures"]) for a, v in report["arms"].items()]
        )
        for pair, v in report["comparisons"].items():
            print(pair, v["wins"], v["ties"], v["losses"], v["median_difference_ci"])


if __name__ == "__main__":
    main()
