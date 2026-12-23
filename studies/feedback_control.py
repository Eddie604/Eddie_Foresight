"""Post hoc. Decide all 40 coordinates using only the initial 48 labels.
Feed the planner its own forecasts, then replay coordinates with real labels.
Synthetic planner states are discarded. No imputed labels enter the final fit.
"""

import csv
import gzip
import json
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch
from . import independent_active as a, replicate_active as b
import numpy as np
from rinko import investigation, admission

ROOT = Path(__file__).parent


def trial(job):
    group, i = job
    if group == "A":
        case, _, _, eps, f, x, y, noise, tests, gold, _, seed = a.scenario(i)
        bounds = [[-a.LIMIT, a.LIMIT]] * 2
        regions = dict(zip(a.REGIONS, zip(np.split(tests, 2), np.split(gold, 2))))
        arm = "adaptive"
    else:
        case, seed = list(b.CASES)[i // 4], b.SEEDS[i % 4]
        x, y, bounds, eps, noise, tests = b.dataset(case, seed)
        f = lambda p: b.truth(case, p[None, :])[0]
        regions = dict(zip(b.SETS, tests))
        arm = "guarded"
    opts = dict(seed=seed, arm=arm, bounds=bounds, epsilon=eps, queries=40)
    orig = investigation._choose
    picks = []

    def capture(*args):
        xy, ev = orig(*args)
        picks.append(xy.copy())
        return xy, ev

    with patch.object(investigation, "_choose", capture):
        s = admission.start(x, y, **opts)
        while s.get("pending"):
            pred = (
                s["admission"]["frozen_output"]
                if "admission" in s
                else s["pending"]["forecast"]
            )
            s = admission.feedback(s, pred)
    stream = iter(picks)

    def replay(*args):
        return next(stream), dict(method="open_loop")

    measurements = iter(noise)

    def observe(u, v):
        return f(np.array([u, v])) + next(measurements)

    with patch.object(investigation, "_choose", replay):
        fit = admission.run(x, y, oracle=observe, **opts)
    assert (
        fit["x"] == s["x"] and fit["queries"] == 40 and next(measurements, None) is None
    )
    errors = {}
    for region, (t, z) in regions.items():
        p = admission.predict(fit, t)
        errors[region] = float(np.mean(np.sqrt(((p - z) ** 2).mean(0)) / z.std(0)))
    return dict(
        group=group,
        id=i,
        case=case,
        seed=seed,
        probes=fit["x"][48:],
        measured=fit["y"][48:],
        scores=errors,
    )


def main():
    pre = ROOT / "independent_active_first"
    base = {}
    with (pre / "cases.csv").open() as fs:
        for r in csv.DictReader(fs):
            if r["arm"] == "adaptive":
                entry = base.setdefault(("A", int(r["id"])), dict(scores={}, probes=[]))
                entry["scores"][r["region"]] = float(r["score"])
    with gzip.open(pre / "interventions.csv.gz", "rt") as fs:
        for r in csv.DictReader(fs):
            if r["arm"] == "adaptive":
                base["A", int(r["id"])]["probes"].append([float(r["a"]), float(r["b"])])
    for r in map(
        json.loads, (ROOT / "replicate_active.jsonl").read_text().splitlines()
    ):
        if r["arm"] == "guarded":
            i = list(b.CASES).index(r["case"]) * 4 + b.SEEDS.index(r["seed"])
            base["B", i] = dict(
                probes=r["probes"],
                scores={k: v["mean"] for k, v in r["scores"].items()},
            )
    assert len(base) == 96
    with mp.get_context("spawn").Pool(4) as pool:
        records = pool.map(trial, sorted(base))
    for r in records:
        original = base[r["group"], r["id"]]
        assert original["probes"][:8] == r["probes"][:8]
        r["online"] = original["scores"]
    results = {}
    for g, regions in [("A", a.REGIONS), ("B", b.SETS)]:
        for reg in regions:
            new, old = np.asarray(
                [
                    [r[k][reg] for k in ("online", "scores")]
                    for r in records
                    if r["group"] == g
                ]
            ).T
            diff = old - new
            results[g + " " + reg] = dict(
                online_mean=new.mean(),
                open_mean=old.mean(),
                online_median=np.median(new),
                open_median=np.median(old),
                wtl=[
                    int(sum(d))
                    for d in (diff > 0.005, abs(diff) <= 0.005, diff < -0.005)
                ],
            )
    print(results)
    with (ROOT / "feedback_control.json").open("x") as out:
        json.dump(
            dict(summary=results, records=records), out, indent=2, allow_nan=False
        )
        out.write("\n")


if __name__ == "__main__":
    main()
