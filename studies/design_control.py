"""Post hoc controls for the disclosed replicate_active set.
Run with PYTHONPATH=. python studies/design_control.py from the repository.
"""
from pathlib import Path
import hashlib
import json
import multiprocessing as mp
from unittest.mock import patch

import replicate_active as rep  # sets single-thread environment before numpy import
import numpy as np
from rinko import investigation, admission

ROOT = Path(__file__).resolve().parent
ARMS = ("guarded", "zero_design", "guarded_coverage")
FIRST = ROOT / "replicate_active.jsonl"
HASH = "ffae0fc1dd776ac127fa97803810d8808623ef51bd7c65d389d0551cabfd2a7d"


def one(base):
    case, seed = base["case"], base["seed"]
    normal = rep.trial((case, seed, "guarded"))
    assert normal["probes"] == base["probes"] and normal["scores"] == base["scores"], normal
    x, y, bounds, eps, _, _ = rep.dataset(case, seed)
    # Capture exact pre-projection coordinates, avoiding roundoff during replay.
    choose = investigation._choose
    picks = []
    def record(*args):
        pool, design = choose(*args)
        picks.append(pool.copy())
        return pool, design

    with patch.object(investigation, "_choose", record):
        plan = admission.run(x.copy(), np.zeros_like(y), oracle=lambda a, b: (0., 0.),
                             arm="guarded", seed=seed, bounds=bounds.tolist(), epsilon=eps)
    assert np.all(np.asarray(plan["y"]) == 0)
    expected = plan["x"][len(x):]
    remaining = iter(picks)
    def replay(state, z, trial, w, noise, diag, count):
        pool = next(remaining)
        assert len(pool) == count
        return pool, {"method": "zero_design_replay"}

    # Every fit, online forecast, decision and held-out score uses actual responses.
    # Override only the acquisition function, before any forecast is produced.
    with patch.object(investigation, "_choose", replay):
        zero = rep.trial((case, seed, "guarded"))
    assert zero["probes"] == expected and next(remaining, None) is None, zero
    zero["arm"] = "zero_design"
    coverage = rep.trial((case, seed, "guarded_coverage"))
    for run in (normal, zero, coverage):
        assert "error" not in run and len(run["probes"]) == rep.BUDGET, run
    return normal, zero, coverage


def summarize(groups, part):
    score = np.array([[r["scores"][part]["mean"] for r in group] for group in groups])
    result = {}
    for i, arm in enumerate(ARMS):
        x = score[:,i]
        result[arm] = dict(mean=x.mean(), median=np.median(x),
                           le05=int(sum(x<=.05)), le20=int(sum(x<=.2)))
        if i:
            gap = x - score[:,0]
            result[arm].update(guarded_wtl=[int(sum(gap>rep.TOL)), int(sum(abs(gap)<=rep.TOL)),
                                            int(sum(gap < -rep.TOL))],
                               control_minus_guarded_mean=gap.mean(),
                               control_minus_guarded_median=np.median(gap))
    return result


if __name__ == "__main__":
    assert hashlib.sha256(Path(rep.__file__).read_bytes()).hexdigest() == HASH
    first = [r for r in map(json.loads, FIRST.read_text().splitlines()) if r["arm"] == "guarded"]
    assert len(first) == 32 and {(r["case"],r["seed"]) for r in first} == {
        (c,s) for c in rep.CASES for s in rep.SEEDS}
    with mp.get_context("spawn").Pool(4) as workers:
        groups = workers.map(one, first, chunksize=1)
    summary = {p:summarize(groups,p) for p in rep.SETS}
    report = dict(study="Post hoc design controls on disclosed cases",
                  first_pass_sha256=hashlib.sha256(FIRST.read_bytes()).hexdigest(),
                  dataset_script_sha256=HASH, verified_unchanged_guarded_runs=len(groups),
                  verified_exact_zero_design_replays=len(groups), tie_tolerance=rep.TOL,
                  summary=summary, rows=[row for group in groups for row in group])
    with (ROOT / "design_control.json").open("x") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    print(json.dumps(summary,indent=2))
