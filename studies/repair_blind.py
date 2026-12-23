"""Frozen blind diagnostic. From a checkout with rinko on PYTHONPATH:
python studies/repair_blind.py studies/repair_blind.json --jobs 4

All revisions are counted. A probe with both gains is compared with its
same-origin control. A probe with only gain is scored against zero separately.
Neither comparison uses the status. Ties are exact. Counts are descriptive:
revisions within one case are dependent and are not independent trials.
"""
import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

FAMILIES = ("harmonic_mix", "shielded_flux", "soft_energy", "beat_product",
            "diagonal_fold", "cap_loss", "compact_patch", "ring_switch")
EPS = 0.006
BOUND = 1.5
N_INIT, N_ACTIVE, N_TEST = 48, 64, 512


def system(x, family, params):
    u, v = np.asarray(x).T
    a, b, c, d = params
    z, t = a*u + b*v, v - b*u
    if family == "harmonic_mix":
        h = np.sin(c*z + d)
        p, q = h + 0.28*t*t, 0.6*h*t + a*u - 0.35*v
    elif family == "shielded_flux":
        h = 1/(1 + c*(u-d)**2 + a*v*v)
        p, q = (u + b*v + 0.6)*h, (v - a*u)*h + 0.18*u*v
    elif family == "soft_energy":
        h = np.exp(0.48*z)
        p, q = h - a*v, np.log1p(c*t*t + h) + d*u - 0.5*v
    elif family == "beat_product":
        h = np.sin(c*u - d)*np.cos(a*v + b)
        p, q = h + 0.4*z, (t + d)*h - 0.34*u*v
    elif family == "diagonal_fold":
        h = np.abs(z - d)
        p, q = 0.6*t + h, c*u + b*v*v - 0.7*h
    elif family == "cap_loss":
        h = np.maximum(z + 0.25*t*t - (0.91 + d), 0)
        p, q = z - 0.8*h, t + 0.26*u*v + c*h*h
    elif family == "compact_patch":
        r2 = (u - 0.55*a)**2 + c*(v + b)**2
        h = np.maximum(1-r2/(0.78 + 0.45*d)**2, 0)**2
        p, q = 0.65*z - 1.2*h, t + 0.18*u*u + h*(a + u)
    elif family == "ring_switch":
        r2 = (u - d)**2 + a*(v - b/2)**2
        h = (np.abs(r2 - 0.84) < 0.19*c).astype(float)
        p, q = u + 0.23*t*t + b*h, z - 0.24*v - h*(0.65 + d*u)
    else:
        raise ValueError(family)
    return np.stack([p, q], axis=-1)


def score(revisions):
    counts = {source: {s: 0 for s in ("positive", "zero", "negative")}
              for source in ("paired", "gain_only")}
    counts.update(unscored=0, total=0, status={})
    for r in revisions:
        counts["total"] += 1
        status = r["status"]
        counts["status"][status] = counts["status"].get(status, 0) + 1
        g, h = r.get("gain"), r.get("control_gain")
        if g is None or not math.isfinite(g):
            counts["unscored"] += 1
            continue
        paired = h is not None and math.isfinite(h)
        delta = g - h if paired else g
        label = "positive" if delta > 0 else "negative" if delta < 0 else "zero"
        counts["paired" if paired else "gain_only"][label] += 1
    return counts


def evaluate(index):
    from rinko.revision import run
    from rinko.admission import predict
    family, instance = FAMILIES[index//4], index % 4
    seed = 4720103 + index*997
    rng, design, noise, holdout = [np.random.default_rng(s)
                                  for s in np.random.SeedSequence(seed).spawn(4)]
    params = [rng.uniform(0.76, 1.19), (-1)**instance*rng.uniform(0.32, 0.76),
              rng.uniform(1.23, 2.16), rng.uniform(-0.26, 0.26)]
    x = design.uniform(-BOUND, BOUND, (N_INIT, 2))
    y = system(x, family, params) + noise.uniform(-EPS, EPS, (N_INIT, 2))
    test = holdout.uniform(-BOUND, BOUND, (N_TEST, 2))
    truth = system(test, family, params)
    queries = []

    def oracle(a, b):
        point = np.array([a, b], dtype=float)
        if len(queries) >= N_ACTIVE or not np.all(np.abs(point) <= BOUND + 1e-12):
            raise ValueError("Oracle budget or domain exceeded")
        obs = system(point, family, params) + noise.uniform(-EPS, EPS, 2)
        queries.append([*point, *obs])
        return tuple(obs.tolist())

    model = run(x, y, bounds=[[-BOUND, BOUND]]*2, epsilon=EPS,
                oracle=oracle, queries=N_ACTIVE, seed=seed)
    pred = np.asarray(predict(model, test))
    if pred.shape != truth.shape or not np.all(np.isfinite(pred)):
        raise ValueError("Invalid predictions")
    nrmse = np.sqrt(np.mean((truth-pred)**2, axis=0))/truth.std(axis=0)
    revisions = model["revisions"]
    return dict(family=family, instance=instance, seed=seed, params=params,
                n_queries=len(queries), queries_xy=queries, revisions=revisions,
                score=score(revisions), nrmse_by_output=nrmse, nrmse=nrmse.mean())


def summarize(cases):
    r = score(rev for case in cases for rev in case["revisions"])
    errors = [case["nrmse"] for case in cases]
    r.update(cases=len(cases), mean_nrmse=np.mean(errors), median_nrmse=np.median(errors),
             cases_with_revisions=sum(bool(case["revisions"]) for case in cases))
    return r


def native(x):
    if isinstance(x, (np.generic, np.ndarray)):
        return x.tolist()
    raise TypeError(type(x).__name__)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new path for the results")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        cases = list(pool.map(evaluate, range(len(FAMILIES)*4)))
    result = dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  epsilon=EPS, initial=N_INIT, active=N_ACTIVE, test=N_TEST,
                  summary=summarize(cases), by_family={
                      f: summarize([c for c in cases if c["family"] == f]) for f in FAMILIES},
                  cases=cases)
    with args.output.open("x") as out:
        json.dump(result, out, default=native, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(result["summary"], default=native, indent=2))
