"""Sealed Rinko experiment. Run once from the project root after freezing the solver.

    python studies/independent_active.py --out studies/independent_active_first

The only dependency besides the solver is NumPy. Output paths are exclusive.
This benchmark concerns reconstruction of two response surfaces with controlled
inputs. It does not identify causal structure from observational correlations.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
MASTER = 0x2C19B4E57CA93
ARMS = ("adaptive", "random", "coverage", "fixed", "legacy")
REGIONS = ("domain", "outer")
FAMILIES = (
    "divider", "binding", "resonator", "pipe", "interferometer", "flight",
    "limiter", "parallel", "deadbands", "heterogeneous", "hotspots", "chirp",
    "soft_extrema", "folds", "ridge", "transient",
)
REPS, INIT, BUDGET, TEST, BOOT = 4, 48, 40, 512, 10000
LIMIT, FAILURE, TIE = 1.7, .20, .005
EPS = (1e-5, .004, .018, .04)


def black_box(name, rng):
    """Return a deterministic response. Each randomized instance has fixed parameters."""
    scale, gain = rng.uniform(.78, 1.26, 2)
    off, bias = rng.uniform(-.25, .25, 2)
    sign = rng.choice((-1., 1.))
    k, h = rng.uniform(.8, 1.18, 2)
    swap = rng.integers(2)

    def evaluate(x):
        a, b = np.asarray(x, dtype=float).T
        if swap:
            a, b = b, a
        u, v = scale*a + off, sign*gain*b + bias

        if name == "divider":
            # Two series resistors with log controls, unit supply voltage.
            # Measured voltage across the load and its power dissipation.
            source, load = .25 + np.exp(1.2*k*u), .32 + np.exp(h*v)
            voltage = load / (load + source)
            p, q = voltage, 4*voltage**2 / load
        elif name == "binding":
            # Single-site competitive adsorption at two controlled activities.
            aa, bb = np.exp(1.7*k*u), np.exp(1.4*h*v)
            z = 1 + aa + bb
            p, q = aa/z, bb/z
        elif name == "resonator":
            # In-phase and lag components of a unit forced damped oscillator.
            omega = np.exp(.36*u)
            damping = .13*k + .20*np.exp(.53*h*v)
            re, im = 1 - omega**2, damping*omega
            p, q = re/(re**2 + im**2), im/(re**2 + im**2)
        elif name == "pipe":
            # Two turbulent resistances in series, pressure drop and aperture controls.
            # Report signed flow and pressure drop across the fixed resistance.
            r1, r2 = k, h*np.exp(-1.3*v)
            p = np.sign(u)*np.sqrt(np.abs(u)/(r1+r2))
            q = r1*u/(r1+r2)
        elif name == "interferometer":
            # Two unit-amplitude beams with variable path and wavenumber,
            # measured through two phase-shifted intensity channels.
            phase = (2.5*k + .52*u)*(2.3*h + 1.2*v)
            p, q = 2+2*np.cos(phase), 2+2*np.cos(phase+.42*np.pi)
        elif name == "flight":
            # Projectile starting at unit height, dimensionless g = 1.
            # Horizontal landing position and airtime under two velocity controls.
            q = v + np.sqrt(v*v + 2)
            p = (k + h*u)*q
        elif name == "limiter":
            d = u - k*v - .23*np.abs(v)
            p = np.clip(d, -.7*h, .92*k)
            q = np.maximum(0., np.abs(d) - .34*h) + .17*u
        elif name == "parallel":
            # Both channels are additive. All mixed finite differences vanish.
            p = np.arctan(1.6*k*u) + .5*np.log1p(v*v)
            q = .6*np.logaddexp(0., 1.2*u) - v/np.sqrt(1+h*v*v)
        elif name == "deadbands":
            # Independent controls with kinks and no interaction.
            p = np.maximum(0., u-.17) + np.clip(v, -.45*h, .4*k)
            q = .4*np.abs(u+.18) - np.maximum(0., np.abs(v)-.25*k)
        elif name == "heterogeneous":
            p = np.log1p((k*u+.6*v)**2)
            q = .64*np.sin(4*h*v+.55*v*v) + .24*np.abs(u-.22*v)
        elif name == "hotspots":
            c = 1/(1+6*k*(u-.56)**2 + 12*h*(v+.26)**2)
            d = 1/(1+8*h*(u+.47)**2 + 5*k*(v-.49)**2)
            p, q = c-.63*d, .4*c+d+.13*u
        elif name == "chirp":
            t = 1.7*k*u*u - 1.3*h*v*v + 2.4*u*v
            p = np.sin(t+.73*u) + .13*v
            q = np.cos(.67*t-.38*v) - .26*np.arctan(u)
        elif name == "soft_extrema":
            p = np.logaddexp(k*u, h*v)
            q = -np.logaddexp(-k*u, -h*v)
        elif name == "folds":
            r = np.maximum(np.abs(u+.63*k*v), np.abs(v-.52*h*u))
            p = np.abs(r-.71)
            q = np.maximum(.45*u, .6*v) - np.maximum(0., r-1.24)
        elif name == "ridge":
            t = k*u-.74*h*v
            p, q = t/np.sqrt(1+t*t), np.sqrt(1+.7*t*t)-1
        elif name == "transient":
            # First-order relaxation with rate and time set by log controls.
            rate, time = np.exp(k*u), np.exp(.81*h*v)
            p = -np.expm1(-rate*time)
            q = rate*np.exp(-rate*time)
        else:
            raise KeyError(name)
        return np.stack([p, q], axis=-1)
    return evaluate


def scenario(i):
    family, rep = divmod(i, REPS)
    # Rotating the pairing avoids confounding correlation and noise across families.
    correlated = (rep+family) % 2
    eps = EPS[rep]
    name = FAMILIES[family]
    streams = np.random.SeedSequence([MASTER, i]).spawn(7)
    params, initial, error, inside, outside, uniform, algorithm = map(np.random.default_rng, streams)
    f = black_box(name, params)
    x = initial.uniform(-1, 1, (INIT, 2))
    if correlated:
        x[:, 1] = initial.choice([-1, 1])*.82*x[:, 0] + .18*x[:, 1]
    noise = error.uniform(-eps, eps, (INIT+BUDGET, 2))
    y = f(x) + noise[:INIT]
    domain = inside.uniform(-LIMIT, LIMIT, (TEST, 2))
    shells = []
    while sum(map(len, shells)) < TEST:
        batch = outside.uniform(-2.5, 2.5, (TEST, 2))
        shells.append(batch[np.max(np.abs(batch), axis=1) > 1.8])
    outer = np.concatenate(shells)[:TEST]
    tests = np.vstack([domain, outer])
    gold = f(tests)
    legacy_queries = uniform.uniform(-LIMIT, LIMIT, (BUDGET, 2))
    seed = int(algorithm.integers(1, 2**31-1))
    return name, rep, correlated, eps, f, x, y, noise[INIT:], tests, gold, legacy_queries, seed


def run(i):
    name, rep, corr, eps, f, x, y, noise, tests, gold, legacy_queries, seed = scenario(i)
    from rinko.investigation import investigate, predict
    from rinko.response_rules import evolve, predict as predict_legacy
    results, records, exceptions, diagnostics = [], [], [], []
    for arm in ARMS:
        trace, violations = [], []
        def oracle(a, b):
            point = np.array([float(a), float(b)])
            if len(trace) >= BUDGET or not np.isfinite(point).all() or np.max(np.abs(point)) > LIMIT + 1e-12:
                violations.append(point.tolist())
                raise ValueError("Illegal intervention or budget exceeded")
            response = f(point) + noise[len(trace)]
            trace.append([i, arm, len(trace), *point, *response])
            return response.copy()

        model, fit_seconds = None, None
        try:
            np.random.seed(seed)
            start = perf_counter()
            if arm == "legacy":
                extra_y = np.vstack([oracle(*point) for point in legacy_queries])
                model = evolve(np.vstack([x, legacy_queries]), np.vstack([y, extra_y]),
                               policy="adaptive", epsilon=eps, oracle=None)
                fit_seconds = perf_counter()-start
                output = predict_legacy(model, tests.copy())
            else:
                model = investigate(x.copy(), y.copy(), oracle=oracle,
                                    bounds=[[-LIMIT, LIMIT]]*2, epsilon=eps,
                                    acquisition=arm, seed=seed)
                fit_seconds = perf_counter()-start
                output = predict(model, tests.copy())
            if violations:
                raise ValueError("Oracle caught invalid requests %s" % violations)
            predictions = np.asarray(output, dtype=float)
            if predictions.shape != gold.shape:
                raise ValueError("Wrong prediction shape %r" % (predictions.shape,))
        except Exception:
            exceptions.append({"id": i, "arm": arm, "error": traceback.format_exc()})
            predictions = np.full_like(gold, np.nan)
        stats = model.get("stats", {}) if isinstance(model, dict) else getattr(model, "stats", {})
        diagnostics.append(dict(id=i, arm=arm, fit_seconds=fit_seconds,
                                total_seconds=perf_counter()-start, stats=stats))
        records.extend(trace)
        for region, target, predicted in zip(REGIONS, np.split(gold, 2), np.split(predictions, 2)):
            # Normalize each output by its own population standard deviation on this
            # test region, then average the two normalized RMSEs with equal weights.
            with np.errstate(all="ignore"):
                values = np.sqrt(np.mean((target-predicted)**2, axis=0))/np.maximum(target.std(0), 1e-12)
            values[~np.isfinite(values)] = np.inf
            score = float(values.mean())
            results.append(dict(id=i, family=name, replicate=rep, correlated=corr, epsilon=eps, seed=seed,
                                arm=arm, queries=len(trace), region=region, nrmse_1=float(values[0]),
                                nrmse_2=float(values[1]), score=score, failed=int(score > FAILURE),
                                invalid=int(not np.isfinite(score))))
    return results, records, exceptions, diagnostics


def interval(samples):
    return [float(x) for x in np.quantile(samples, [.025, .975], method="nearest")]


def summarize(results):
    rng = np.random.default_rng([MASTER, 237])
    nf = len(FAMILIES)
    picks = rng.integers(0, nf, (BOOT, nf))
    boot = (picks[:, :, None]*REPS + np.arange(REPS)).reshape(BOOT, -1)
    out = {}
    for region in REGIONS:
        cols = {arm: [r for r in results if r["region"] == region and r["arm"] == arm]
                for arm in ARMS}
        score = {arm: np.array([r["score"] for r in rows]) for arm, rows in cols.items()}
        arms, pairs, families = {}, {}, {}
        for arm, s in score.items():
            failed = s > FAILURE
            queries = [r["queries"] for r in cols[arm]]
            arms[arm] = dict(median=float(np.median(s)), median_ci=interval(np.median(s[boot], axis=1)),
                             failures=int(failed.sum()), failure_rate_ci=interval(failed[boot].mean(1)),
                             invalid=int((~np.isfinite(s)).sum()), queries=[min(queries), max(queries)],
                             capped_mean=float(np.minimum(s, 1).mean()))
        for a, b in itertools.combinations(ARMS, 2):
            sa, sb = score[a], score[b]
            wins, losses = sa+TIE < sb, sb+TIE < sa
            # Capping at 1 is limited to this secondary paired contrast and
            # capped_mean. The primary metric and win counts remain uncapped.
            difference = np.minimum(sa, 1) - np.minimum(sb, 1)
            net = wins.astype(int) - losses.astype(int)
            pairs[a+" vs "+b] = dict(wins=int(wins.sum()), ties=int((~(wins|losses)).sum()),
                                    losses=int(losses.sum()), net_win_rate_ci=interval(net[boot].mean(1)),
                                    capped_mean_difference=float(difference.mean()),
                                    capped_mean_difference_ci=interval(difference[boot].mean(1)),
                                    median_difference_ci=interval(np.median(sa[boot], axis=1)
                                                                  - np.median(sb[boot], axis=1))
                                    if np.all(np.isfinite(sa)) and np.all(np.isfinite(sb)) else None)
        for j, name in enumerate(FAMILIES):
            families[name] = {a: float(np.median(s.reshape(nf, REPS)[j])) for a, s in score.items()}
        out[region] = dict(arms=arms, comparisons=pairs, family_medians=families)
    return out


def json_safe(x):
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (np.generic, np.ndarray)):
        return json_safe(x.tolist())
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return str(x)
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    dest = args.out
    dest.mkdir(exist_ok=False)
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                            capture_output=True, text=True).stdout
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    metadata = {"sha256": sha, "head": head, "tracked_status": status,
                "python": platform.python_version(), "numpy": np.__version__, "workers": args.workers,
                "solver_sources": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for base in (Path("rinko"), Path("src/rinko")) if base.exists()
                                   for p in sorted(base.rglob("*.py"))}}
    (dest/"run.json").write_text(json.dumps(metadata, indent=2)+"\n")
    results, trace, errors, diagnostics = [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (dest/"cases.csv").open("w") as stream:
        writer = None
        for i, (rows, records, exceptions, details) in enumerate(pool.map(run, range(len(FAMILIES)*REPS))):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            results.extend(rows)
            trace.extend(records)
            errors.extend(exceptions)
            diagnostics.extend(details)
            if exceptions:
                print("Case", i, "errors", exceptions, flush=True)
            if (i+1)%8 == 0:
                print(i+1, "completed", flush=True)
    with gzip.GzipFile(str(dest/"interventions.csv.gz"), "wb", mtime=0) as packed:
        with io.TextIOWrapper(packed, encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "arm", "index", "a", "b", "y1", "y2"])
            writer.writerows(trace)
    with (dest/"failures.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(r for r in results if r["failed"])
    summary = summarize(results)
    for name, obj in (("exceptions", errors), ("summary", summary), ("diagnostics", diagnostics)):
        (dest/(name+".json")).write_text(json.dumps(json_safe(obj), indent=2, allow_nan=False, default=str)+"\n")
    print(json.dumps(json_safe({r: v["arms"] for r, v in summary.items()}), indent=2))


if __name__ == "__main__":
    main()
