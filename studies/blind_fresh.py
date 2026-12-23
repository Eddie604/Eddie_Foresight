"""A predeclared, synthetic black-box test. Run from the project root with

    python -m studies.blind_fresh --archive /path/to/Eddie_Foresight-Rinko.zip

Requires the original trusted distribution (its Python code runs separately).
The first results file is never overwritten. Use --output for a new path.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.integrate import solve_ivp

ARCHIVE = 'd5dc24e652c0c1875100e22c822ed97c59c0db36f7b9cf47b54555f945f6fa11'
SEEDS = (54287, 96671, 320237)
PHYSICS = ('quartic_link', 'tilted_mode', 'phase_sum', 'planar_drag',
           'lorentz', 'uncoupled', 'contact', 'modulated_field')
MATH = ('oblique_square', 'gaussian', 'mixed_wave', 'saturated_product',
        'dispersive', 'threshold', 'additive', 'different_features')


def physics(family, seed):
    rng = np.random.default_rng([75, PHYSICS.index(family), seed])
    k, l = rng.uniform(.65, 1.55, 2)
    a, b = rng.uniform(.32, .86, 2)
    dt = rng.uniform(.085, .115)

    def rhs(_, state):
        p, q, u, v = state
        force = np.array([-k*p - .054*u, -l*q - .077*v])
        if family == 'quartic_link':
            h = a*(q-p)**3
            force += [h, -h]
        elif family == 'tilted_mode':
            h = -a*(p+b*q)**3
            force += [h, b*h]
        elif family == 'phase_sum':
            force -= a*np.sin(p+q)
        elif family == 'planar_drag':
            force -= .35*a*np.hypot(u, v)*np.array([u, v])
        elif family == 'lorentz':
            force += [a*v, -a*u]
        elif family == 'uncoupled':
            force -= [a*p**3, b*q**3]
        elif family == 'contact':
            h = 4*a*max(p-q-.4, 0.)**1.5
            force += [-h, h]
        elif family == 'modulated_field':
            h = a*np.cos(3*p-2*b*q)
            force += [h*v, -h*u]
        else:
            raise ValueError(family)
        return [u, v, *force]

    def orbit(initial, n):
        t = np.arange(n)*dt
        sol = solve_ivp(rhs, (0., t[-1]), initial, t_eval=t,
                        method='DOP853', rtol=1e-11, atol=1e-13)
        assert sol.success
        return sol.y[:2].T

    first = orbit(rng.uniform(-1.15, 1.15, 4), 81)
    other = orbit(rng.choice([-1., 1.], 4)*rng.uniform(.55, 1.35, 4), 22)
    train = first[:61]
    # No hidden state or future labels go to either dynamics implementation.
    inputs = dict(t=(np.arange(61)*dt).tolist(), x=train.tolist(),
                  starts=[train[-2:].tolist(), other[:2].tolist()], dt=dt)
    return inputs, (first[61:], other[2:])


def ar2(x, starts):
    """Affine vector AR(2) fitted jointly to both position channels."""
    features = np.c_[np.ones(len(x)-2), x[:-2], x[1:-1]]
    coef = np.linalg.lstsq(features, x[2:], rcond=None)[0]
    forecasts = []
    for start in starts:
        rows = list(start)
        for _ in range(20):
            rows.append(np.r_[1., rows[-2], rows[-1]] @ coef)
        forecasts.append(rows[2:])
    return forecasts


def math_task(family, seed):
    rng = np.random.default_rng([913, MATH.index(family), seed])
    a, b = rng.uniform(.74, 1.53, 2)
    background = rng.uniform(-.48, .48, (3, 2))

    def truth(x):
        p, q = x.T
        base = np.c_[np.ones(len(x)), p, q] @ background
        if family == 'oblique_square':
            z = (p-b*q)**2
        elif family == 'gaussian':
            z = np.exp(-a*(p*p+q*q))
        elif family == 'mixed_wave':
            z = np.cos(a*p)*np.sin(b*q)
        elif family == 'saturated_product':
            z = np.tanh(a*p*q)
        elif family == 'dispersive':
            z = (p-q)/(1+b*(p-q)**2)
        elif family == 'threshold':
            z = np.maximum(p+b*q-.23, 0.)
        elif family == 'additive':
            return base + np.c_[a*p*p-q**3, q*q+b*p**3]
        elif family == 'different_features':
            return base + np.c_[a*p*q, np.cos(b*(p+q))]
        else:
            raise ValueError(family)
        return base + np.c_[a*z, -b*z]

    x = rng.uniform(-1., 1., (48, 2))
    if seed == SEEDS[1]:
        x[:, 1] = .92*x[:, 0] + .08*x[:, 1]
    noise = .01 if seed == SEEDS[2] else 0.
    y = truth(x) + rng.uniform(-noise, noise, x.shape)
    inside = rng.uniform(-1., 1., (256, 2))
    pool = rng.uniform(-2.5, 2.5, (2048, 2))
    shell = pool[np.abs(pool).max(axis=1) > 1.8][:256]
    assert shell.shape == inside.shape
    return x, y, noise, truth, (inside, shell), rng


def score(prediction, target):
    if prediction is None:
        return None
    guess = np.asarray(prediction, float)
    assert target.shape == guess.shape
    if not np.isfinite(guess).all():
        return None
    rmse = np.sqrt(np.mean((guess-target)**2, axis=0))
    return dict(rmse=float(np.sqrt(np.mean(rmse**2))),
                nrmse=float(np.sqrt(np.mean((rmse / target.std(axis=0))**2))))


def summarize(rows):
    out = {}
    for split in rows[0]['scores']:
        out[split] = {}
        for method in rows[0]['scores'][split]:
            entries = [r['scores'][split][method] for r in rows]
            errors = [np.inf if e is None else e['nrmse'] for e in entries]
            med = np.median(errors)
            out[split][method] = dict(n=len(rows), failures=entries.count(None),
                                      below_5pct=int(np.sum(np.array(errors) < .05)),
                                      median_nrmse=float(med) if np.isfinite(med) else None)
    return out


def forecast(case):
    from rinko.shared_dynamics import discover, simulate
    model = discover(np.asarray(case['t']), np.asarray(case['x']), ['p', 'q'])
    forecasts, errors = [], []
    for start in case['starts']:
        try:
            sim = simulate(model, np.asarray(start), np.full(21, case['dt']))
            rows = np.asarray(sim['rows'], float)
            if rows.shape != (20, 2) or not np.isfinite(rows).all():
                raise ValueError(f'invalid rollout shape or values {rows.shape}')
            forecasts.append(rows.tolist())
            errors.append(None)
        except Exception as exc:
            forecasts.append(None)
            errors.append(str(exc))
    return forecasts, errors


def archive_forecasts(path, cases):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError('archive does not match the supplied distribution')
    # Isolate module search path, only pass training positions and the two starts.
    worker = """
import sys, runpy, json
sys.path.insert(0, sys.argv[1])
run = runpy.run_path(sys.argv[2])['forecast']
results = [run(case) for case in json.load(sys.stdin)]
import rinko.shared_dynamics
assert rinko.shared_dynamics.__file__.startswith(sys.argv[1])
print(json.dumps(results, allow_nan=False))
"""
    res = subprocess.run([sys.executable, '-I', '-c', worker, str(path.resolve()),
                          str(Path(__file__).resolve())], input=json.dumps(cases),
                         text=True, stdout=subprocess.PIPE, check=True)
    return json.loads(res.stdout)


def run_physics(archive):
    keys = [(f, s) for f in PHYSICS for s in SEEDS]
    cases, targets = zip(*(physics(f, s) for f, s in keys))
    old = archive_forecasts(archive, cases)
    results = []
    for (family, seed), case, pair, (before, prior_errors) in zip(keys, cases, targets, old):
        after, errors = forecast(case)
        predictions = dict(archive=before, new=after, ar2=ar2(np.asarray(case['x']), case['starts']))
        scores = {name: {m: score(p[i], pair[i]) for m, p in predictions.items()}
                  for i, name in enumerate(('continuation', 'new_state'))}
        results.append(dict(family=family, seed=seed, scores=scores,
                            errors=dict(archive=prior_errors, new=errors)))
    return results


def prior_math(family, seed):
    """Archive receives only observations and oracle. Predict after fitting."""
    from rinko.response_rules import evolve, predict
    x, y, noise, truth, tests, _ = math_task(family, seed)
    rng = np.random.default_rng([843, MATH.index(family), seed])
    queries = []

    def oracle(a, b):
        p = np.array([[a, b]], float)
        queries.extend(p.tolist())
        return (truth(p) + rng.uniform(-noise, noise, p.shape))[0]

    model = evolve(x, y, oracle=oracle, bounds=[[-1.7, 1.7]]*2, epsilon=noise)
    return queries, [score(predict(model, points), truth(points)) for points in tests]


def archive_math(path):
    worker = """
import sys, runpy, json
sys.path.insert(0, sys.argv[1])
g = runpy.run_path(sys.argv[2])
results = [g['prior_math'](f,s) for f in g['MATH'] for s in g['SEEDS']]
import rinko.response_rules
assert rinko.response_rules.__file__.startswith(sys.argv[1])
print(json.dumps(results, allow_nan=False))
"""
    res = subprocess.run([sys.executable, '-I', '-c', worker, str(path.resolve()),
                          str(Path(__file__).resolve())], text=True,
                         stdout=subprocess.PIPE, check=True)
    return iter(json.loads(res.stdout))


def run_math(archive):
    from rinko.concepts import learn, predict
    old = archive_math(archive)
    results = []
    for family in MATH:
        for seed in SEEDS:
            x, y, noise, truth, tests, rng = math_task(family, seed)
            queries = []

            def oracle(points):
                p = np.array(points, float)
                assert p.ndim == 2 and p.shape[1] == 2 and (np.abs(p) <= 1.7+1e-12).all()
                queries.extend(p.tolist())
                return truth(p) + rng.uniform(-noise, noise, p.shape)

            passive = learn(x.copy(), y.copy(), noise=noise)
            active = learn(x.copy(), y.copy(), oracle=oracle, bounds=(-1.7, 1.7), noise=noise)
            random_x = rng.uniform(-1.7, 1.7, (len(queries), 2))
            random_y = truth(random_x) + rng.uniform(-noise, noise, random_x.shape)
            random = learn(np.vstack([x, random_x]), np.vstack([y, random_y]),
                           noise=noise) if queries else passive
            models = dict(additive=passive['baseline'], passive=passive, active=active,
                          random=random)
            scores = {key: {m: score(predict(model, points), truth(points))
                            for m, model in models.items()}
                      for key, points in zip(('inside', 'shell'), tests)}
            old_queries, old_scores = next(old)
            for split, value in zip(('inside', 'shell'), old_scores):
                scores[split]['archive'] = value
            results.append(dict(family=family, seed=seed, noise=noise,
                                archive_queries=old_queries,
                                correlated=seed == SEEDS[1], queries=queries, scores=scores))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).with_name('blind_fresh_first.json'))
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose an unused output path')
    import rinko.shared_dynamics
    import rinko.concepts
    files = [Path(__file__), Path(rinko.shared_dynamics.__file__), Path(rinko.concepts.__file__)]
    hashes = {p.name: hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
              for p in files}
    result = dict(sha256_lf=hashes, archive_sha256=ARCHIVE, numpy=np.__version__,
                  physics=run_physics(args.archive), math=run_math(args.archive))
    result['summary'] = {group: summarize(result[group]) for group in ('physics', 'math')}
    content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    with args.output.open('x', encoding='utf8') as handle:
        handle.write(content + '\n')
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
