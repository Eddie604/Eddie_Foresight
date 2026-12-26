"""Private-process holdout for constraints and representation changes. No target feedback."""

from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import nullcontext
from itertools import combinations_with_replacement, combinations
from hashlib import sha256
from subprocess import Popen, PIPE, run
from time import perf_counter, process_time
import sys
import zipfile
import json
import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
OLD = "75f61fd681d76db256b958ab82fa94ca88971cf0"
SEED = 549084
ARMS = ("archive", "no_constraints", "no_representation", "default")
RATIOS = (1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0, -3.0, 1 / 3, -1 / 3)


def worlds():
    from scipy.integrate import solve_ivp

    rng = np.random.default_rng(SEED)
    damp = rng.uniform(0.055, 0.13)
    freq = rng.uniform(0.96, 1.47)
    v = rng.uniform(0.057, 0.11)
    coupled = {(0,): [-damp, freq], (1,): [-freq, -damp], (0, 1): [v, -v]}
    close = {
        (0,): [-damp, freq],
        (1,): [-freq * 1.003, -damp * 0.997],
        (0, 1): [v, -v * 1.004],
    }
    weak = {(0,): [-0.154, 1.22], (1,): [-0.87, -0.24], (1, 1): [0.0024, 0]}
    cascade = {
        (0,): [-0.154, 0.61, 0],
        (1,): [-0.61, -0.09, 0.812],
        (2,): [0, -0.812, -0.18],
        (1, 2): [0.087, 0, -0.087],
        (0, 2): [0, -0.079, 0],
    }
    dense = {
        k: rng.uniform(-0.064, 0.064, 2)
        for p in range(4)
        for k in combinations_with_replacement(range(2), p)
    }
    dense[(0,)] = [-0.1703, 0.942]
    dense[(1,)] = [-1.16, -0.089]
    for tag, coef, units, scales, noise in [
        ("shared", coupled, ["m", "m"], [1.0, 1.0], 0),
        ("different_scale", coupled, ["m", "m"], [0.01, 27.0], 0),
        ("almost", close, ["m", "m"], [1.0, 1.0], 0),
        ("almost_noisy", close, ["m", "m"], [1.0, 1.0], 0.002),
        ("dimension_mismatch", coupled, ["m", "kg"], [1.0, 1.0], 0),
        ("dense", dense, ["1", "1"], [1.0, 1.0], 0),
        ("weak", weak, ["1", "1"], [1.0, 1.0], 0),
        ("cascade", cascade, ["m"] * 3, [1.0] * 3, 0.0008),
    ]:
        n, h, dt = 267, 32, 0.046
        d = len(scales)
        sc = np.array(scales)

        def series(start, N):
            def rate(t, x):
                return sum(
                    np.asarray(val) * np.prod(x[list(k)]) for k, val in coef.items()
                )

            grid = np.arange(N) * dt
            sol = solve_ivp(
                rate,
                (0, grid[-1]),
                start,
                t_eval=grid,
                method="DOP853",
                rtol=2e-12,
                atol=2e-14,
            )
            assert sol.success and len(sol.t) == N
            return sol.y.T * sc

        y = series([0.97, -0.67, 0.36][:d], n + h)
        initial = [-1.5, 1.4, -0.6][:d] if tag != "weak" else [7.0, -12.0]
        z = series(initial, h + 2)
        train = y[:n].copy()
        train += rng.normal(size=train.shape) * noise * train.std(0)
        public = dict(
            t=(np.arange(n) * dt).tolist(),
            x=train.tolist(),
            units=units,
            names=list("UVW")[:d],
        )
        pairs = dict(
            future=train[-2:].tolist(), fresh=z[:2].tolist(), steps=[dt] * (h + 1)
        )
        truth = dict(future=y[n:], fresh=z[2:])
        yield tag, public, pairs, truth, coef


def emit(msg):
    print(
        "@score " + json.dumps(msg, allow_nan=False, default=lambda x: x.tolist()),
        flush=True,
    )


def worker(root, arm):
    sys.path.insert(0, root)
    from rinko import shared_dynamics as sd

    assert Path(sd.__file__).resolve().parent == Path(root) / "rinko"
    if arm.startswith("no_"):
        from rinko.math_options import switches
    emit(dict(python=sys.version.split()[0], numpy=np.__version__))
    for line in sys.stdin:
        data = json.loads(line)
        start, cpu = perf_counter(), process_time()
        try:
            context = (
                switches(**{arm[3:]: False}) if arm.startswith("no_") else nullcontext()
            )
            with context:
                m = sd.discover(**data)
                a = m.get("audit", {})
                after = a.get("after", {})
                chosen = a.get("selected")
                row = a["trials"][chosen] if isinstance(chosen, int) else {}
                math = m.get("math") or {}
                features = (
                    math.get("features") or row.get("features") or a.get("features")
                )
                links = math.get("bindings") or (
                    row.get("constraints", []) if row.get("ties") else []
                )
                result = dict(
                    order=m.get("order"),
                    kind=m.get("kind"),
                    after=after,
                    features=features,
                    bindings=links,
                    selected=chosen,
                    fit_s=perf_counter() - start,
                    cpu_s=process_time() - cpu,
                )
                emit(result)
                pairs = json.loads(input())
                start = perf_counter()
                paths = {}
                for key in ("future", "fresh"):
                    sim = sd.simulate(m, pairs[key], pairs["steps"])
                    paths[key] = dict(rows=sim["rows"], status=sim["status"])
                emit(dict(prediction_s=perf_counter() - start, paths=paths))
        except Exception as exc:
            emit(dict(failure=repr(exc), seconds=perf_counter() - start))


def receive(proc):
    for line in proc.stdout:
        if line.startswith("@score "):
            return json.loads(line[7:])
    raise RuntimeError("worker exited")


def bench(root, arm, db, tests):
    start = perf_counter()
    with Popen(
        [sys.executable, "-I", "-B", str(HERE), "--worker", str(root), arm],
        cwd=db,
        stdin=PIPE,
        stdout=PIPE,
        text=True,
        encoding="utf8",
        errors="replace",
    ) as proc:
        report = receive(proc)
        report.update(startup_s=perf_counter() - start, results={})
        for tag, train, pairs, *_ in tests:
            start = perf_counter()
            proc.stdin.write(json.dumps(train) + "\n")
            proc.stdin.flush()
            fit = receive(proc)
            if "failure" not in fit:
                proc.stdin.write(json.dumps(pairs) + "\n")
                proc.stdin.flush()
                fit.update(receive(proc))
            fit["wall_s"] = perf_counter() - start
            report["results"][tag] = fit
        proc.stdin.close()
    return report


def power(label, names):
    if label in ("", "1"):
        return ()
    parts = label.split("*")
    if not all(v in names for v in parts):
        raise ValueError("noncanonical feature")
    return tuple(sorted(names.index(k) for k in parts))


def dimension(k, j, units):
    counts = {}
    for i, sign in [(j, 1)] + [(i, -1) for i in k]:
        if units[i] != "1":
            counts[units[i]] = counts.get(units[i], 0) + sign
    return {u: c for u, c in counts.items() if c}


def relations(row, train, coef):
    names, units = train["names"], train["units"]
    active = {
        (k, j): float(v)
        for k, values in coef.items()
        for j, v in enumerate(values)
        if abs(v) > 1e-5
    }
    pairs = set()
    for p, q in combinations(active, 2):
        if dimension(*p, units) == dimension(*q, units) and any(
            abs(active[p] / active[q] - r) < 1e-9 for r in RATIOS
        ):
            pairs.add(frozenset([p, q]))
    report = dict(true_numeric_pairs=len(pairs), correct=0, wrong=0, incomparable=0)
    if row.get("order") != 1:
        report["incomparable"] = len(row.get("bindings", []))
        return report
    hits = set()
    for binding in row.get("bindings", []):
        if binding.get("status") in ("量纲冲突", "分块不稳"):
            continue
        try:

            def key(pair):
                k, j = pair
                return power(row["features"][k], names), j

            p, q = key(binding["dependent"]), key(binding["base"])
            ratio = binding["ratio"]
            if (
                p != q
                and p in active
                and q in active
                and dimension(*p, units) == dimension(*q, units)
                and abs(active[p] / active[q] - ratio) < 1e-9
            ):
                report["correct"] += 1
                hits.add(frozenset([p, q]))
            else:
                report["wrong"] += 1
        except (ValueError, IndexError, KeyError, TypeError, AttributeError):
            report["incomparable"] += 1
    report["direct_hits"] = len(hits)
    return report


def score(row, train, targets, coef):
    stats = dict(
        relations=relations(row, train, coef), structure="incomparable", parameters=None
    )
    scale = np.array(train["x"]).std(0)
    for k, y in targets.items():
        prediction = np.asarray(row.get("paths", {}).get(k, {}).get("rows", []))
        if prediction.shape == y.shape:
            stats[k] = float(np.sqrt(np.mean(((prediction - y) / scale) ** 2)))
        else:
            stats[k] = None
    after = row.get("after", {})
    if row.get("order") != 1:
        return stats
    try:
        result = {}
        for f, w in zip(after["features"], after["coefficients"], strict=True):
            p = power(f, train["names"])
            result[p] = result.get(p, 0.0) + np.asarray(w)
        keys = sorted(set(coef) | set(result))
        ref, pred = (
            np.array([a.get(k, np.zeros_like(scale)) for k in keys])
            for a in (coef, result)
        )
        active = abs(ref) > 1e-5
        match = bool(np.array_equal(active, abs(pred) > 1e-5))
        stats.update(
            structure="exact" if match else "mismatch",
            parameters=bool(
                match and np.allclose(ref[active], pred[active], rtol=0.1, atol=0)
            ),
            relative_error=float(np.linalg.norm(ref - pred) / np.linalg.norm(ref)),
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    return stats


def main():
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
        return
    tests = list(worlds())
    report = dict(
        seed=SEED,
        archive=OLD,
        protocol=sha256(HERE.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        scope="Per-channel train-SD NRMSE for original and unseen initial state. Structure: first-order product supports above 1e-5 in observed units, parameters within 10%. Numeric direct bindings require exact ratio in true units and compatible dimensions. No causal inference. Other representations are incomparable. One run per arm, startup separate. Repeated units/noise variants are not independent.",
        cases={
            tag: dict(
                names=train["names"],
                units=train["units"],
                coef=[[list(k), v] for k, v in c.items()],
                train_sha256=sha256(json.dumps(train).encode()).hexdigest(),
                truth=targets,
            )
            for tag, train, _, targets, c in tests
        },
        arms={},
    )
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        archive = folder / "old.zip"
        run(
            [
                "git",
                "-c",
                f"safe.directory={ROOT.as_posix()}",
                "archive",
                "--format=zip",
                "-o",
                str(archive),
                OLD,
                "rinko",
            ],
            cwd=ROOT,
            check=True,
        )
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder / "archive")
        for arm in ARMS:
            trial = report["arms"][arm] = bench(
                folder / "archive" if arm == "archive" else ROOT, arm, folder, tests
            )
            for tag, train, _, targets, c in tests:
                row = trial["results"][tag]
                row["score"] = score(row, train, targets, c)
                print(
                    arm,
                    tag,
                    row["score"]["structure"],
                    row["score"]["relations"],
                    row.get("failure", ""),
                    flush=True,
                )
    HERE.with_suffix(".json").write_text(
        json.dumps(
            report,
            indent=1,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda x: x.tolist(),
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
