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
FROZEN = "2bab38361f2d2da6b156f3f0637e4a645684c9d2"
ARMS = (
    "archive",
    "frozen",
    "no_constraints",
    "no_representation",
    "no_evolution",
    "default",
)
SCALES = {"different_scale": (0.01, 27.0)}
CORRECTED = HERE.with_name("algebra_corrected.json")
RATIOS = (1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0, -3.0, 1 / 3, -1 / 3)


def observed_coefficients(physical, scales):
    """If z_j=s_j*x_j, the coefficient on z^alpha in dz_j/dt is
    c_(alpha,j)*s_j / prod_i(s_i**alpha_i). Time is unchanged.
    """
    scale = np.asarray(scales, float)
    if scale.ndim != 1 or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid observation scale")
    observed = {}
    for term, values in physical.items():
        weights = np.asarray(values, float)
        if weights.shape != scale.shape:
            raise ValueError("Output coefficient shape mismatch")
        observed[term] = weights * scale / np.prod(scale[list(term)])
    return observed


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
        ("different_scale", coupled, ["m", "m"], SCALES["different_scale"], 0),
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
        yield tag, public, pairs, truth, observed_coefficients(coef, sc)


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
                # Never mix compact feature indices with the larger trial library.
                # An explicitly empty active list overrides any proposal log.
                features, links, source = extract_links(math, a, row)
                result = dict(
                    order=m.get("order"),
                    kind=m.get("kind"),
                    after=after,
                    features=features,
                    bindings=links,
                    binding_source=source,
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


def extract_links(math, audit, trial):
    if "bindings" in math:
        return math.get("features", []), math["bindings"], "math"
    if trial.get("ties") and trial.get("eligible", True):
        return (
            trial.get("features") or audit.get("features"),
            trial.get("constraints", []),
            "trial",
        )
    return [], [], "none"


def bound_pair(row, link, names):
    def lookup(pair):
        i, j = pair
        if type(i) is not int or type(j) is not int or i < 0 or not 0 <= j < len(names):
            raise ValueError("out of range")
        return power(row["features"][i], names), j

    p, q = lookup(link["dependent"]), lookup(link["base"])
    desc = row["after"]
    fitted = {}
    for f, w in zip(desc["features"], desc["coefficients"], strict=True):
        try:
            key = power(f, names)
        except ValueError:
            continue
        for j, c in enumerate(w):
            fitted[key, j] = fitted.get((key, j), 0.0) + c
    ratio = float(link["ratio"])
    if (
        p == q
        or not fitted[p]
        or not fitted[q]
        or not np.isclose(fitted[p], fitted[q] * ratio, rtol=1e-8, atol=0)
    ):
        raise ValueError("binding does not describe deployed coefficients")
    return p, q, ratio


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
    report = dict(
        true_numeric_pairs=len(pairs), correct=0, wrong=0, incomparable=0, filtered=0
    )
    hits = set()
    extras = set()
    seen = set()
    for link in row.get("bindings", []):
        if (
            link.get("status")
            not in (None, "候选", "accepted", "active", "adopted", "applied")
            or link.get("accepted") is False
        ):
            report["filtered"] += 1
            continue
        try:
            if row.get("order") != 1:
                raise ValueError("order")
            p, q, ratio = bound_pair(row, link, names)
        except (ValueError, IndexError, KeyError, TypeError, AttributeError):
            report["incomparable"] += 1
            continue
        pair = frozenset((p, q))
        if pair in seen:
            report["filtered"] += 1
            continue
        seen.add(pair)
        if (
            p in active
            and q in active
            and dimension(*p, units) == dimension(*q, units)
            and abs(active[p] / active[q] - ratio) < 1e-9
        ):
            report["correct"] += 1
            (hits if pair in pairs else extras).add(pair)
        else:
            report["wrong"] += 1
    report["direct_hits"] = len(hits)
    report["outside_hits"] = len(extras)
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


def summarize(scores):
    return dict(
        structure=sum(s["structure"] == "exact" for s in scores),
        parameters=sum(s["parameters"] is True for s in scores),
        **{
            k: sum(s["relations"].get(k, 0) for s in scores)
            for k in (
                "true_numeric_pairs",
                "direct_hits",
                "outside_hits",
                "wrong",
                "incomparable",
                "filtered",
            )
        },
    )


def rescore(tests):
    raw = HERE.with_suffix(".json").read_bytes()
    old = json.loads(raw)
    out = dict(
        original_sha256=sha256(raw).hexdigest(),
        previous_protocol=old["protocol"],
        arms={},
    )
    for arm, data in old["arms"].items():
        records = {}
        for tag, train, _, truth, coef in tests:
            case = old["cases"][tag]
            physical = {tuple(k): v for k, v in case["coef"]}
            assert (
                case["train_sha256"] == sha256(json.dumps(train).encode()).hexdigest()
            )
            assert all(np.array_equal(y, case["truth"][k]) for k, y in truth.items())
            assert all(
                np.array_equal(coef[k], v)
                for k, v in observed_coefficients(
                    physical, SCALES.get(tag, np.ones(len(train["names"])))
                ).items()
            )
            result = data["results"][tag]
            records[tag] = dict(
                previous=result["score"], corrected=score(result, train, truth, coef)
            )
        out["arms"][arm] = dict(
            scores=records,
            **{
                k: summarize([x[k] for x in records.values()])
                for k in ("previous", "corrected")
            },
        )
        print("rescore", arm, out["arms"][arm]["corrected"])
    return out


def save(report):
    CORRECTED.write_text(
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


def main():
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
        return
    tests = list(worlds())
    report = dict(
        seed=SEED,
        archive=OLD,
        frozen=FROZEN,
        protocol=sha256(HERE.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        scope="All coefficients and binding ratios in observed coordinates. Direct hits only among the original RATIOS. Other exact links separately counted. Trial proposals excluded unless selected, tied and verified against the deployed coefficients. First-order polynomial terms above 1e-5, parameter tolerance 10%. Repeated tasks, not new blind evidence.",
        original_ratios=RATIOS,
        rescore=rescore(tests),
        arms={},
        cases={
            tag: dict(
                names=train["names"],
                units=train["units"],
                scales=SCALES.get(tag, [1] * len(train["names"])),
                observed_coef=[[list(k), v] for k, v in c.items()],
                train_sha256=sha256(json.dumps(train).encode()).hexdigest(),
            )
            for tag, train, _, _, c in tests
        },
    )
    if "--rescore" in sys.argv:
        if CORRECTED.exists():
            report["arms"] = json.loads(CORRECTED.read_bytes())["arms"]
        save(report)
        return
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        archives = dict(archive=OLD, frozen=FROZEN)
        for label, commit in archives.items():
            archive = folder / (label + ".zip")
            run(
                [
                    "git",
                    "-c",
                    f"safe.directory={ROOT.as_posix()}",
                    "archive",
                    "--format=zip",
                    "-o",
                    str(archive),
                    commit,
                    "rinko",
                ],
                cwd=ROOT,
                check=True,
            )
            with zipfile.ZipFile(archive) as z:
                z.extractall(folder / label)
        for arm in ARMS:
            trial = report["arms"][arm] = bench(
                folder / arm if arm in archives else ROOT, arm, folder, tests
            )
            for tag, train, _, targets, coef in tests:
                row = trial["results"][tag]
                row["score"] = score(row, train, targets, coef)
            rows = list(trial["results"].values())
            trial["summary"] = summarize([r["score"] for r in rows])
            trial["summary"].update(
                seconds=sum(r["wall_s"] for r in rows),
                failures=sum("failure" in r for r in rows),
            )
            print(arm, trial["summary"], flush=True)
            save(report)


if __name__ == "__main__":
    main()
