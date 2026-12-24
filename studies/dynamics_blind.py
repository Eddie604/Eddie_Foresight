"""Precommitted dynamics study. Run python -B -m studies.dynamics_blind --final.

Worker fits on anonymous training channels only. Transfer initial conditions
arrive in a separate message after fit. Nothing here is a security sandbox.
"""

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
PROTOCOL = HERE.with_name("dynamics_blind_protocol.json")
OLD = "8b4a58154cab57f675e1b878d80462e9a88599ed"
CAP = 20
BOOT_CAP = 180
METHODS = ("archive", "current", "STLSQ", "pysindy", "pysr")


def digest(file):
    return hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def protocol(seed):
    return dict(
        seed=seed,
        code_sha256_lf=digest(HERE),
        reference=OLD,
        methods=METHODS,
        seconds_per_case=CAP,
        seconds_boot_and_warmup=BOOT_CAP,
        inputs="One trajectory. Only after fit, two final rows for each rollout and future time intervals. No labels, equation, constants, gradients, or domain hints.",
        evaluation="Per-channel RMSE and RMS normalized by training standard deviation on clean future and separate starting point. Raw failures kept. Capped macro average charges 10 per missing rollout, unavailable methods excluded.",
        recovery="Canonical physical polynomial coefficients. Support if |c| > 1e-5. Parameters if support exact and all true terms within 10%. Exact order required.",
        baseline="Cubic polynomial STLSQ and optional PySINDy use train-only derivative estimates, chronological rollout tuning. Optional PySR uses serial polynomial search over the same measured channels. Imports and toy warmup separately timed. No solver receives the true order. All external methods assume first-order.",
        documentation=[
            "https://pysindy.readthedocs.io/en/stable/generated/pysindy.SINDy.html",
            "https://github.com/MilesCranmer/PySR/blob/master/pysr/sr.py",
        ],
    )


def library(d, degree):
    return [
        p
        for k in range(degree + 1)
        for p in itertools.combinations_with_replacement(range(d), k)
    ]


def field(coef):
    powers = list(coef)
    inds = np.array(
        [list(p) + [-1] * (max(map(len, powers)) - len(p)) for p in powers], int
    )
    weights = np.array(list(coef.values()))
    return lambda y: np.prod(np.append(y, 1.0)[inds], axis=1) @ weights


def canonical(model):
    """Undo Rinko's state centering, amplitude normalization and time scaling."""
    if (
        model["order"] != 1
        or model["kind"] == "modal"
        or any(op != "product" for op in model.get("operators", ()))
    ):
        return None
    loc, scale = np.asarray(model["location"]), np.asarray(model["scale"])
    obj = model["object"]
    weights = np.array(model["remainder"]) + np.outer(
        obj["coefficients"], obj["loadings"]
    )
    out = {}
    for powers, w in zip(model["basis"], weights, strict=True):
        expanded = {(): w * scale / model["time_unit"]}
        for i in powers:
            new = {}
            for p, v in expanded.items():
                k = tuple(sorted((*p, i)))
                new[k] = new.get(k, 0.0) + v / scale[i]
                new[p] = new.get(p, 0.0) - v * loc[i] / scale[i]
            expanded = new
        for k, v in expanded.items():
            out[k] = out.get(k, 0.0) + v
    return out


def rollout(rhs, pair, dt, h):
    y = pair[-1].copy()
    rows = []
    with np.errstate(over="raise", invalid="raise"):
        for _ in range(h):
            a = rhs(y)
            b = rhs(y + 0.5 * dt * a)
            c = rhs(y + 0.5 * dt * b)
            y = y + dt * (a + 2 * b + 2 * c + rhs(y + dt * c)) / 6
            rows.append(y)
    return np.asarray(rows)


def samples(x, dt, smooth):
    if smooth:
        from scipy.signal import savgol_filter

        return (
            savgol_filter(x, 11, 5, deriv=k, delta=dt, axis=0)[5:-5] for k in [0, 1]
        )
    return x[2:-2], (x[:-4] - 8 * x[1:-3] + 8 * x[3:-1] - x[4:]) / (12 * dt)


def sparse(method, x, dt):
    """STLSQ on scaled channels. Select on contiguous suffix, then refit."""

    def fit(rows, degree, smooth, threshold):
        scale = np.maximum(rows.std(0), 1e-9)
        u, v = samples(rows / scale, dt, smooth)
        if method == "pysindy":
            import pysindy as ps

            model = ps.SINDy(
                feature_library=ps.PolynomialLibrary(degree=degree),
                optimizer=ps.STLSQ(threshold=threshold, alpha=1e-9, max_iter=20),
            )
            model.fit(u, t=float(dt), x_dot=v)
            terms = [
                tuple(np.repeat(np.arange(u.shape[1]), p))
                for p in model.feature_library.powers_
            ]
            weights = model.coefficients().T
        else:
            terms = library(u.shape[1], degree)
            mat = np.column_stack([u[:, p].prod(1) for p in terms])
            weights = np.linalg.lstsq(mat, v, rcond=1e-10)[0]
            for j, w in enumerate(weights.T):
                for _ in range(len(w)):
                    drop = (np.abs(w) < threshold) & (w != 0)
                    if not drop.any():
                        break
                    w[drop] = 0
                    keep = w != 0
                    if not keep.any():
                        break
                    w[keep] = np.linalg.lstsq(mat[:, keep], v[:, j], rcond=1e-10)[0]
        return {
            p: w * scale / np.prod(scale[list(p)])
            for p, w in zip(terms, weights, strict=True)
        }

    cut = len(x) - max(3, min(128, len(x) // 4))
    scores = []
    for spec in itertools.product(
        (1, 2, 3), (False, True), (0.0, 0.001, 0.01, 0.1, 0.5)
    ):
        try:
            coef = fit(x[:cut], *spec)
            pred = rollout(field(coef), x[cut - 2 : cut], dt, len(x) - cut)
            score = np.mean(((pred - x[cut:]) / np.maximum(x[:cut].std(0), 1e-9)) ** 2)
            if np.isfinite(score):
                scores.append((score, spec))
        except (ArithmeticError, np.linalg.LinAlgError):
            continue
    if not scores:
        raise ValueError("no finite inner rollout")
    spec = min(scores)[1]
    return fit(x, *spec), dict(selected=spec, attempts=30, valid=len(scores))


def symbolic(x, dt, warm):
    from pysr import PySRRegressor
    import sympy

    scale = np.maximum(x.std(0), 1.0e-9)
    u, v = samples(x / scale, dt, False)
    d = x.shape[1]
    cols = [f"x{i}" for i in range(d)]
    options = dict(
        binary_operators=["+", "-", "*"],
        unary_operators=[],
        populations=5,
        niterations=1 if warm else 80,
        maxsize=25,
        precision=64,
        random_state=893,
        deterministic=True,
        progress=False,
        verbosity=0,
        timeout_in_seconds=CAP * 0.75 / d,
    )
    if "parallelism" in PySRRegressor().get_params():
        options["parallelism"] = "serial"
    else:
        options.update(procs=0, multithreading=False)
    terms = {}
    equations = []
    for j in range(d):
        sr = PySRRegressor(**options)
        sr.fit(u, v[:, j], variable_names=cols)
        eq = sr.sympy()
        equations.append(str(eq))
        symbols = {str(v): v for v in eq.free_symbols}
        for powers, value in sympy.Poly(
            eq, *(symbols.get(c, sympy.Symbol(c)) for c in cols)
        ).terms():
            p = tuple(np.repeat(np.arange(d), powers))
            terms.setdefault(p, np.zeros(d))[j] = (
                float(value) * scale[j] / np.prod(scale[list(p)])
            )
    return terms, dict(normalized_equations=equations, channel_scales=scale.tolist())


def fit_model(method, x, t, warm=False):
    dt = t[1] - t[0]
    if method in ("archive", "current"):
        from rinko.shared_dynamics import discover, simulate

        model = discover(t, x, [f"x{i}" for i in range(x.shape[1])])

        def predict(pair, h):
            trace = simulate(model, pair, [dt] * (h + 1))
            if trace["status"] != "complete":
                raise ValueError(trace["status"])
            return np.array(trace["rows"])

        audit = model.get("audit") or {}
        meta = dict(
            order=model["order"],
            kind=model["kind"],
            audit={
                s: {k: audit[s].get(k) for k in ("terms", "parameters", "cost")}
                for s in ("before", "after")
                if isinstance(audit.get(s), dict)
            },
        )
        coef = canonical(model)
    else:
        coef, meta = (
            symbolic(x, dt, warm) if method == "pysr" else sparse(method, x, dt)
        )
        meta["order"] = 1
        rhs = field(coef)

        def predict(pair, h):
            return rollout(rhs, pair, dt, h)

    meta["coefficients"] = (
        None
        if coef is None
        else [[list(map(int, k)), v.tolist()] for k, v in coef.items() if np.any(v)]
    )
    return predict, meta


def send(msg):
    print(
        "\n@RESULT " + json.dumps(msg, allow_nan=False, default=lambda v: v.tolist()),
        flush=True,
    )


def worker(method, root):
    sys.path.insert(0, root)
    try:
        info = dict(python=sys.version.split()[0], numpy=np.__version__)
        if method in ("pysr", "pysindy"):
            info[method] = importlib.metadata.version(method)
        u = np.arange(48) * 0.03
        fit_model(method, np.column_stack([np.cos(u), np.sin(u)]), u, True)
        if method in ("current", "archive"):
            from rinko import shared_dynamics

            assert (
                Path(shared_dynamics.__file__)
                .resolve()
                .is_relative_to(Path(root).resolve())
            )
            info["source"] = digest(Path(shared_dynamics.__file__))
        send(info)
    except Exception as exc:
        send(
            dict(
                failure=type(exc).__name__
                + ": "
                + str(exc)[:180]
                .replace(str(Path.home()), "<home>")
                .replace(str(ROOT), "<root>")
            )
        )
        return
    for line in sys.stdin:
        data = json.loads(line)
        started = time.perf_counter()
        cpu = time.process_time()
        try:
            if "x" in data:
                fn, reply = fit_model(method, np.array(data["x"]), np.array(data["t"]))
            else:
                pred = fn(np.array(data["pair"]), data["steps"])
                if (
                    pred.shape != (data["steps"], len(data["pair"][0]))
                    or not np.isfinite(pred).all()
                ):
                    raise ValueError("invalid trajectory")
                reply = dict(rows=pred.tolist())
            reply.update(
                seconds=time.perf_counter() - started, cpu=time.process_time() - cpu
            )
            send(reply)
        except Exception as exc:
            send(
                dict(
                    failure=type(exc).__name__
                    + ": "
                    + str(exc)[:140]
                    .replace(str(Path.home()), "<home>")
                    .replace(str(ROOT), "<root>"),
                    seconds=time.perf_counter() - started,
                    cpu=time.process_time() - cpu,
                )
            )


class Runner:
    def __init__(self, method, root, work):
        self.method = method
        self.root = root
        self.work = work
        self.proc = None
        self.startups = []

    def receive(self, msg, timeout):
        p = self.proc
        timer = threading.Timer(max(0, timeout), p.kill)
        timer.start()
        try:
            if msg is not None:
                p.stdin.write(json.dumps(msg) + "\n")
                p.stdin.flush()
            for line in p.stdout:
                if line.startswith("@RESULT "):
                    return json.loads(line[8:])
            raise RuntimeError("timeout" if not timer.is_alive() else "worker exited")
        finally:
            timer.cancel()

    def start(self):
        start = time.perf_counter()
        env = os.environ.copy()
        for key in (
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "JULIA_NUM_THREADS",
        ):
            env[key] = "1"
        if env.get("PYTHONPATH"):
            env["PYTHONPATH"] = os.pathsep.join(
                str(Path(s).resolve()) for s in env["PYTHONPATH"].split(os.pathsep) if s
            )
        self.proc = subprocess.Popen(
            [sys.executable, "-B", str(HERE), "--worker", self.method, str(self.root)],
            cwd=self.work,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            info = self.receive(None, BOOT_CAP)
        except (RuntimeError, OSError) as exc:
            info = dict(failure=str(exc))
        info["seconds"] = time.perf_counter() - start
        self.startups.append(info)
        return "failure" not in info

    def run(self, train, pairs, steps):
        if self.proc.poll() is not None and not self.start():
            return dict(failure="restart failed", wall=0)
        start = time.perf_counter()
        out = {}
        try:
            out["fit"] = self.receive(train, CAP)
            if "failure" not in out["fit"]:
                for k, pair in pairs.items():
                    out[k] = self.receive(
                        dict(pair=pair.tolist(), steps=steps),
                        CAP - (time.perf_counter() - start),
                    )
        except (RuntimeError, OSError) as exc:
            out["failure"] = str(exc)
            self.proc.wait(timeout=5)
        out["wall"] = time.perf_counter() - start
        return out

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc.stdout.close()


def worlds(seed):
    from scipy.integrate import solve_ivp

    rng = np.random.default_rng(seed)

    def emit(key, coefs, first, other, n, dt, h, noise=0, scales=None):
        if scales is None:
            scales = np.ones(len(first))
        rhs = field(coefs)

        def trace(start, length):
            ts = np.arange(length) * dt
            sol = solve_ivp(
                lambda t, y: rhs(y),
                [0, ts[-1]],
                start,
                t_eval=ts,
                method="DOP853",
                atol=1e-13,
                rtol=1e-12,
            )
            if not sol.success:
                raise RuntimeError(sol.message)
            return sol.y.T * scales

        a = trace(first, n + h)
        b = trace(other, 2 + h)
        sigma = a[:n].std(0) * noise
        x = a[:n] + rng.normal(size=a[:n].shape) * sigma
        other_pair = b[:2] + rng.normal(size=b[:2].shape) * sigma
        train = dict(t=(dt * np.arange(n)).tolist(), x=x.tolist())
        return (
            key,
            train,
            dict(future=x[-2:], transfer=other_pair),
            dict(future=a[n:], transfer=b[2:]),
            coefs,
            np.array(scales),
        )

    lor = {
        (0,): [-10, 28, 0],
        (1,): [10, -1, 0],
        (2,): [0, 0, -8 / 3],
        (0, 2): [0, -1, 0],
        (0, 1): [0, 0, 1],
    }
    yield emit("lorenz", lor, [1.2, -0.8, 4.0], [-6, -9, 22], 460, 0.01, 32)
    hopf = {
        (0,): [0.37, 1.81],
        (1,): [-1.81, 0.37],
        (0, 0, 0): [-0.43, 0],
        (0, 1, 1): [-0.43, 0],
        (0, 0, 1): [0, -0.43],
        (1, 1, 1): [0, -0.43],
    }
    yield emit("cubic", hopf, [0.21, 0.16], [-0.7, 1.1], 256, 0.04, 24)
    yield emit(
        "cubic_scaled",
        hopf,
        [0.21, 0.16],
        [-0.7, 1.1],
        256,
        0.04,
        24,
        scales=[0.008, 370.0],
    )
    dense = {
        p: rng.choice([-1, 1], size=3) * rng.uniform(0.035, 0.18, size=3)
        for p in library(3, 2)
    }
    for k, row in enumerate(
        [[-0.21, -1.4, 0.42], [1.4, -0.17, -0.61], [-0.42, 0.61, -0.15]]
    ):
        dense[k,] = np.array(row)
    yield emit("dense", dense, [0.76, -0.35, 0.32], [-0.65, 0.68, 0.2], 300, 0.035, 27)
    yield emit(
        "dense_noisy",
        dense,
        [0.76, -0.35, 0.32],
        [-0.65, 0.68, 0.2],
        300,
        0.035,
        27,
        noise=0.015,
    )
    weak = {(0,): [-0.18, 0.72], (1,): [-1.2, -0.18], (0, 0): [0, 0.004]}
    yield emit("small_force", weak, [1.7, 0.58], [25.0, -6.0], 240, 0.045, 32)
    # Withholding the order as well as terms tests library misspecification.
    extra = {(0,): [-0.09, 0.84], (1,): [-1.1, -0.1], (0, 0, 0, 0): [0, 0.26]}
    yield emit("outside_cubic", extra, [0.81, -0.44], [-1.18, -0.65], 220, 0.05, 24)


def score(run, train, truth, coefs, scales):
    fit = run.get("fit", {})
    est = fit.get("coefficients")
    structure = dict(exact=False, parameters=False)
    if est is not None:
        learned = {
            tuple(p): np.asarray(v) * np.prod(scales[p]) / scales for p, v in est
        }
        keys = sorted(set(learned) | set(coefs))
        ref, out = [
            np.array([m.get(k, np.zeros(len(scales))) for k in keys])
            for m in (coefs, learned)
        ]
        support = abs(ref) > 1e-5
        pred = abs(out) > 1e-5
        exact = bool(np.array_equal(support, pred))
        structure.update(
            exact=exact,
            extra=int((pred & ~support).sum()),
            missing=int((support & ~pred).sum()),
            parameters=exact
            and bool(np.allclose(ref[support], out[support], rtol=0.1, atol=0)),
            relative_error=float(np.linalg.norm(out - ref) / np.linalg.norm(ref)),
        )
    scale = np.asarray(train["x"]).std(0)
    for k, y in truth.items():
        part = run.get(k, {})
        if "rows" in part:
            diff = np.array(part["rows"]) - y
            part.update(
                rmse=np.sqrt((diff**2).mean(0)).tolist(),
                nrmse=float(np.sqrt(np.mean((diff / scale) ** 2))),
            )
    run["structure"] = structure


def summary(items):
    n = len(items)
    return dict(
        cases=n,
        cost_seconds=sum(r["wall"] for r in items.values()),
        structure=sum(r["structure"]["exact"] for r in items.values()),
        parameters=sum(r["structure"]["parameters"] for r in items.values()),
        **{
            k: dict(
                failed=sum("rows" not in r.get(k, {}) for r in items.values()),
                capped=sum(
                    min(10.0, r.get(k, {}).get("nrmse", 10.0)) for r in items.values()
                )
                / n,
            )
            for k in ("future", "transfer")
        },
    )


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--worker", nargs=2)
    mode.add_argument("--final", action="store_true")
    mode.add_argument(
        "--sanity",
        action="store_true",
        help="archived and independent solver on Lorenz only",
    )
    args = parser.parse_args()
    if args.worker:
        return worker(*args.worker)
    if args.freeze:
        with PROTOCOL.open("x", encoding="utf-8") as f:
            json.dump(protocol(secrets.randbits(31)), f, indent=2)
            f.write("\n")
        return
    if args.final:
        frozen = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        if json.loads(json.dumps(protocol(frozen["seed"]))) != frozen:
            raise ValueError("protocol mismatch")
        cases = list(worlds(frozen["seed"]))
        methods = METHODS
    else:
        cases = [next(worlds(0))]
        methods = ("archive", "STLSQ")
    report = dict(
        protocol=digest(PROTOCOL) if args.final else None,
        cases={
            name: dict(
                input_hash=hashlib.sha256(
                    json.dumps(
                        [train, {k: v.tolist() for k, v in pairs.items()}]
                    ).encode()
                ).hexdigest(),
                n=len(train["t"]),
                dt=train["t"][1],
                noise_std_fraction=0.015 if name == "dense_noisy" else 0,
                scales=scales.tolist(),
                truth={k: y.tolist() for k, y in truth.items()},
                coefficients=[[list(k), list(v)] for k, v in coef.items()],
            )
            for name, train, pairs, truth, coef, scales in cases
        },
        methods={},
    )
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        archive = base / "archive.zip"
        subprocess.run(
            ["git", "archive", "--format=zip", "-o", str(archive), OLD, "rinko"],
            cwd=ROOT,
            check=True,
        )
        with zipfile.ZipFile(archive) as z:
            z.extractall(base / "ref")
        for method in methods:
            run = Runner(method, base / "ref" if method == "archive" else ROOT, base)
            stats = report["methods"][method] = dict(startups=run.startups)
            try:
                if run.start():
                    results = stats["results"] = {}
                    for name, train, pairs, truth, coef, scales in cases:
                        item = run.run(train, pairs, len(truth["future"]))
                        score(item, train, truth, coef, scales)
                        results[name] = item
                    stats["summary"] = summary(results)
                else:
                    stats["unavailable"] = True
            finally:
                run.close()
            print(
                method,
                stats["summary"] if "summary" in stats else run.startups,
                flush=True,
            )
            if args.final:
                HERE.with_suffix(".json").write_text(
                    json.dumps(report, allow_nan=False, indent=1) + "\n",
                    encoding="utf-8",
                )


if __name__ == "__main__":
    main()
