"""New equation families after the order-refit revision. Run python -B -m studies.order_holdout."""

import json
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from studies import dynamics_blind as b  # noqa: E402


def physical(model):
    """Extend the archive scorer to acceleration, including velocity basis terms."""
    if model["kind"] == "modal" or any(
        k != "product" for k in model.get("operators", ())
    ):
        return None
    d = len(model["names"])
    order = model["order"]
    unit = model["time_unit"]
    scale = np.asarray(model["scale"])
    obj = model["object"]
    weights = np.asarray(model["remainder"]) + np.outer(
        obj["coefficients"], obj["loadings"]
    )
    terms = {}
    for key, w in zip(model["basis"], weights, strict=True):
        poly = {(): w * scale / unit**order}
        for i in key:
            nxt = {}
            for p, c in poly.items():
                k = tuple(sorted((*p, i)))
                nxt[k] = nxt.get(k, 0.0) + c * (unit if i >= d else 1.0) / scale[i % d]
                if i < d:
                    nxt[p] = nxt.get(p, 0.0) - c * model["location"][i] / scale[i]
            poly = nxt
        for p, c in poly.items():
            terms[p] = terms.get(p, 0.0) + c
    return terms


def generate(seed):
    from scipy.integrate import solve_ivp

    rng = np.random.default_rng(seed)
    u = rng.uniform
    a, beta = u(0.91, 1.1), u(2.15, 2.35)
    configs = [
        (
            "reaction",
            1,
            0.0,
            {(): [a, 0], (0,): [-1 - beta, beta], (0, 0, 1): [1, -1]},
            [0.65, 2.8],
            [1.45, 1.8],
        ),
        (
            "recovery",
            1,
            0.008,
            {
                (): [u(0.25, 0.45), 0.1],
                (0,): [1, 0.23],
                (1,): [-1, -0.19],
                (0, 0, 0): [-u(0.29, 0.39), 0],
            },
            [-1.1, -0.51],
            [0.62, 0.18],
        ),
        (
            "anharmonic",
            2,
            0.0,
            {
                (0,): [-u(1.1, 1.5), 0.32],
                (1,): [0.32, -u(2.2, 2.6)],
                (2,): [-0.043, 0],
                (3,): [0, -0.025],
                (0, 0, 0): [-u(0.18, 0.31), 0],
            },
            [0.87, -0.41, 0.28, 0.62],
            [-0.37, 0.91, 0.51, -0.14],
        ),
        (
            "gyroscopic",
            2,
            0.003,
            {
                (0,): [-u(0.77, 0.9), 0],
                (1,): [0, -u(1.4, 1.75)],
                (2,): [-0.12, -0.32],
                (3,): [0.32, -0.06],
            },
            [0.58, -0.72, 0.22, 0.53],
            [-0.61, 0.62, -0.3, 0.82],
        ),
    ]
    n, h, dt = 180, 19, 0.065
    cases = {}
    for name, order, noise, coef, start, other in configs:
        force = b.field(coef)

        def rhs(t, y, order=order, force=force):
            return force(y) if order == 1 else np.r_[y[2:], force(y)]

        def observe(initial, m, rhs=rhs):
            t = np.arange(m) * dt
            sol = solve_ivp(
                rhs,
                [0, t[-1]],
                initial,
                t_eval=t,
                method="DOP853",
                atol=1e-13,
                rtol=1e-12,
            )
            assert sol.success
            return sol.y[:2].T

        x = observe(start, n + h)
        second = observe(other, 2 + h)
        sd = noise * x[:n].std(0)
        train = x[:n] + sd * rng.normal(size=(n, 2))
        cases[name] = dict(
            order=order,
            noise_fraction=noise,
            coef=[[list(k), v] for k, v in coef.items()],
            train=dict(t=(np.arange(n) * dt).tolist(), x=train.tolist()),
            pairs=dict(
                future=train[-2:].tolist(),
                transfer=(second[:2] + sd * rng.normal(size=(2, 2))).tolist(),
            ),
            truth=dict(future=x[n:].tolist(), transfer=second[2:].tolist()),
        )
    return cases


def evaluate(run, c):
    fit = run.get("fit", {})
    matched = fit.get("order") == c["order"]
    # No sensor rescaling here. Reuse the first-order scorer for trajectory errors.
    shadow = {**run, "fit": {}}
    b.score(
        shadow,
        c["train"],
        {k: np.asarray(v) for k, v in c["truth"].items()},
        {},
        np.ones(2),
    )
    structure = run["structure"] = dict(
        matched_order=matched, exact=False, parameters=False
    )
    if matched and fit.get("coefficients") is not None:
        ref, est = [
            {tuple(p): w for p, w in coeff}
            for coeff in [c["coef"], fit["coefficients"]]
        ]
        keys = sorted(set(ref) | set(est))
        r, e = [np.array([m.get(k, [0.0, 0.0]) for k in keys]) for m in (ref, est)]
        active = abs(r) > 1e-5
        exact = bool(np.array_equal(active, abs(e) > 1e-5))
        structure.update(
            exact=exact,
            parameters=exact
            and bool(np.allclose(r[active], e[active], rtol=0.1, atol=0)),
            relative_error=float(np.linalg.norm(r - e) / np.linalg.norm(r)),
        )


def main():
    if sys.argv[1:2] == ["--worker"]:
        b.canonical = physical
        return b.worker(*sys.argv[2:])
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else secrets.randbits(31)
    report = dict(
        seed=seed,
        study=b.digest(HERE),
        runner=b.digest(b.HERE),
        archive=b.OLD,
        cap=b.CAP,
        metrics="Chronological and second-state NRMSE divided by train SD. Macro errors capped at 10 including missing. Order and canonical support at 1e-5 required, parameters within 10%. STLSQ assumes order one.",
        cases=generate(seed),
        methods={},
    )
    b.HERE = HERE
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        archive = base / "archive.zip"
        subprocess.run(
            ["git", "archive", "--format=zip", "-o", str(archive), b.OLD, "rinko"],
            cwd=b.ROOT,
            check=True,
        )
        with zipfile.ZipFile(archive) as z:
            z.extractall(base / "ref")
        for method in ("archive", "current", "STLSQ"):
            runner = b.Runner(
                method, base / "ref" if method == "archive" else b.ROOT, base
            )
            stats = report["methods"][method] = dict(startups=runner.startups)
            try:
                if runner.start():
                    results = stats["results"] = {}
                    for name, c in report["cases"].items():
                        r = results[name] = runner.run(
                            c["train"],
                            {k: np.array(v) for k, v in c["pairs"].items()},
                            len(c["truth"]["future"]),
                        )
                        evaluate(r, c)
                        print(
                            method,
                            name,
                            r["structure"],
                            r.get("future", {}).get("nrmse"),
                            r.get("transfer", {}).get("nrmse"),
                            flush=True,
                        )
                    stats["summary"] = b.summary(results)
                    stats["summary"]["order"] = sum(
                        r["structure"]["matched_order"] for r in results.values()
                    )
                    print(method, stats["summary"], flush=True)
                else:
                    print(runner.startups)
            finally:
                runner.close()
            HERE.with_suffix(".json").write_text(
                json.dumps(report, allow_nan=False, indent=1) + "\n", encoding="utf-8"
            )


if __name__ == "__main__":
    main()
