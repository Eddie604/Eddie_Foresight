"""Prospective trajectory study, with a paired frozen checkout and a disjoint final split.

Run once at publication with python -B -m studies.outside_cases --final.
The old checkout is extracted from the local Git database, never downloaded.
"""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time
import zipfile

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["RINKO_LOCAL_MODEL"] = "off"
import numpy as np  # noqa: E402 - configure thread counts first
from scipy.integrate import solve_ivp  # noqa: E402

HERE = Path(__file__).resolve()
BASE = HERE.parent
ROOT = BASE.parent
PROTOCOL = BASE / "outside_protocol.json"
OLD = "12eb9bf"
MODES = {"clean": (1, 0.0), "sparse": (3, 0.0), "noisy": (1, 0.025), "both": (3, 0.025)}
FAMILIES = ("exchange", "quadratic", "independent", "elastic", "intervention")
HORIZON = 12
ASK = "只有这段时间序列，请建立所有变量的离散模型。"
NEXT = (
    "请只用最后两行启动原公式，联合递推接下来 12 步并输出所有变量。"
    "同时构造共享中间变量，推导连续方程，给出修正后的递推并比较两种方法的长期预测。"
)


def hash_file(path):
    data = path.read_bytes()
    if path.suffix in (".py", ".json"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def freeze():
    keys = [secrets.randbits(31) for _ in range(3)]
    if len(set(keys)) != 3:
        raise ValueError("seed collision")
    spec = dict(
        script=hash_file(HERE),
        original=subprocess.check_output(
            ["git", "rev-parse", OLD], cwd=ROOT, text=True
        ).strip(),
        development=keys[:1],
        final=keys[1:],
        families=FAMILIES,
        modes=MODES,
        n_dense=109,
        dt_dense=0.082,
        horizon=HORIZON,
        forecast="free-run from source. All targets are clean underlying states, except independent interventions. RMSE divided by source standard deviation per variable. Penalty = min(NRMSE,10); missing/invalid = 10. Report unpenalized errors too.",
        transfer="another trajectory of the SAME dynamics and grid, no adaptation. All methods get only its first two noisy rows. Forecast next H, no parameter refit. Different conditions use different dt and the same clean source span.",
        control="Hidden random intervention immediately after the end of observed rows. Do not assign deterministic structural recovery to this control.",
        recovery="Only ground-truth order qualifies. Undo learned scales/centers/time unit and expand products before comparison. Exact monomial support threshold 0.02 times maximum true absolute coefficient. Relative Frobenius parameter error on union of all terms, including false positives. Order mismatch or missing model fails both. Parameter recovery threshold 0.10.",
        methods=["persistence", "VAR2", "sparse_dynamics", "original", "modified"],
        professional="SINDy-style standardized polynomial library and sequentially thresholded least squares. Select derivative order, degree and relative pruning via inner rollout. No known true orders supplied.",
        split="Final seeds are for one post-development evaluation. Family forms and noise distributions overlap by design. Paired with the archived original checkout on identical inputs.",
    )
    with PROTOCOL.open("x", encoding="utf8") as f:
        json.dump(spec, f, indent=2)


def truth(family, rng):
    k = rng.uniform(0.7, 1.3)
    if family == "exchange":
        return 1, {(0,): [-0.14 * k, 0.37], (1,): [-0.68, -0.05 * k]}
    if family == "quadratic":
        return 1, {
            (0,): [-0.13, 0.71 * k],
            (1,): [-0.9, 0.03],
            (0, 1): [0.0, -0.19],
            (0, 0): [0.09, 0.0],
        }
    if family == "independent":
        return 2, {
            (0,): [-1.16 * k, 0.0],
            (1,): [0.0, -0.43],
            (2,): [-0.12, 0.0],
            (3,): [0.0, -0.04],
        }
    if family == "elastic":
        return 2, {
            (0,): [-1.45 * k, 0.36],
            (1,): [0.36, -1.12 * k],
            (2,): [-0.076, 0.0],
            (3,): [0.0, -0.055],
            (1, 1, 1): [0.0, -0.11],
        }
    return 1, {(0,): [0.0, 0.9], (1,): [-0.9, 0.0]}


def task(seed, family, mode):
    rng = np.random.default_rng(np.random.SeedSequence((seed, FAMILIES.index(family))))
    order, coefs = truth(family, rng)
    stride, noise = MODES[mode]
    dt = 0.082 * stride
    n = 108 // stride + 1

    def rhs(_, z):
        value = sum(np.array(c) * np.prod(z[list(p)]) for p, c in coefs.items())
        return value if order == 1 else np.r_[z[2:], value]

    def simulate(count):
        start = rng.uniform(-1.0, 1.0, order * 2)
        start[0] += np.sign(start[0]) * 0.4
        grid = np.arange(count) * dt
        out = solve_ivp(
            rhs,
            [0, grid[-1]],
            start,
            method="DOP853",
            t_eval=grid,
            rtol=1e-11,
            atol=1e-12,
        )
        if not out.success:
            raise RuntimeError(out.message)
        return out.y[:2].T.copy()

    src = simulate(n + HORIZON)
    target = simulate(2 + HORIZON)
    if family == "intervention":
        for a, j in [(src, n), (target, 2)]:
            a[j:] = rng.normal(0, 1, size=(HORIZON, 2))
    sd = src[:n].std(0)
    return (
        dt,
        src[:n] + rng.normal(size=(n, 2)) * noise * sd,
        src[n:],
        target[:2] + rng.normal(size=(2, 2)) * noise * sd,
        target[2:],
        order,
        coefs,
    )


def professional(x, dt, h):
    """Predeclared polynomial SINDy control, with independent code and forward integration."""

    def fit(a, order, degree, tau):
        mean = a.mean(0)
        sd = np.maximum(1e-9, a.std(0))
        z = (a - mean) / sd
        v = (z[2:] - z[:-2]) / (2 * dt)
        rate = v if order == 1 else (z[2:] - 2 * z[1:-1] + z[:-2]) / dt**2
        state = z[1:-1] if order == 1 else np.column_stack([z[1:-1], v])
        basis = [()] + [(0,), (1,)] + [(2,), (3,)] * (order - 1)
        for k in range(2, degree + 1):
            basis.extend(itertools.combinations_with_replacement(range(2), k))
        lib = np.column_stack([np.prod(state[:, term], axis=1) for term in basis])
        coeff = np.linalg.lstsq(lib, rate, rcond=1.0e-6)[0]
        for _ in range(5):
            for j in range(2):
                keep = abs(coeff[:, j]) > tau
                coeff[~keep, j] = 0
                if keep.any():
                    coeff[keep, j] = np.linalg.lstsq(
                        lib[:, keep], rate[:, j], rcond=1.0e-6
                    )[0]
        return dict(
            order=order,
            location=mean,
            scale=sd,
            time_unit=1.0,
            basis=basis,
            remainder=coeff,
            object=dict(coefficients=np.zeros(len(basis)), loadings=np.zeros(2)),
        )

    cut = len(x) - min(h, len(x) // 4)
    scores = []
    for spec in itertools.product((1, 2), (1, 2, 3), (0.0, 0.05, 0.2)):
        model = fit(x[:cut], *spec)
        p = integrate(model, x[cut - 2 : cut], dt, len(x) - cut)
        if p is not None:
            scores.append((metric(p, x[cut:], x[:cut]), spec))
    return fit(x, *min(scores)[1]) if scores else None


def physical(model):
    """Expand translated and rescaled coordinates, including the learned projection."""
    order = model["order"]
    unit = float(model["time_unit"])
    scale = np.asarray(model["scale"])
    loc = np.asarray(model["location"])
    shared = model["object"]
    weights = np.asarray(model["remainder"]) + np.outer(
        shared["coefficients"], shared["loadings"]
    )
    coeff = {}
    for powers, w in zip(model["basis"], weights, strict=True):
        acc = {(): w * scale / unit**order}
        for i in powers:
            shift = -loc[i] / scale[i] if i < 2 else 0.0
            slope = (1.0 if i < 2 else unit) / scale[i % 2]
            new = {}
            for p, c in acc.items():
                key = tuple(sorted((*p, i)))
                new[key] = new.get(key, 0.0) + slope * c
                new[p] = new.get(p, 0.0) + shift * c
            acc = new
        for p, c in acc.items():
            coeff[p] = coeff.get(p, 0.0) + c
    return coeff


def integrate(model, obs, dt, h):
    if model is None:
        return
    try:
        poly = physical(model)
        order = model["order"]
        ww = np.array(list(poly.values()))
        idx = [list(p) + [-1] * (3 - len(p)) for p in poly]
        if not idx or any(len(p) != 3 for p in idx):
            return
        i, j, k = np.array(idx).T

        def rhs(z):
            v = np.append(z, 1.0)
            r = (v[i] * v[j] * v[k]) @ ww
            return r if order == 1 else np.concatenate([z[2:], r])

        def step(z, d):
            a = rhs(z)
            b = rhs(z + 0.5 * d * a)
            c = rhs(z + 0.5 * d * b)
            return z + (d / 6.0) * (a + 2 * b + 2 * c + rhs(z + d * c))

        z = obs[-1].copy()
        with np.errstate(all="raise", under="ignore"):
            if order == 2:
                z = np.r_[z, (z - obs[0]) / dt]
                for _ in range(12):
                    err = step(z, -dt)[:2] - obs[0]
                    if np.max(abs(err)) < 1.0e-9:
                        break
                    z[2:] += err / dt
                if np.max(abs(step(z, -dt)[:2] - obs[0])) > 1e-4:
                    return
            rows = []
            for _ in range(h):
                z = step(z, dt)
                if np.max(abs(z)) > 1e8:
                    return
                rows.append(z[:2])
            return np.array(rows)
    except (ValueError, KeyError, IndexError, TypeError, ArithmeticError):
        return None


def recovery(model, order, coefs):
    r = dict(matched_order=False, support=False, parameters=False, error=None)
    if model is None:
        return r
    r.update(
        estimated_order=model.get("order"),
        shared_claim=model.get("object", {}).get("supported"),
    )
    if model.get("order") != order:
        return r
    r["matched_order"] = True
    est = physical(model)
    keys = sorted(set(est) | set(coefs))
    ref, a = [np.array([c.get(key, [0.0, 0.0]) for key in keys]) for c in (coefs, est)]
    tol = 0.02 * np.max(abs(ref))
    err = float(np.linalg.norm(ref - a) / np.linalg.norm(ref))
    r.update(
        error=err,
        parameters=err <= 0.1,
        support=bool(np.array_equal(abs(a) > tol, abs(ref) > tol)),
        estimated={str(k): v.tolist() for k, v in est.items()},
    )
    return r


def metric(pred, target, prefix):
    if pred is None or np.shape(pred) != target.shape or not np.all(np.isfinite(pred)):
        return
    return float(
        np.sqrt(
            np.mean(
                ((np.asarray(pred) - target) / np.maximum(prefix.std(0), 1.0e-8)) ** 2
            )
        )
    )


def arm(prefix, dt, h, other, desk):
    from rinko import rollout

    x = prefix
    question = (
        ASK
        + "\nt,X,Y\n"
        + "\n".join(f"{dt * i:.15g},{u:.15g},{v:.15g}" for i, (u, v) in enumerate(x))
    )
    start = time.perf_counter()
    record = {}
    forecast = {}
    models = {}
    try:
        first = desk.ask(question)
        history = [
            dict(role="user", text=question[:1200]),
            dict(role="assistant", text=first["answer"][:1600]),
        ]
        r = desk.ask(NEXT, history)
        ev = r["evidence"]
        record.update(
            checks=ev.get("checks"),
            plan=ev.get("plan"),
            seconds=time.perf_counter() - start,
        )
        for method, key in [("original", "forecast"), ("modified", "alternative")]:
            f = ev.get(key, {})
            if (
                f.get("status") == "complete"
                and np.shape(f.get("times")) == (h,)
                and np.allclose(f["times"], dt * np.arange(len(x), len(x) + h))
            ):
                forecast[method] = [f["rows"], None]
        m = ev.get("continuous")
        models["modified"] = m
        if m is not None and "modified" in forecast:
            forecast["modified"][1] = integrate(m, other, dt, h)
        programs = [first["evidence"]["models"][key]["program"] for key in ("X", "Y")]
        if "original" in forecast:
            f = rollout.predict(programs, other, [dt] * (h + 1))
            if f.get("status") == "complete":
                forecast["original"][1] = f["rows"]
    except Exception as exc:
        record.update(error=repr(exc), seconds=time.perf_counter() - start)
    start = time.perf_counter()
    design = np.column_stack([np.ones(len(x) - 2), x[1:-1], x[:-2]])
    weights = np.linalg.lstsq(design, x[2:], rcond=1.0e-9)[0]

    def var(seed):
        prev = list(seed)
        for _ in range(h):
            prev.append(np.r_[1.0, prev[-1], prev[-2]] @ weights)
        return np.array(prev[-h:])

    both = (x[-2:], other)
    forecast["VAR2"] = [var(p) for p in both]
    forecast["persistence"] = [np.tile(p[-1], (h, 1)) for p in both]
    record.update(linear_seconds=time.perf_counter() - start)
    start = time.perf_counter()
    m = professional(x, dt, h)
    models["sparse_dynamics"] = m
    forecast["sparse_dynamics"] = [integrate(m, p, dt, h) for p in both]
    record.update(professional_seconds=time.perf_counter() - start)
    return forecast, models, record


def evaluate(spec, seeds):
    from rinko.cognition import ResearchDesk

    rows = []
    for seed, family, mode in itertools.product(seeds, FAMILIES, MODES):
        dt, x, truth, init, dest, order, coefs = task(seed, family, mode)
        # Only observations, clock and horizon enter arm. Audit arrays remain outside it.
        pred, models, row = arm(x, dt, HORIZON, init, ResearchDesk())
        row.update(
            seed=seed,
            family=family,
            mode=mode,
            truth_order=order,
            truth_terms={str(k): c for k, c in coefs.items()},
            scores={},
        )
        for method in spec["methods"]:
            a, b = pred.get(method, (None, None))
            score = dict(source=metric(a, truth, x), transfer=metric(b, dest, x))
            if method in ("modified", "sparse_dynamics") and family != "intervention":
                try:
                    score["recovery"] = recovery(models.get(method), order, coefs)
                except (KeyError, ValueError, TypeError, IndexError) as exc:
                    score["recovery"] = dict(
                        error=None,
                        support=False,
                        parameters=False,
                        unavailable=repr(exc),
                    )
            row["scores"][method] = score
        rows.append(row)
    return dict(rows=rows, summary=aggregate(rows, spec["methods"]))


def aggregate(rows, methods):
    groups = {}
    for key in ["all", "deterministic", *FAMILIES, *MODES]:
        group = [
            r
            for r in rows
            if key in ("all", r["family"], r["mode"])
            or (key == "deterministic" and r["family"] != "intervention")
        ]
        result = {}
        for method in methods:
            raw = [r["scores"][method] for r in group]
            item = dict(n=len(group))
            for name in ["source", "transfer"]:
                item[name] = float(
                    np.mean(
                        [10.0 if a[name] is None else min(10.0, a[name]) for a in raw]
                    )
                )
                item[name + "_complete"] = sum(a[name] is not None for a in raw)
            recover = [a["recovery"] for a in raw if "recovery" in a]
            if recover:
                item.update(
                    scored=len(recover),
                    order=sum(bool(r.get("matched_order")) for r in recover),
                    support=sum(r["support"] for r in recover),
                    parameters=sum(r["parameters"] for r in recover),
                    shared_claims=sum(bool(r.get("shared_claim")) for r in recover),
                )
            result[method] = item
        groups[key] = result
    return groups


def run(spec, seeds, old):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if old:
            package = folder / "checkout.zip"
            subprocess.run(
                [
                    "git",
                    "archive",
                    "--format=zip",
                    "-o",
                    str(package),
                    spec["original"],
                    "rinko",
                ],
                cwd=ROOT,
                check=True,
            )
            with zipfile.ZipFile(package) as z:
                z.extractall(folder)
        runtime = folder if old else ROOT
        result = folder / "audit.json"
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(HERE),
                "--worker",
                str(runtime),
                str(result),
                *map(str, seeds),
            ],
            cwd=folder,
            check=True,
        )
        return json.loads(result.read_text(encoding="utf8"))


def main():
    arg = argparse.ArgumentParser()
    mode = arg.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--baseline", action="store_true")
    mode.add_argument("--final", action="store_true")
    mode.add_argument("--worker", nargs="+")
    cli = arg.parse_args()
    if cli.freeze:
        freeze()
        return
    spec = json.loads(PROTOCOL.read_text(encoding="utf8"))
    if hash_file(HERE) != spec["script"]:
        raise RuntimeError("Frozen evaluator changed")
    if cli.worker:
        runtime, result, *seeds = cli.worker
        sys.path.insert(0, runtime)
        import rinko

        if Path(rinko.__file__).resolve().parent.parent != Path(runtime).resolve():
            raise RuntimeError("Wrong runtime checkout")
        result = Path(result)
        output = evaluate(spec, list(map(int, seeds)))
        result.write_text(
            json.dumps(output, ensure_ascii=False, allow_nan=False), encoding="utf8"
        )
        return
    split = "final" if cli.final else "development"
    out = dict(
        split=split,
        protocol=hash_file(PROTOCOL),
        original=spec["original"],
        script=spec["script"],
    )
    out["archived"] = run(spec, spec[split], True)
    if cli.final:
        out["runtime"] = {
            str(p.relative_to(ROOT)): hash_file(p)
            for p in sorted((ROOT / "rinko").rglob("*"))
            if p.suffix in (".py", ".npz")
        }
        out["current"] = run(spec, spec[split], False)
    target = BASE / ("outside_final.json" if cli.final else "outside_baseline.json")
    target.write_text(
        json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )
    for k in ("archived", "current"):
        if k in out:
            print(k, out[k]["summary"]["all"], flush=True)


if __name__ == "__main__":
    main()
