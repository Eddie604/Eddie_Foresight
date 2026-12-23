"""Post-hoc evaluation of signal detection and paired selection on existing formulas.
No second-stage decision uses the outer test values, and no Rinko source changes."""

import json, sys
from pathlib import Path
from formulas import *
from rinko.science.ast_dsl import expr_from_dict
from rinko.science.physics import estimate_noise_variance


def rows(root, k):
    return [json.loads(l) for l in (root / (k + ".jsonl")).read_text().splitlines()]


def decide(r, ys, trainmean):
    pred = np.array(r["inside"]["pred"])
    ratio = float(np.mean((pred - ys) ** 2) / np.mean((ys - trainmean) ** 2))
    return dict(ratio=ratio, accept=bool(r["claimed"] and ratio < 0.95**2))


def signals(root):
    for i in range(12):
        rng = np.random.default_rng([762, i])
        u = rng.uniform(0.1, 2, (128, 2))
        y = rng.normal(4, 1, 128)
        j = rng.uniform(0.1, 2, (256, 2))
        v = rng.normal(4, 1, 256)
        for r in rows(root, "nulls")[i * 2 : i * 2 + 2]:
            p = r["model"]
            if r["engine"] == "ask":
                pred = np.array([rollout.execute(p, a) for a in j])
                constant = len(p["terms"]) == 0
            else:
                pred = eval_expr(expr_from_dict(p), j)
                constant = p["type"] == "Const"
            check = decide(dict(r, inside=dict(pred=pred)), v, y.mean())
            yield dict(
                engine=r["engine"],
                seed=i,
                claimed=r["claimed"],
                constant=constant,
                noise_ratio=estimate_noise_variance(u, y) / np.var(y),
                **check,
            )


def selection(root):
    data = rows(root, "synthetic")
    for i, (name, (expr, bounds)) in enumerate(CASES.items()):
        fn = sp.lambdify(V[: len(bounds)], expr, modules="numpy")
        rng = np.random.default_rng([41270, i])
        lo, hi, a, b = np.asarray(bounds).T
        u = rng.uniform(lo, hi, (120, len(lo)))
        v = fn(*u.T)
        j = rng.uniform(lo, hi, (256, len(lo)))
        k = rng.uniform(a, b, (4096, len(lo)))
        k = k[((k < lo) | (k > hi)).any(1)][:256]
        truth = fn(*j.T)
        jitter = rng.normal(size=len(u))
        for level in LEVELS:
            train = v + jitter * v.std() * level
            pair = [r for r in data if r["name"] == name and r["noise"] == level]
            assert len(pair) == 2
            statuses = [decide(r, truth, train.mean()) for r in pair]
            choice = min(range(2), key=lambda j: statuses[j]["ratio"])
            passed = bool(
                statuses[choice]["accept"] and pair[choice]["inside"]["nrmse"] <= 0.05
            )
            yield dict(
                name=name,
                noise=level,
                inside=pair[choice]["inside"]["nrmse"],
                outside=pair[choice]["outside"]["nrmse"],
                choice=pair[choice]["engine"],
                accepted=passed,
                ratios=statuses,
                strict=pair[choice]["structure_pass"],
            )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    out = dict(nulls=list(signals(root)), choices=list(selection(root)))
    with (root / "gates.json").open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    for s in ["ask", "theorize"]:
        r = [k for k in out["nulls"] if k["engine"] == s]
        print(
            s,
            sum(q["claimed"] for q in r),
            sum(q["constant"] for q in r),
            sum(q["accept"] for q in r),
        )
    for l in LEVELS:
        r = [k for k in out["choices"] if k["noise"] == l]
        print(
            l,
            sum(q["accepted"] for q in r),
            sum(q["accepted"] and q["outside"] <= 0.05 for q in r),
            sum(q["outside"] <= 0.05 for q in r),
        )
