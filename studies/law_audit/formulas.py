"""Anonymous static law recovery. Model never receives the target expression, its name or the holdout."""

import json, sys, traceback, warnings
from pathlib import Path
from time import perf_counter as clock
import numpy as np
import sympy as sp
from rinko import Rinko, rollout
from rinko.science import VarSpec, DIMLESS, eval_expr
from rinko.science.ast_dsl import to_sympy, expr_to_dict
from dynamics import LEVELS, ms, native

x, y, z = V = sp.symbols("x y z", real=True)
D = (0.35, 1.7, 0.16, 2.45)
S = (-1.4, 1.4, -2.4, 2.4)
A = (0.1, 3, 0.025, 5)
B = (0.06, 0.77, 0.01, 0.95)
L = (0.1, 5, 0.02, 8)
# Reduced units. Constant factors are fixed across all samples.
CASES = {
    "kinetic": (x * y**2 / 2, [D, D]),
    "inverse_square": (x * y / z**2, [D, D, D]),
    "period": (2 * sp.pi * sp.sqrt(x / y), [D, D]),
    "centripetal": (x**2 / y, [D, D]),
    "ideal_gas": (x * y / z, [D, D, D]),
    "RC": (1 - sp.exp(-x), [A]),
    "parallel_R": (x * y / (x + y), [D, D]),
    "lens": (1 / x + 1 / y, [D, D]),
    "drag": (sp.Rational(3, 4) * x * y * z**2, [D, D, D]),
    "displacement": (x * y + z * y**2 / 2, [D, D, D]),
    "photoelectric": (sp.Rational(7, 5) * x - sp.Rational(9, 10), [(0.8, 2, 0.7, 3)]),
    "de_Broglie": (1 / x, [D]),
    "box_energy": (x**2 / y**2, [D, D]),
    "Compton_shift": (1 - sp.cos(x), [A]),
    "Malus": (sp.cos(x) ** 2, [A]),
    "time_dilation": (1 / sp.sqrt(1 - x**2), [B]),
    "relativistic_energy": (sp.sqrt(x**2 + y**2), [D, D]),
    "radioactivity": (sp.exp(-x), [A]),
    "Planck_shape": (x**3 / (sp.exp(x) - 1), [L]),
    "Fermi": (1 / (1 + sp.exp(x)), [S]),
    "two_level": (sp.sin(x) ** 2, [L]),
    "tunnel": (sp.exp(-x * sp.sqrt(y)), [D, D]),
    "Stefan": (x**4, [D]),
    "Beer_Lambert": (sp.exp(-x * y), [D, D]),
    "Michaelis": (x / (1 + x), [A]),
    "Arrhenius": (sp.exp(-1 / x), [D]),
    "Hill": (x**2 / (1 + x**2), [A]),
    "sine_difference": (sp.sin(x - y), [S, S]),
    "sinc2": ((sp.sin(x) / x) ** 2, [L]),
    "absolute": (sp.Abs(x - y), [S, S]),
    "mix": (x * y + z, [S, S, S]),
    "gaussian": (sp.exp(-x * x), [S]),
    "Lorentzian": (1 / (1 + x * x), [S]),
    "phase_modulated": (sp.sin(x + y**2), [S, S]),
    "additive": (sp.sin(x) + sp.cos(y), [S, S]),
    "logarithm": (sp.log(x), [D]),
    "damped_wave": (sp.exp(-x) * sp.cos(y), [D, A]),
}


def sym(tree):
    op, *v = tree
    if op == "input":
        return V[v[0]]
    if op == "const":
        return sp.Float(v[0])
    a = sym(v[0])
    if len(v) == 1:
        return dict(
            sin=sp.sin,
            cos=sp.cos,
            sq=lambda u: u**2,
            abs=sp.Abs,
            sqrt=sp.sqrt,
            sqrt_pos=lambda u: sp.sqrt(sp.Max(u, 0)),
        )[op](a)
    b = sym(v[1])
    return dict(
        add=lambda: a + b, sub=lambda: a - b, mul=lambda: a * b, div=lambda: a / b
    )[op]()


def terms(expr):
    e = sp.expand(expr)
    return {
        str(k): float(v)
        for k, v in e.as_coefficients_dict().items()
        if abs(float(v)) > 1e-8
    }


def fit(engine, u, v):
    agent = Rinko()
    names = list("xyz"[: u.shape[1]])
    t = clock()
    if engine == "ask":
        header = "研究静态函数，寻找最后一列的公式。\n" + ",".join(names + ["q"])
        msg = (
            header
            + "\n"
            + "\n".join(
                ",".join(map(str, row)) for row in np.column_stack([u, v]).tolist()
            )
        )
        ans = agent.ask(msg)
        elapsed = ms(t)
        out = ans["evidence"]["models"]["q"]
        p = out["program"]
        record = dict(
            ms=elapsed,
            claimed=out["supported"],
            formula=out["rhs"],
            model=p,
            answer=ans["answer"],
            internal=out["rmse"],
        )
        pred = lambda a: np.array([rollout.execute(p, r) for r in a])
        expr = sp.Float(p["bias"]) + sum(
            q["weight"] * sym(q["expr"]) for q in p["terms"]
        )
    else:
        specs = [
            VarSpec(
                name, DIMLESS, (float(col.min()), float(col.max())), bool(col.min() > 0)
            )
            for name, col in zip(names, u.T)
        ]
        out = agent.theorize(u, v, specs, DIMLESS)
        elapsed = ms(t)
        record = dict(
            ms=elapsed,
            claimed=out.status == "DISCOVERED",
            formula=out.sympy_expr or out.formula,
            method=out.method,
            status=out.status,
            train_r2=out.r2,
            model=expr_to_dict(out.ast_expr) if out.ast_expr else None,
        )
        if out.ast_expr is None:
            return record, None, None
        pred = lambda a: eval_expr(out.ast_expr, a)
        expr = to_sympy(out.ast_expr, names)
    return record, pred, expr


def measure(p, y, scale):
    e = float(np.sqrt(np.mean((p - y) ** 2)))
    return (
        dict(rmse=e, nrmse=e / max(scale, 1e-12), pred=p.tolist())
        if np.isfinite(e)
        else dict(rmse=None, nrmse=None, invalid=int(np.sum(~np.isfinite(p))))
    )


def one(u, v, tests, engine, truth=None):
    t = clock()
    try:
        r, pred, expr = fit(engine, u, v)
    except Exception:
        return dict(ms=ms(t), exception=traceback.format_exc(), claimed=False)
    if pred is None:
        return r
    if truth is not None:
        try:
            a, b = terms(truth), terms(expr)
            r["matched_terms"] = sorted(a) == sorted(b)
            r["coef_error"] = (
                max(abs(b[k] / a[k] - 1) for k in a) if r["matched_terms"] else None
            )
            r["structure_pass"] = r["matched_terms"] and r["coef_error"] <= 0.05
        except Exception:
            r["structure_exception"] = traceback.format_exc()
    for region, (xx, yy, scale) in tests.items():
        start = clock()
        try:
            p = pred(xx)
            elapsed = ms(start)
            r[region] = dict(**measure(p, yy, scale), predict_ms=elapsed)
        except Exception:
            r[region] = dict(exception=traceback.format_exc(), predict_ms=ms(start))
    return r


def synth():
    for i, (name, (expr, bounds)) in enumerate(CASES.items()):
        fn = sp.lambdify(V[: len(bounds)], expr, modules="numpy")
        rng = np.random.default_rng([41270, i])
        lo, hi, a, b = np.asarray(bounds).T
        u = rng.uniform(lo, hi, (120, len(lo)))
        v = fn(*u.T)
        j = rng.uniform(lo, hi, (256, len(lo)))
        k = rng.uniform(a, b, (4096, len(lo)))
        k = k[((k < lo) | (k > hi)).any(1)][:256]
        assert len(k) == 256
        tests = {
            name_: (q, fn(*q.T), fn(*q.T).std())
            for name_, q in [("inside", j), ("outside", k)]
        }
        jitter = rng.normal(size=v.shape)
        for level in LEVELS:
            obs = v + jitter * v.std() * level
            for engine in ("ask", "theorize"):
                r = one(u, obs, tests, engine, expr)
                r.update(name=name, noise=level, engine=engine, truth=str(expr))
                yield r


def observed():
    for i, source in enumerate(
        json.loads(Path(__file__).with_name("observed.json").read_text())
    ):
        data = np.asarray(source["rows"])
        grid = np.unique(data[:, 0])
        size = max(2, len(grid) // 5)
        for tag in ["gaps", "upper"]:
            held = (
                grid[np.floor((np.arange(size) + 0.5) * len(grid) / size).astype(int)]
                if tag == "gaps"
                else grid[-size:]
            )
            mask = np.isin(data[:, 0], held)
            xx, yy = data[mask, :1], data[mask, 1]
            idx = np.random.default_rng([920, i]).permutation(np.flatnonzero(~mask))
            u, v = data[idx, :1], data[idx, 1]
            scale = np.std(v)
            tests = {"test": (xx, yy, scale)}
            for engine in ("ask", "theorize"):
                r = one(u, v, tests, engine)
                r.update(
                    name=source["name"],
                    split=tag,
                    engine=engine,
                    ntrain=len(u),
                    ntest=len(xx),
                    test_ids=np.flatnonzero(mask),
                    train_ids=idx,
                    reference=yy,
                    train_sd=scale,
                )
                for deg in [1, 3]:
                    f = np.polynomial.Polynomial.fit(u[:, 0], v, deg)
                    r["poly" + str(deg)] = measure(f(xx[:, 0]), yy, scale)
                yield r


if __name__ == "__main__":
    for kind, fn in [("observed", observed), ("synthetic", synth)]:
        with (Path(sys.argv[1]) / (kind + ".jsonl")).open("x") as out:
            for r in fn():
                print(
                    kind,
                    r["name"],
                    r["engine"],
                    round(r["ms"]),
                    r.get("formula", "-")[:60],
                    r.get("exception", "").splitlines()[-1:],
                    flush=True,
                )
                out.write(
                    json.dumps(r, default=native, ensure_ascii=False, allow_nan=False)
                    + "\n"
                )
                out.flush()
