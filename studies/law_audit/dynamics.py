"""Fixed-release equation and trajectory audit. No system metadata passed to Rinko."""

from time import perf_counter as clock
from pathlib import Path
import json, platform, sys, traceback
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from rinko import shared_dynamics as sd
from rinko.science.physics import discover_ode_weak_sindy, _build_ode_library
from rinko.projection import ar2
from itertools import combinations_with_replacement
from numpy import sin, cos

N = 401
H = 200
LEVELS = (0, 0.001, 0.01)
# rhs in physical coordinates, interval, initial states, maximum polynomial degree, position count if hidden velocities
SYSTEMS = {
    "Lorenz63": (
        lambda x, y, z: [10 * (y - x), x * (28 - z) - y, x * y - 8 * z / 3],
        0.02,
        [1, 1, 1],
        [-7, 8, 21],
        2,
        0,
    ),
    "Rossler": (
        lambda x, y, z: [-y - z, x + 0.2 * y, 0.2 + z * (x - 5.7)],
        0.1,
        [2, 1, 0.5],
        [-4, 2, 0.8],
        2,
        0,
    ),
    "Chen": (
        lambda x, y, z: [35 * (y - x), -7 * x - x * z + 28 * y, x * y - 3 * z],
        0.01,
        [-5, 1, 15],
        [4, -3, 17],
        2,
        0,
    ),
    "Thomas": (
        lambda x, y, z: [
            sin(y) - 0.208186 * x,
            sin(z) - 0.208186 * y,
            sin(x) - 0.208186 * z,
        ],
        0.18,
        [1.1, 1.1, -0.01],
        [0.4, -0.7, 2.5],
        None,
        0,
    ),
    "Van_der_Pol": (
        lambda x, y: [y, 1.3 * (1 - x * x) * y - x],
        0.05,
        [0.51, 0.15],
        [1.3, -0.65],
        3,
        0,
    ),
    "Duffing": (
        lambda x, y: [y, -0.15 * y + x - x**3],
        0.05,
        [1.65, -0.4],
        [-1.25, 0.2],
        3,
        0,
    ),
    "Lotka_Volterra": (
        lambda x, y: [1.4 * x - 0.9 * x * y, 0.65 * x * y - 1.1 * y],
        0.05,
        [1.3, 0.55],
        [2.7, 1.45],
        2,
        0,
    ),
    "Brusselator": (
        lambda x, y: [1 - 4 * x + x * x * y, 3 * x - x * x * y],
        0.05,
        [1.3, 2],
        [0.6, 3.5],
        3,
        0,
    ),
    "FitzHugh_Nagumo": (
        lambda x, y: [x - x**3 / 3 - y + 0.55, 0.08 * (x + 0.7 - 0.8 * y)],
        0.2,
        [-1, 0.8],
        [1.1, -0.15],
        3,
        0,
    ),
    "Stuart_Landau": (
        lambda x, y: [
            x * (1 - x * x - y * y) - 1.4 * y,
            y * (1 - x * x - y * y) + 1.4 * x,
        ],
        0.032,
        [0.21, 0.09],
        [1.5, 0.22],
        3,
        0,
    ),
    "SIR": (
        lambda x, y, z: [-1.3 * x * y, 1.3 * x * y - 0.4 * y, 0.4 * y],
        0.034,
        [0.98, 0.02, 0],
        [0.85, 0.1, 0.05],
        2,
        0,
    ),
    "Kepler": (
        lambda x, y, u, v: [
            u,
            v,
            -x / (x * x + y * y) ** 1.5,
            -y / (x * x + y * y) ** 1.5,
        ],
        0.03,
        [1, 0, 0, 0.86],
        [0.85, 0, 0, 1.15],
        None,
        0,
    ),
    "Logistic_ODE": (lambda x: [1.25 * x * (1 - x / 3)], 0.014, [0.12], [0.32], 2, 0),
    "Pendulum": (
        lambda x, v: [v, -2.8 * sin(x) - 0.055 * v],
        0.05,
        [1.7, 0.13],
        [0.65, -0.3],
        None,
        1,
    ),
    "Hidden_VdP": (
        lambda x, v: [v, 1.3 * (1 - x * x) * v - x],
        0.05,
        [0.51, 0.15],
        [1.3, -0.65],
        3,
        1,
    ),
    "Hidden_Duffing": (
        lambda x, v: [v, -0.15 * v + x - x**3],
        0.05,
        [1.65, -0.4],
        [-1.25, 0.2],
        3,
        1,
    ),
    "Coupled_angles": (
        lambda x, y, u, v: [
            u,
            v,
            -2.1 * sin(x) - 0.65 * sin(x - y) - 0.08 * u,
            -1.6 * sin(y) + 0.65 * sin(x - y) - 0.03 * v,
        ],
        0.065,
        [1.55, -0.85, 0.18, 0.2],
        [-0.65, 0.92, 0.11, -0.4],
        None,
        2,
    ),
    "Linear_control": (
        lambda x, y: [y, -2 * x - 0.08 * y],
        0.05,
        [1, 0.05],
        [0.3, -1],
        1,
        0,
    ),
}


def solve(f, x, step, n):
    t = np.arange(n) * step
    sol = solve_ivp(
        lambda t, state: f(*state),
        [0, t[-1]],
        x,
        method="DOP853",
        t_eval=t,
        rtol=2e-12,
        atol=2e-14,
    )
    assert sol.success and len(sol.t) == n
    return sol.y.T


def ms(t):
    return (clock() - t) * 1000


def error(g, t, scale):
    return float(np.mean(((np.asarray(g) - t) / np.maximum(1e-12, scale)) ** 2) ** 0.5)


def score(pred, true, scale):
    e = {
        str(k): error(pred[:k], true[:k], scale) if len(pred) >= k else None
        for k in (1, 10, 50, H)
    }
    e["completed"] = len(pred)
    return e


def grid(f, x, hidden, rng):
    low, high = x.min(0), x.max(0)
    a = rng.uniform(low, high, (512, len(low)))
    return a, np.asarray([f(*v)[hidden:] for v in a])


def compile_raw(m):
    rate = sd._compile(m)
    unit = m["time_unit"]
    loc, scale = np.asarray(m["location"]), np.asarray(m["scale"])
    d = len(loc)

    def raw(x):
        z = (x[:d] - loc) / scale
        if m["order"] == 2:
            z = np.r_[z, x[d:] * unit / scale]
        return rate(z)[-d:] * scale / unit ** m["order"]

    return raw


def polynomial(fn, d):
    # Change coordinates back to physical units by coefficient extraction on
    # a full-rank unit stencil. Used only for known polynomial functions <= cubic.
    seq = [s for k in range(4) for s in combinations_with_replacement(range(d), k)]
    pts = np.random.default_rng(10473).uniform(-1, 1, (160, d))
    a = np.column_stack([np.prod(pts[:, s], axis=1) for s in seq])
    assert np.linalg.matrix_rank(a) == len(seq)
    b = fn(pts)
    w = np.linalg.lstsq(a, b, rcond=None)[0]
    assert np.max(abs(a @ w - b)) < 1e-7 * max(1, np.max(abs(b)))
    return [("*".join("xyzw"[j] for j in s) or "1") for s in seq], w


def coeff(f, g, hidden, d):
    keys, true = polynomial(lambda q: np.array([f(*a)[hidden:] for a in q]), d)
    _, hat = polynomial(g, d)
    nz = abs(true) > 1e-9
    rel = abs(hat[nz] / true[nz] - 1)
    extras = abs(hat[~nz])

    def rows(z):
        return [{k: float(v) for k, v in zip(keys, c) if abs(v) > 1e-9} for c in z.T]

    return dict(
        reference=rows(true),
        estimated=rows(hat),
        max_relative=float(rel.max()),
        max_spurious=float(extras.max(initial=0)),
        passed=bool(rel.max() <= 0.05 and extras.max(initial=0) <= 0.01),
    )


def weak(t, y, names, a, exact):
    start = clock()
    m = discover_ode_weak_sindy(t, y, names)
    fit = ms(start)
    _, keys = _build_ode_library(y, names)
    co = np.array(
        [[m["equations"][n]["coefficients"].get(k, 0) for n in names] for k in keys]
    )
    p = _build_ode_library(a, names)[0] @ co
    return dict(ms=fit, field=error(p, exact, exact.std(0)), equations=m["equations"])


def run(i, sysname, trial, noise):
    f, h, init, alt, degree, hidden = SYSTEMS[sysname]
    if trial:
        init, alt = alt, init
    clean = solve(f, init, h, N + H)
    z = solve(f, alt, h, 2 + H)
    d = hidden or len(init)
    data = clean[:N, :d]
    scale = data.std(0)
    y = (
        data
        + np.random.default_rng([881, i, trial]).normal(size=data.shape) * noise * scale
    )
    t = np.arange(N) * h
    a, exact = grid(f, clean[:N], hidden, np.random.default_rng([903, i, trial]))
    names = list("xyzw"[:d])
    result = dict(
        system=sysname,
        trial=trial,
        noise=noise,
        dt=h,
        initial=init,
        other=alt,
        poly=degree is not None,
        true_order=2 if hidden else 1,
        ar2=score(ar2(y, H), clean[N:, :d], scale),
        hold=score(np.repeat(y[-1:], H, axis=0), clean[N:, :d], scale),
    )
    if not hidden:
        try:
            result["weak"] = weak(t, y, names, a, exact)
        except Exception:
            result["weak_error"] = traceback.format_exc()
    begin = clock()
    try:
        model = sd.discover(t, y, names)
        result.update(
            fit_ms=ms(begin), model=model, kind=model["kind"], order=model["order"]
        )
        start = clock()
        same = sd.simulate(model, y[-2:], np.full(H + 1, h))
        result.update(
            forecast_ms=ms(start),
            total_ms=ms(begin),
            future=score(same["rows"], clean[N:, :d], scale),
            future_status=same["diagnostics"],
        )
        start = clock()
        other = sd.simulate(model, z[:2, :d], np.full(H + 1, h))
        result.update(
            transfer_ms=ms(start),
            transfer=score(other["rows"], z[2:, :d], scale),
            transfer_status=other["diagnostics"],
        )
        if model["order"] == result["true_order"]:
            fn = compile_raw(model)
            pred = lambda q: np.array([fn(x) for x in q])
            result["field"] = error(pred(a), exact, exact.std(0))
            if degree and model["kind"] != "modal":
                result["coeff"] = coeff(f, pred, hidden, len(init))
    except Exception:
        result["failure_ms"] = ms(begin)
        result["exception"] = traceback.format_exc()
    return result


def native(x):
    if isinstance(x, (np.generic, np.ndarray)):
        return x.tolist()
    raise TypeError(type(x))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=False)
    environment = dict(
        python=sys.version,
        platform=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        n=N,
        h=H,
    )
    (root / "environment.json").write_text(json.dumps(environment, indent=2))
    with (root / "ode.jsonl").open("x") as out:
        for i, k in enumerate(SYSTEMS):
            for trial in range(2):
                for noise in LEVELS:
                    r = run(i, k, trial, noise)
                    print(
                        k,
                        trial,
                        noise,
                        round(r.get("fit_ms", 0)),
                        r.get("kind"),
                        r.get("order"),
                        r.get("field"),
                        r.get("future", {}).get("200"),
                        (r.get("exception") or "").splitlines()[-1:],
                        flush=True,
                    )
                    out.write(
                        json.dumps(
                            r, ensure_ascii=False, allow_nan=False, default=native
                        )
                        + "\n"
                    )
                    out.flush()
