"""Post hoc tests, on fixed solver. Neither signal preprocessing nor metric thresholds tune the solver."""

from dynamics import *
from formulas import fit
from scipy.signal import savgol_filter
from rinko import Rinko
from rinko.rollout import execute


def resample():
    # Subsample a SINGLE fine integration, preserving identical clean values and paired noise.
    for i, name in enumerate(list(SYSTEMS)[:4]):
        f, h, x, alt, degree, _ = SYSTEMS[name]
        fine = solve(f, x, h / 4, 4 * (N - 1 + H) + 1)
        second = solve(f, alt, h, 2 + H)
        data = fine[: 4 * (N - 1) + 1]
        target = fine[4 * N :: 4]
        scale = data[::4].std(0)
        jitter = np.random.default_rng([9007, i]).normal(size=data.shape) * scale
        a, gold = grid(f, data[::4], 0, np.random.default_rng([903, i, 0]))
        for level in LEVELS:
            for factor, smoothed in [(1, False), (2, False), (4, False), (4, True)]:
                obs = (data + jitter * level)[:: 4 // factor]
                t = np.arange(len(obs)) * h / factor
                start = clock()
                r = dict(
                    system=name,
                    noise=level,
                    density=factor,
                    smoothed=smoothed,
                    n=len(obs),
                )
                try:
                    if smoothed:
                        obs = savgol_filter(obs, 9, 3, axis=0)
                    m = sd.discover(t, obs, ["x", "y", "z"])
                    r.update(ms=ms(start), model=m)
                    if m["order"] == 1:
                        raw = compile_raw(m)
                        pred = lambda q: np.array([raw(row) for row in q])
                        r["field"] = error(pred(a), gold, gold.std(0))
                        if degree and m["kind"] != "modal":
                            r["coeff"] = coeff(f, pred, 0, 3)
                    # Exactly the same physical evaluation times and last two observed states.
                    full = sd.simulate(m, obs[[-factor - 1, -1]], np.full(H + 1, h))
                    cross = sd.simulate(m, second[:2], np.full(H + 1, h))
                    r.update(
                        future=score(full["rows"], target, scale),
                        transfer=score(cross["rows"], second[2:], scale),
                    )
                except Exception:
                    r["exception"] = traceback.format_exc()
                yield r


MAPS = {
    "Logistic_map": (lambda x: [4 * x * (1 - x)], [0.23341], [0.10722]),
    "Henon": (lambda x, y: [1 - 1.4 * x * x + y, 0.3 * x], [0.06, 0.04], [0.11, -0.05]),
    "Tent": (lambda x: [1.99 * min(x, 1 - x)], [0.38123], [0.49312]),
    "Sine_map": (lambda x: [0.99 * sin(np.pi * x)], [0.312345], [0.1423]),
    "Ikeda": (
        lambda x, y: [
            1
            + 0.9
            * (
                x * cos(0.4 - 6 / (1 + x * x + y * y))
                - y * sin(0.4 - 6 / (1 + x * x + y * y))
            ),
            0.9
            * (
                x * sin(0.4 - 6 / (1 + x * x + y * y))
                + y * cos(0.4 - 6 / (1 + x * x + y * y))
            ),
        ],
        [0.1, 0.15],
        [0.2, -0.25],
    ),
    "Lozi": (lambda x, y: [1 - 1.7 * abs(x) + 0.5 * y, x], [0.13, 0.02], [0.3, 0.21]),
}


def sequence(fn, x, n):
    chain = [x]
    for _ in range(n):
        chain.append(fn(*chain[-1]))
    return np.array(chain)


def maps():
    for i, (name, (f, x, y)) in enumerate(MAPS.items()):
        q = sequence(f, x, 600)
        other = sequence(f, y, 200)
        base = q[:401]
        scale = base.std(0)
        for level in LEVELS:
            a = (
                base
                + np.random.default_rng([970, i]).normal(size=base.shape)
                * level
                * scale
            )
            r = dict(system=name, noise=level)
            t = clock()
            try:
                models = [fit("ask", a[:-1], v)[0] for v in a[1:].T]
                r.update(ms=ms(t), models=models)
                fn = lambda *row: [execute(m["model"], row) for m in models]
                test = np.array([fn(*row) for row in other[:-1]])
                r["one_step"] = error(test, other[1:], scale)

                def forward(init, truth):
                    p = []
                    start = clock()
                    for j in range(H):
                        try:
                            init = fn(*init)
                            if np.max(np.abs(init)) > 1e12:
                                break
                            p.append(init)
                        except (ArithmeticError, ValueError):
                            break
                    elapsed = ms(start)
                    diff = np.sqrt(
                        np.mean(
                            (
                                (
                                    np.asarray(p).reshape(-1, len(scale))
                                    - truth[: len(p)]
                                )
                                / scale
                            )
                            ** 2,
                            axis=1,
                        )
                    )
                    first = np.flatnonzero(diff > 0.1)
                    return dict(
                        **score(p, truth, scale),
                        prefix_ok=int(first[0]) if len(first) else len(p),
                        ms=elapsed,
                        rows=p,
                    )

                r["future"] = forward(a[-1], q[401:])
                r["transfer"] = forward(y, other[1:])
            except Exception:
                r["exception"] = traceback.format_exc()
            yield r


def nulls():
    for i in range(12):
        rng = np.random.default_rng([762, i])
        u = rng.uniform(0.1, 2, (128, 2))
        y = rng.normal(4, 1, 128)
        for engine in ("ask", "theorize"):
            r = dict(engine=engine, seed=i)
            try:
                meta, pred, _ = fit(engine, u, y)
                r.update(meta)
                if pred:
                    r["null_rmse"] = float(np.sqrt(np.mean((pred(u) - y) ** 2)))
            except Exception:
                r["exception"] = traceback.format_exc()
            yield r


if __name__ == "__main__":
    for name, gen in [("density", resample), ("maps", maps), ("nulls", nulls)]:
        with (Path(sys.argv[1]) / (name + ".jsonl")).open("x") as out:
            for r in gen():
                print(
                    name,
                    r.get("system"),
                    r.get("noise"),
                    r.get("one_step", r.get("field")),
                    str(r.get("exception", ""))[-120:],
                    flush=True,
                )
                out.write(
                    json.dumps(r, default=native, allow_nan=False, ensure_ascii=False)
                    + "\n"
                )
                out.flush()
