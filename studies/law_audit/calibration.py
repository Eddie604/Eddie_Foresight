"""Post hoc sensitivity to a hidden change in input calibration. No solver changes."""

from formulas import *

NAMES = [
    "kinetic",
    "inverse_square",
    "ideal_gas",
    "de_Broglie",
    "Malus",
    "radioactivity",
    "Michaelis",
    "sine_difference",
    "gaussian",
    "Lorentzian",
]
if __name__ == "__main__":
    with (Path(sys.argv[1]) / "calibration.jsonl").open("x") as out:
        for i, name in enumerate(NAMES):
            original, bounds = CASES[name]
            lo, hi, a, b = np.asarray(bounds).T
            for j in range(3):
                rng = np.random.default_rng([4209, i, j])
                gain = rng.uniform(0.55, 1.85, len(bounds))
                u = rng.uniform(lo, hi, (120, len(lo)))
                inner = rng.uniform(lo, hi, (256, len(lo)))
                k = rng.uniform(a, b, (4096, len(lo)))
                k = k[((k < lo) | (k > hi)).any(1)][:256]
                jitter = rng.normal(size=len(u))
                for flag in [False, True]:
                    expr = (
                        original.subs({v: v * g for v, g in zip(V, gain)})
                        if flag
                        else original
                    )
                    fn = sp.lambdify(V[: len(bounds)], expr, modules="numpy")
                    v = fn(*u.T)
                    tests = {
                        label: (q, fn(*q.T), fn(*q.T).std())
                        for label, q in [("inside", inner), ("outside", k)]
                    }
                    for engine in ["ask", "theorize"]:
                        r = one(u, v + 0.001 * v.std() * jitter, tests, engine, expr)
                        r.update(
                            name=name,
                            trial=j,
                            gain=gain,
                            changed=flag,
                            engine=engine,
                            truth=str(expr),
                        )
                        print(
                            name,
                            j,
                            flag,
                            engine,
                            r.get("outside", {}).get("nrmse"),
                            flush=True,
                        )
                        out.write(
                            json.dumps(
                                r, ensure_ascii=False, default=native, allow_nan=False
                            )
                            + "\n"
                        )
                        out.flush()
