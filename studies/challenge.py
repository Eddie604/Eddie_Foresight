"""Post-development independent-seed challenge, not a third-party blind study."""

import numpy as np
from time import perf_counter, process_time
import json
from pathlib import Path
from rinko.workbench import solve, neural_readout, execute, apply
from rinko.programs import codes


def main():
    top = Path("studies")
    frozen = json.loads((top / "feedback.json").read_text())["learned"]
    rng = np.random.default_rng(471819)
    cpu = process_time()
    clock = perf_counter()
    xg = np.linspace(0.05, 2.2, 200)

    # Reject direct and affine-equivalent transforms of the learned functions.
    def key(y):
        v = (y - y.mean()) / y.std()
        return tuple(np.round(v if v[0] > 0 else -v, 5))

    seen = {key(execute(s, xg)) for s in frozen}
    pool = list(codes(4))
    rows = []
    for i in rng.permutation(len(pool)):
        c = pool[i]
        y = execute(c, xg)
        if (
            not np.all(np.isfinite(y))
            or np.max(abs(y)) > 1e3
            or y.std() < 1e-5
            or key(y) in seen
        ):
            continue
        seen.add(key(y))
        x = rng.uniform(0.07, 2.15, 48)
        y = execute(c, x)
        z = rng.normal(size=len(frozen))
        b = rng.normal(size=len(frozen))
        row = dict(code=c)
        for name in ["base", "random", "tools", "poly"]:
            ext = None
            if name == "poly":
                ext = np.polynomial.chebyshev.chebvander(x - 1, len(frozen))[:, 1:]
            if name == "random":
                ext = np.tanh(x[:, None] * z + b)
            pred = neural_readout(
                x[:8], y[:8], x[8:], frozen if name == "tools" else [], control=ext
            )
            row[name] = float(
                np.linalg.norm(pred - y[8:]) / np.linalg.norm(y[8:] - y[8:].mean())
            )
        rows.append(row)
        if len(rows) >= 256:
            break
    report = {}
    for name in ["base", "random", "tools", "poly"]:
        e = np.array([r[name] for r in rows])
        report[name] = dict(
            n=len(e),
            median=float(np.median(e)),
            solved=int(sum(e < 0.05)),
            p90=float(np.quantile(e, 0.9)),
        )
    signs = []
    for i in range(8):
        x = rng.uniform(0.05, 0.89, 30)
        for sign in (-1, 1):
            y = np.sqrt(1 + sign * x * x)
            for mode in ["cold", "neural", "mixed", "online"]:
                bank = dict(
                    rows=[
                        dict(code=c, w=[0.0] * 96, language=[0.0] * 32, bias=1.0)
                        for c in frozen
                    ]
                )
                r = solve(
                    x[:8],
                    y[:8],
                    (x[8:10], y[8:10]),
                    mode=mode,
                    cap=120,
                    bank=bank,
                    learn=False,
                )
                signs.append(
                    dict(
                        sign=sign,
                        mode=mode,
                        solved=bool(
                            r["passed"]
                            and np.allclose(apply(r["tool"], x[10:]), y[10:])
                        ),
                        candidates=r["candidates"],
                    )
                )
    print(report)
    for mode in ["cold", "neural", "mixed", "online"]:
        print(
            mode,
            [
                sum(t["solved"] for t in signs if t["mode"] == mode and t["sign"] == s)
                for s in [-1, 1]
            ],
        )
    (top / "challenge.json").write_text(
        json.dumps(
            dict(
                report=report,
                signs=signs,
                rows=rows,
                wall_s=perf_counter() - clock,
                cpu_s=process_time() - cpu,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
