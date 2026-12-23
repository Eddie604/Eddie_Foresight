"""Can a learned program supply a reusable activation to the next neural readout?"""

from time import perf_counter, process_time
import json
from pathlib import Path
import numpy as np
from rinko.workbench import solve, execute, apply, neural_readout
from rinko.utterance import encode


def transfer():
    started = perf_counter()
    rng = np.random.default_rng(3741)
    bank = {}
    src = []
    # A deliberately compositional distribution. Truth supplied only via paid observations.
    for code in [
        ("inc", "sq"),
        ("inc", "sq", "sin"),
        ("sin", "inc", "sq"),
        ("inc", "sq", "inv"),
        ("sq", "inc", "sqrt"),
        ("sq", "inc", "inv"),
        ("cos", "sq"),
        ("sin", "sq"),
    ]:
        x = rng.uniform(0.08, 1.8, 12)
        y = execute(code, x)
        r = solve(
            x[:8],
            y[:8],
            (x[8:], y[8:]),
            bank=bank,
            language=encode("寻找表达式"),
            cap=1200,
        )
        src.append(dict(code=code, **r))
    # Freeze. Learned hidden units are compiled from actual solutions, not generator objects.
    discovered = [r["code"] for r in bank["rows"]]
    held = []
    frozen = perf_counter()
    cases = [
        ("inc", "sq", "sin"),
        ("sq", "inc", "sqrt"),
        ("sq", "inc", "inv"),
        ("sin", "inc", "sq"),
        ("cos", "sq"),
        ("sin", "sq"),
        ("inc", "cos"),
        ("inc", "sqrt"),
        ("sin", "cos"),
        ("sq", "inc", "cos"),
    ]
    for repeat in range(8):
        for c in cases:
            x = rng.uniform(0.07, 2.15, 44)
            y = execute(c, x) * rng.uniform(0.5, 2) + rng.normal()
            control = np.tanh(
                x[:, None] * rng.normal(size=len(discovered))
                + rng.normal(size=len(discovered))
            )
            poly = np.polynomial.chebyshev.chebvander(x - 1, len(discovered))[:, 1:]
            for m in [4, 8, 12]:
                for name, ext in [
                    ("base", None),
                    ("random", control),
                    ("poly", poly),
                    ("tools", None),
                ]:
                    t0 = perf_counter()
                    cov = None if ext is None else np.vstack([ext[:m], ext[12:]])
                    pred = neural_readout(
                        x[:m],
                        y[:m],
                        x[12:],
                        discovered if name == "tools" else [],
                        control=cov,
                    )
                    err = np.linalg.norm(pred - y[12:]) / np.linalg.norm(
                        y[12:] - y[12:].mean()
                    )
                    held.append(
                        dict(
                            samples=m,
                            mode=name,
                            code=c,
                            recur=list(c) in discovered,
                            err=err,
                            ms=(perf_counter() - t0) * 1000,
                        )
                    )
    summary = []
    for m in [4, 8, 12]:
        for rec in (True, False):
            for arm in ("base", "random", "poly", "tools"):
                errors = [
                    r["err"]
                    for r in held
                    if r["samples"] == m and r["recur"] == rec and r["mode"] == arm
                ]
                summary.append(
                    [
                        m,
                        rec,
                        arm,
                        len(errors),
                        round(float(np.median(errors)), 5),
                        sum(int(z < 0.05) for z in errors),
                    ]
                )
    # Does composing a learned continuation extend the decoder depth on unseen structures?
    tests = []
    for seq in [
        ("inc", "sq", "sin", "inc", "sq"),
        ("sin", "inc", "sq", "inc", "sq"),
        ("cos", "sq", "sq", "inc", "sqrt"),
        ("sq", "inc", "inv", "inc", "sq"),
        ("inc", "sq", "inv", "inc", "sq"),
    ]:
        x = rng.uniform(0.15, 1.4, 21)
        y = execute(seq, x)
        for mode in ["cold", "neural", "online"]:
            for rule in [False, True] if mode == "online" else [False]:
                r = solve(
                    x[:8],
                    y[:8],
                    (x[8:11], y[8:11]),
                    mode=mode,
                    cap=120,
                    learn=False,
                    bank=bank if rule else dict(bank, rules=[]),
                )
                correct = r["passed"] and np.allclose(apply(r["tool"], x[11:]), y[11:])
                tests.append(
                    dict(seq=seq, mode=mode, rule=rule, correct=bool(correct), **r)
                )
    return dict(
        sources=src,
        bank_rules=bank.get("rules", []),
        learned=discovered,
        acquisition_s=frozen - started,
        summary=summary,
        depth_tests=tests,
        rows=held,
    )


if __name__ == "__main__":
    start = process_time()
    wall = perf_counter()
    d = transfer()
    d.update(cpu_s=process_time() - start, wall_s=perf_counter() - wall)
    print(d["learned"], d["bank_rules"], d["summary"])
    print([(t["mode"], t["rule"], t["correct"]) for t in d["depth_tests"]])
    Path("studies/feedback.json").write_text(json.dumps(d, allow_nan=False))
