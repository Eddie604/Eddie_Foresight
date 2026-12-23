"""End-to-end prospective comparison of features acquired by three search policies."""

import json
import time
from pathlib import Path
import numpy as np
from rinko.workbench import solve, neural_readout
from rinko.programs import codes, execute


def run(seed):
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.07, 2.2, 100)
    pool = list(codes())
    seen = set()
    tasks = []
    for idx in rng.permutation(len(pool)):
        c = pool[idx]
        y = execute(c, grid)
        if not np.isfinite(y).all() or np.abs(y).max() > 1e3 or y.std() < 1e-5:
            continue
        z = (y - y.mean()) / y.std()
        key = tuple(np.round(z * np.sign(z[0]), 5))
        if key in seen:
            continue
        seen.add(key)
        tasks.append(c)
        if len(tasks) == 160:
            break
    methods = ["cold", "neural", "online"]
    acquired = {k: [] for k in methods}
    bank = {}
    records = []
    # Parameters and grammar are identical. Only candidate selection and reuse differ.
    for c in tasks[:64]:
        x = rng.uniform(0.08, 1.85, 15)
        y = execute(c, x)
        for k in methods:
            r = solve(x[:8], y[:8], (x[8:], y[8:]), bank=bank, mode=k, cap=60)
            if r["passed"]:
                acquired[k].append(r["tool"]["code"])
            records.append(
                [c, k, r["passed"], r["candidates"], r["checks"], r["elapsed_ms"]]
            )
    width = min(map(len, acquired.values()))
    errors = {k: [] for k in methods + ["random", "poly", "base"]}
    for c in tasks[64:]:
        x = rng.uniform(0.08, 2.1, 40)
        y = execute(c, x)
        random = np.tanh(x[:, None] * rng.normal(size=width) + rng.normal(size=width))
        poly = np.polynomial.chebyshev.chebvander(x - 1, width)[:, 1:]
        for k in errors:
            pred = neural_readout(
                x[:8],
                y[:8],
                x[8:],
                acquired.get(k, [])[:width],
                control={"poly": poly, "random": random}.get(k),
            )
            err = np.linalg.norm(pred - y[8:]) / np.linalg.norm(y[8:] - y[8:].mean())
            errors[k].append(float(err))
    return dict(
        seed=seed,
        width=width,
        records=records,
        programs=acquired,
        targets=tasks[64:],
        errors=errors,
    )


if __name__ == "__main__":
    start = time.perf_counter()
    cpu = time.process_time()
    runs = [run(s) for s in [719, 5831, 8539]]
    summary = {}
    for k in runs[0]["errors"]:
        e = np.concatenate([np.array(r["errors"][k]) for r in runs])
        summary[k] = dict(
            success=int((e < 0.05).sum()),
            median=float(np.median(e)),
            source=[len(r["programs"].get(k, [])) for r in runs],
        )
    result = dict(
        summary=summary,
        runs=runs,
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time() - cpu,
    )
    Path("studies/cycle.json").write_text(json.dumps(result, allow_nan=False))
    print(summary)
