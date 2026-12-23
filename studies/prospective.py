"""Prospective tests. Execute from repository root. No generated labels enter the decoder."""

import time
import json
import hashlib
from pathlib import Path
import numpy as np
from rinko.workbench import solve, explore, apply, execute, space
from rinko.utterance import encode


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


def run(seed):
    rng = np.random.default_rng(seed)
    cold, ix = space()
    # Synthetic sources with known recurring fragments. Their generation is charged.
    pool = [s for s in cold if 1 <= len(s) <= 3 and "div" not in s]
    bank = {}
    records = []

    def task(seq, phase, methods, k):
        x = np.sort(rng.uniform(0.12, 1.85, 8))
        check = rng.uniform(0.15, 1.7, 4)
        final = rng.uniform(1.91, 2.4, 16)
        a, b = rng.uniform(0.4, 3), rng.normal()

        def lab(u):
            if seq == ("late",):
                return u * u + (u > 1.9)
            if seq == ("plus",):
                return np.sqrt(1 + u * u)
            if seq == ("minus",):
                return np.sqrt(1 - u * u / 9)
            return execute(seq, u)

        y, yc, yf = [a * lab(z) + b for z in (x, check, final)]
        if not np.isfinite(np.r_[y, yc, yf]).all() or np.std(y) < 1e-6:
            return False
        lang = encode("拟合这组观测点" if phase == "source" else "find the equation")
        for method in methods:
            start = time.perf_counter()
            r = solve(
                x,
                y,
                (check, yc),
                bank=bank,
                language=lang if method != "no_text" else None,
                mode=method if method != "no_text" else "online",
                cap=k,
                learn=phase == "source",
            )
            success = False
            if r["passed"]:
                pred = apply(r["tool"], final)
                success = bool(
                    np.isfinite(pred).all()
                    and np.max(abs(pred - yf)) < 1e-6 * max(1, np.std(yf))
                )
            records.append(
                dict(
                    stream=seed,
                    phase=phase,
                    code=list(seq),
                    mode=method,
                    passed=r["passed"],
                    candidates=r["candidates"],
                    solved=success,
                    queries=8 + r["checks"],
                    wall_ms=round(1000 * (time.perf_counter() - start), 3),
                    tool=r["tool"],
                )
            )
        return True

    for seq in [
        ("inc", "sq"),
        ("sq", "inc"),
        ("inc", "sqrt"),
        ("sq", "inc", "sqrt"),
        ("sq", "inc", "inv"),
        ("inc", "sq", "sin"),
        ("sin", "inc", "sq"),
        ("inv", "inc"),
        ("sqrt", "plus"),
        ("sin", "sq"),
    ]:
        task(seq, "source", ["online"], 96)
    snapshot = digest(bank)
    modes = ["cold", "neural", "mixed", "fixed", "no_text", "online"]
    # Freeze before constructing future cases.
    for row in records[:]:
        task(tuple(row["code"]), "recur", modes, 12)
    done = {tuple(r["code"]) for r in records}
    count = 0
    for j in rng.permutation(len(pool)):
        seq = pool[j]
        if seq not in done and task(seq, "shift", modes, 24):
            count += 1
            if count == 24:
                break
    for seq in [
        ("late",),
        ("plus",),
        ("minus",),
        ("inc", "sq", "sin", "inc", "sq"),
        ("sin", "sq", "inc", "sq", "sin"),
        ("sqrt", "plus", "inc", "sq", "sin"),
    ]:
        task(seq, "challenge", modes, 32)
    assert digest(bank) == snapshot
    return records, dict(
        seed=seed,
        snapshot=snapshot,
        bytes=len(json.dumps(bank)),
        rules=bank.get("rules", []),
    )


def main():
    t = time.perf_counter()
    cpu = time.process_time()
    records = []
    meta = []
    for seed in (90317, 52761, 93085, 13843):
        rows, m = run(seed)
        records.extend(rows)
        meta.append(m)
    groups = {}
    for row in records:
        g = groups.setdefault(
            row["phase"] + "/" + row["mode"],
            dict(n=0, correct=0, false_accept=0, queries=0, candidates=0, wall_ms=0),
        )
        g["n"] += 1
        g["correct"] += int(row["solved"])
        g["false_accept"] += int(row["passed"] and not row["solved"])
        for k in ["queries", "candidates", "wall_ms"]:
            g[k] += row[k]
    # Same total number of calls; no oracle beyond queried points for the learner.
    probes = []
    for name, f in [
        ("root", np.sqrt),
        ("square", np.square),
        ("sin", np.sin),
        ("exp", np.exp),
        ("offset", lambda x: np.sqrt(1 + x * x)),
        ("rare", lambda x: x + (x > 1.62) * (x < 1.74)),
    ]:
        for active in (False, True):
            t0 = time.perf_counter()
            x, y = explore(f, np.linspace(0.1, 1.9, 41), active=active)
            z = np.array([0.235, 1.124])
            r = solve(x, y, (z, f(z)))
            w = np.linspace(0.11, 1.89, 101)
            ok = bool(r["passed"] and np.allclose(apply(r["tool"], w), f(w)))
            probes.append(
                dict(
                    name=name,
                    active=active,
                    x=x.tolist(),
                    solved=ok,
                    wall_ms=1000 * (time.perf_counter() - t0),
                )
            )
    report = dict(
        cpu_s=time.process_time() - cpu,
        wall_s=time.perf_counter() - t,
        meta=meta,
        groups=groups,
        probes=probes,
    )
    for n, data in [("prospective", report), ("traces", records)]:
        Path("studies/" + n + ".json").write_text(
            json.dumps(data, indent=2, allow_nan=False)
        )
    print(json.dumps(groups, indent=1))


if __name__ == "__main__":
    main()
