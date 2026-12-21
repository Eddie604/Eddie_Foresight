"""Noninteractive study. A held-out seed changes task parameters, not the task author."""

import random, hashlib, sys, gzip, json, math, statistics
from pathlib import Path
from time import perf_counter_ns, process_time
from collections import Counter
from rinko.discovery import Workshop, Tool, distinguishing, encode, follow
from rinko.linear import LinearTool, separate
from .cases import suite, external, finite, numeric

ROOT = Path(__file__).resolve().parent


def additional(seed):
    # No input device, state number, class name, or oracle code goes to the learner.
    r = random.Random(seed)
    a, b, c = r.sample(range(3), 3)
    levels = r.randint(3, 6)

    def move(x, i):
        return min(levels, max(0, x + int(i == a) - int(i == b)))

    def flag(x, i):
        return (not x) if i == c else x

    def joint(x, i):
        return move(x[0], i), flag(x[1], i)

    order = r.sample(range(3), 3)

    def queue(x, i):
        return (x + order[i]) % 5

    return [
        finite("reservoir", 3, 0, move, lambda x: x == levels),
        finite("flip", 3, False, flag, lambda x: "red" if x else "blue"),
        finite("relay", 3, (0, False), joint, lambda x: x[0] if x[1] else -1),
        finite("change", 3, levels, move, lambda x: "L" if x < 2 else "H"),
        finite("unrelated", 3, 0, queue, lambda x: x <= 1),
        finite("relabel", 3, 0, move, lambda x: bool(x % 2)),
        finite("recall", 3, (0, False), joint, lambda x: int(x[1]) + 2 * x[0]),
        finite("rotate", 3, 0, queue, lambda x: "A" if x == 3 else "B"),
    ]


def evaluate(ws, case, seed, mode):
    attempts = []

    def observe(w):
        attempts.append(w)
        return case.oracle(w)

    start = perf_counter_ns()
    r = ws.discover(
        case.k,
        observe,
        seed=seed,
        explore=mode != "initial",
        allow_linear=mode != "finite",
    )
    saved = ws.dump()
    elapsed = (perf_counter_ns() - start) / 1e6
    words = set(attempts)
    assert len(words) == len(attempts) == len(r.record)
    assert r.units == sum(20 + len(w) for w in attempts) <= 4800
    assert all(case.oracle(w) == y for w, y, _ in r.record)
    if r.tool:
        assert all(r.tool(w) == y for w, y, _ in r.record)
    for d in r.rejects:
        a, b = d["witness"]
        assert follow(d["rows"], a) == follow(d["rows"], b) and case.oracle(
            a
        ) != case.oracle(b)
    for d in r.splits:
        if "tests" in d:
            a, b = d["prefix"]
            assert all(case.oracle(a + e) == case.oracle(b + e) for e in d["tests"])
            assert case.oracle(a + d["suffix"]) != case.oracle(b + d["suffix"])
    proof = "sampled"
    ce = None
    if not r.tool:
        proof = "abstain"
    elif type(r.tool) == type(case.truth):
        ce = (distinguishing if isinstance(r.tool, Tool) else separate)(
            r.tool, case.truth
        )
        proof = "proved" if ce is None else "refuted"
        if ce is not None:
            assert r.tool(ce) != case.oracle(ce)
    rng = random.Random(1000000 + seed)
    tests = []
    while len(tests) < 64:
        w = tuple(rng.randrange(case.k) for _ in range(rng.randrange(36, 73)))
        if w not in words and w not in tests:
            tests.append(w)
    true = [case.oracle(w) for w in tests]
    start = perf_counter_ns()
    guesses = [r.tool(w) for w in tests] if r.tool else [None] * len(tests)
    runtime = (perf_counter_ns() - start) / 1e6
    errors = sum(a != b for a, b in zip(true, guesses))
    if proof == "proved":
        assert errors == 0
    if not ce and errors and r.tool:
        ce = next(w for w, v, y in zip(tests, true, guesses) if v != y)
    n = len(saved.encode())
    ts = len(encode(r.tool.dump())) if r.tool else 0
    cost = 2 * errors + r.cost + 0.01 * (runtime + elapsed) + 0.01 * (n + ts) / 1024
    return dict(
        family=case.group,
        seed=seed,
        kind=r.origin,
        proof=proof,
        ce=ce,
        errors=errors,
        fees=r.cost,
        queries=len(words),
        fit_ms=elapsed,
        run_ms=runtime,
        state_bytes=n,
        tool_bytes=ts,
        cost=cost,
        record=r.dump(),
    )


def stats(rows):
    return {
        k: round(sum(r[k] for r in rows), 3)
        for k in ["cost", "errors", "fees", "queries", "fit_ms", "run_ms"]
    } | dict(
        proofs=dict(Counter(r["proof"] for r in rows)),
        kinds=dict(Counter(r["kind"] for r in rows)),
    )


def run(seed, count, filename):
    start = process_time()
    results = []
    summary = {}
    for g in ("structured", "novel", "python"):
        perf = {}
        for mode in (
            "cold",
            "copy",
            "single",
            "quotient",
            "product",
            "initial",
            "finite",
            "live",
            "transfer",
        ):
            if g == "structured" and mode == "transfer":
                continue
            group = []
            bills = []
            sources = []
            for i in range(count):
                sequence = seed + 501 * i
                ws = Workshop(
                    mode if mode not in ("initial", "finite", "transfer") else "live"
                )
                if mode == "transfer":
                    pre = [
                        evaluate(ws, c, sequence + 300 + j, "live")
                        for j, c in enumerate(suite(sequence + 321)[:18])
                    ]
                    sources.extend(pre)
                    results.append(
                        dict(group="source-" + g, mode=mode, path=i, rows=pre)
                    )
                    ws = Workshop.restore(ws.dump())
                cases = {
                    "structured": suite,
                    "novel": additional,
                    "python": lambda seed: external(),
                }[g](sequence)
                rows = [
                    evaluate(ws, c, sequence + j, mode) for j, c in enumerate(cases)
                ]
                group.extend(rows)
                bills.append(sum(r["cost"] for r in rows))
                results.append(dict(group=g, mode=mode, path=i, rows=rows))
            a = stats(group)
            a["bills"] = bills
            if sources:
                a["source"] = stats(sources)
            perf[mode] = a
            print(g, mode, a["cost"], a["errors"], a["proofs"], flush=True)
        for mode, val in perf.items():
            diff = [c - v for c, v in zip(perf["cold"]["bills"], val["bills"])]
            m = statistics.mean(diff)
            se = statistics.stdev(diff) / math.sqrt(count) if count > 1 else 0
            val["saving"] = (
                [round(z, 3) for z in (m, m - 2.201 * se, m + 2.201 * se)]
                if count == 12
                else [m]
            )
        summary[g] = perf
    out = dict(seed=seed, count=count, cpu=process_time() - start, summary=summary)
    (ROOT / (filename + ".json")).write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    with gzip.open(ROOT / (filename + ".json.gz"), "wt") as f:
        json.dump(results, f, separators=(",", ":"))


if __name__ == "__main__":
    import secrets

    paths = [
        Path("rinko/discovery.py"),
        Path("rinko/linear.py"),
        ROOT / "cases.py",
        Path(__file__),
        ROOT / "protocol.md",
    ]
    seal = ROOT / "freeze.json"
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if not seal.exists():
        seal.write_text(
            json.dumps(dict(seed=secrets.randbits(40), files=hashes), indent=2)
        )
    lock = json.loads(seal.read_bytes())
    assert lock["files"] == hashes
    run(lock["seed"], 12, "replay" if (ROOT / "results.json").exists() else "results")
