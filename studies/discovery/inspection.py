"""Extra challenges. No online access to the scorer."""

import json, secrets, hashlib, random, gzip
from pathlib import Path
from collections import Counter
from time import perf_counter_ns, process_time
from .cases import finite
from .study import ROOT
from .followup import hidden, strings
from rinko.continual import Researcher
from rinko.discovery import distinguishing, Tool
from rinko.inspection import inspect, verify_observations


def archival(seed):
    # Repeated capacity changes, relabelling, new mode and eventually an old mode.
    rng = random.Random(seed)
    a, b, c = rng.sample(range(3), 3)
    width = rng.randrange(3, 7)

    def turn(x, i):
        if i == a:
            return (x + 1) % width
        if i == b:
            return 0
        return (2 * x + 1) % width

    def store(x, i):
        if i == c:
            return 0
        return min(3, x + 1) if i == a else max(0, x - 1)

    group = [
        finite("indicator", 3, 0, turn, lambda x: x == width - 1),
        finite("meter", 3, 0, store, lambda x: x > 1),
        finite("alert", 3, 0, store, lambda x: x == 3),
        finite("routing", 3, 0, turn, lambda x: int(x % 2)),
    ]
    seq = []
    for _ in range(2):
        rng.shuffle(group)
        for arm in group:
            seq.extend([arm] * rng.randint(1, 4))
    return seq


def main():
    files = [
        Path("rinko") / n
        for n in ("inspection.py", "discovery.py", "continual.py", "linear.py")
    ]
    files += [
        Path(__file__),
        ROOT / "followup.py",
        ROOT / "cases.py",
        ROOT / "inspection.md",
    ]
    h = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    lock = ROOT / "inspection-lock.json"
    if not lock.exists():
        lock.write_text(json.dumps(dict(seed=secrets.randbits(40), files=h), indent=2))
    data = json.loads(lock.read_bytes())
    assert data["files"] == h
    prefix = (
        "inspection-replay" if (ROOT / "inspection.json").exists() else "inspection"
    )
    start = process_time()
    results = []
    summary = {}
    for g, f in [("archival", archival), ("drift", hidden), ("interfaces", strings)]:
        summary[g] = {}
        for policy in ("none", "random", "systematic"):
            rows = []
            for i in range(12):
                seed = data["seed"] + i * 501
                agent = Researcher()
                for j, c in enumerate(f(seed)):
                    t = perf_counter_ns()
                    r = inspect(agent, c.k, c.oracle, policy=policy, seed=seed + j)
                    state = agent.dump()
                    n = len(state.encode()) + (
                        len(json.dumps(r.tool.dump())) if r.tool else 0
                    )
                    fit = (perf_counter_ns() - t) / 1e6
                    assert len(r.ledger) == len(set(w for w, y, m in r.ledger))
                    assert r.units <= 4800
                    assert all(c.oracle(w) == v for w, v, m in r.ledger)
                    assert not r.tool or all(r.tool(w) == v for w, v, m in r.ledger)
                    if r.certificate:
                        assert verify_observations(r.tool, r.ledger) == r.certificate
                    valid = None
                    witness = None
                    if c.truth and isinstance(r.tool, Tool):
                        witness = distinguishing(c.truth, r.tool)
                        valid = witness is None
                        if (
                            r.certificate
                            and len(c.truth.rows)
                            <= r.certificate["requires_max_states"]
                        ):
                            assert valid
                    rng = random.Random(seed + 1000000 + j)
                    tests = []
                    for z in range(64):
                        length = rng.randint(36, 72)
                        if z < 32:
                            block = (rng.randrange(c.k),) * length
                            pad = tuple(rng.randrange(c.k) for _ in range(z % 4))
                            tests.append(block + pad if z % 2 else pad + block)
                        else:
                            tests.append(
                                tuple(rng.randrange(c.k) for _ in range(length))
                            )
                    assert not set(tests).intersection(w for w, y, m in r.ledger)
                    t = perf_counter_ns()
                    pred = [r.tool(w) for w in tests] if r.tool else [None] * 64
                    ms = fit + (perf_counter_ns() - t) / 1e6
                    errors = sum(v != c.oracle(w) for w, v in zip(tests, pred))
                    price = r.units / 20 + 2 * errors + 0.01 * (n / 1024 + ms)
                    rows.append(
                        dict(
                            path=i,
                            index=j,
                            family=c.group,
                            valid=valid,
                            ce=witness,
                            errors=errors,
                            cost=price,
                            bytes=n,
                            ms=ms,
                            record=r.dump(),
                        )
                    )
            s = dict(
                n=len(rows),
                errors=sum(r["errors"] for r in rows),
                cost=round(sum(r["cost"] for r in rows), 3),
                exact=dict(Counter(str(r["valid"]) for r in rows)),
                changed=sum(bool(r["record"]["failures"]) for r in rows),
                certificates=sum(bool(r["record"]["certificate"]) for r in rows),
                abstain=sum(not r["record"]["tool"] for r in rows),
            )
            print(g, policy, s, flush=True)
            s["paths"] = [
                sum(r["cost"] for r in rows if r["path"] == i) for i in range(12)
            ]
            summary[g][policy] = s
            results.append(dict(group=g, mode=policy, rows=rows))
    with gzip.open(ROOT / (prefix + ".json.gz"), "wt") as arch:
        json.dump(results, arch, separators=(",", ":"))
    (ROOT / (prefix + ".json")).write_text(
        json.dumps(dict(summary=summary, cpu=process_time() - start), indent=2)
    )


if __name__ == "__main__":
    main()
