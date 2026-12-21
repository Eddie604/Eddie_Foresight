from pathlib import Path

"""Repeatable tasks with unannounced switches and strictly held-out scoring."""
import random, sys, json, hashlib, secrets, gzip
from collections import Counter
from time import process_time, perf_counter_ns
from .study import ROOT, stats
from .cases import finite, external, Case
from rinko.discovery import Tool, distinguishing, Workshop
from rinko.continual import Researcher


def hidden(seed):
    rng = random.Random(seed)
    a, b, c = rng.sample(range(3), 3)

    def servo(x, i):
        return min(4, max(0, x + int(i == a) - int(i == c)))

    def rotor(x, i):
        return (x + int(i == b)) % 4

    models = [
        finite("phase", 3, 0, servo, lambda x: x >= 3),
        finite("rotation", 3, 0, rotor, lambda x: x == 3),
        finite("reverse", 3, 0, servo, lambda x: x == 0),
        finite(
            "conjunction",
            3,
            (0, 0),
            lambda x, i: (servo(x[0], i), (x[1] + int(i == a)) % 2),
            lambda x: x[0] > 1 and x[1] == 0,
        ),
    ]
    seq = []
    for _ in range(3):
        rng.shuffle(models)
        for m in models:
            seq.extend([m] * rng.randint(1, 4))
    return seq


def strings(seed):
    # Different target implementations, no executable reference visible to the agent.
    rng = random.Random(seed)
    from re import fullmatch

    tests = [
        str.isidentifier,
        str.istitle,
        str.isspace,
        str.isupper,
        str.islower,
        str.isalnum,
        lambda x: bool(fullmatch("([bB]_|b)*", x)),
    ]
    chars = "bB_ "
    cases = [
        Case("interface" + str(j), lambda w, f=f: f("".join(chars[i] for i in w)), 4)
        for j, f in enumerate(tests)
    ]
    result = []
    for i in range(2):
        rng.shuffle(cases)
        for t in cases:
            result += [t] * rng.randint(1, 3)
    return result


def run(seed):
    clock = process_time()
    out = []
    report = {}
    for group, generator in [
        ("drift", hidden),
        ("interfaces", strings),
        ("single", lambda s: external()),
    ]:
        S = {}
        for mode in ("cold", "rebuild", "uniform", "recent", "directed"):
            allrows = []
            paths = []
            for i in range(12):
                seq = seed + 501 * i
                cases = generator(seq)
                agent = Researcher(mode) if mode != "cold" else Workshop("cold")
                rows = []
                for j, c in enumerate(cases):
                    charged = []

                    def call(w):
                        charged.append(w)
                        return c.oracle(w)

                    start = perf_counter_ns()
                    if mode == "cold":
                        r = agent.discover(c.k, call, seed=seq + j)
                    else:
                        r = agent.investigate(c.k, call, seed=seq + j)
                    state = agent.dump()
                    elapsed = (perf_counter_ns() - start) * 1e-6
                    assert len(set(charged)) == len(charged) == len(r.record)
                    assert r.units == sum(20 + len(w) for w in charged) <= 4800
                    assert (
                        all(r.tool(w) == y for w, y, m in r.record) if r.tool else True
                    )
                    rng = random.Random(seq + 1000000 + j)
                    # Probe structured tails (long repetitions) and independent long walks.
                    tests = []
                    for t in range(64):
                        n = rng.randrange(36, 73)
                        if t < 32:
                            run = (rng.randrange(c.k),) * n
                            pad = tuple(rng.randrange(c.k) for _ in range(t % 4))
                            tests.append(run + pad if t % 2 else pad + run)
                        else:
                            tests.append(tuple(rng.randrange(c.k) for _ in range(n)))
                    true = [c.oracle(w) for w in tests]
                    start = perf_counter_ns()
                    pred = [r.tool(w) for w in tests] if r.tool else [None] * 64
                    elapsed2 = (perf_counter_ns() - start) * 1e-6
                    overlap = sum(w in charged for w in tests)
                    assert overlap == 0
                    errors = sum(u != v for u, v in zip(true, pred))
                    longerr = sum(u != v for u, v in zip(true[32:], pred[32:]))
                    proof = "sampled"
                    ce = None
                    if r.tool is None:
                        proof = "abstain"
                    elif c.truth and isinstance(r.tool, Tool):
                        ce = distinguishing(c.truth, r.tool)
                        proof = "refuted" if ce is not None else "proved"
                        if ce is None:
                            assert not errors
                    mem = (
                        len(state.encode()) + len(json.dumps(r.tool.dump()).encode())
                        if r.tool
                        else len(state.encode())
                    )
                    price = (
                        2 * errors + r.cost + 0.01 * (elapsed + elapsed2 + mem / 1024)
                    )
                    rows.append(
                        dict(
                            family=c.group,
                            j=j,
                            seed=seq + j,
                            kind=r.origin,
                            proof=proof,
                            cost=price,
                            errors=errors,
                            fees=r.cost,
                            queries=len(charged),
                            run_ms=elapsed2,
                            fit_ms=elapsed,
                            overlap=overlap,
                            longerr=longerr,
                            mem=mem,
                            ce=ce,
                            record=r.dump(),
                        )
                    )
                paths.append(sum(row["cost"] for row in rows))
                allrows += rows
                out.append(dict(group=group, mode=mode, path=i, rows=rows))
            S[mode] = stats(allrows) | dict(
                paths=paths,
                n=len(allrows),
                overlap=sum(r["overlap"] for r in allrows),
                longerr=sum(r["longerr"] for r in allrows),
                targeted=sum(
                    m == "separate"
                    for r in allrows
                    for w, y, m in r["record"]["record"]
                ),
            )
            print(
                group,
                mode,
                S[mode]["n"],
                S[mode]["errors"],
                round(S[mode]["cost"]),
                S[mode]["proofs"],
                S[mode]["targeted"],
                flush=True,
            )
        report[group] = S
    name = "followup-replay" if (ROOT / "followup.json").exists() else "followup"
    (ROOT / (name + ".json")).write_text(
        json.dumps(dict(summary=report, cpu=process_time() - clock), indent=2)
    )
    with gzip.open(ROOT / (name + ".json.gz"), "wt") as f:
        json.dump(out, f, separators=(",", ":"))


if __name__ == "__main__":
    paths = [
        Path("rinko/continual.py"),
        Path("rinko/discovery.py"),
        Path("rinko/linear.py"),
        ROOT / "cases.py",
        ROOT / "followup.md",
        Path(__file__),
    ]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    path = ROOT / "followup-lock.json"
    if not path.exists():
        path.write_text(
            json.dumps(dict(files=hashes, seed=secrets.randbits(40)), indent=2)
        )
    info = json.loads(path.read_bytes())
    assert info["files"] == hashes
    run(info["seed"])
