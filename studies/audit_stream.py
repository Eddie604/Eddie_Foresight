"""Check hashes and recompute paired results from the published traces."""

from collections import defaultdict
import gzip
import json
from statistics import mean
from .transfer_stream import BASE, digest


def report(prefix, focal, controls):
    lock = json.loads((BASE / f"{prefix}_lock.json").read_text())
    assert all(digest(k) == v for k, v in lock["hashes"].items())
    result = json.loads((BASE / f"{prefix}_results.json").read_text())
    with gzip.open(BASE / f"{prefix}.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    print(
        prefix,
        len(rows),
        "wall",
        result.get("evaluation_wall", result.get("wall_s")),
        "cpu",
        result.get("evaluation_cpu", result.get("cpu_s")),
    )
    from . import delayed, reuse

    arms = lock.get("arms", delayed.ARMS if prefix == "feedback" else reuse.ARMS)
    joined = defaultdict(dict)
    for r in rows:
        k = r["seed"], r["domain"], r["i"]
        assert r["arm"] not in joined[k]
        joined[k][r["arm"]] = r
    for group in joined.values():
        assert set(group) == set(arms)
    for arm in arms:
        d = result[arm]["all"]
        assert abs(mean(g[arm]["loss"] for g in joined.values()) - d["loss"]) < 1.0e-10
    print("focal", result[focal]["all"])
    for c in controls:
        domains = result["domains"]
        per = [result[c][d]["net_loss"] - result[focal][d]["net_loss"] for d in domains]
        margins = [
            mean(
                g[c]["loss"] - g[focal]["loss"] for k, g in joined.items() if k[0] == s
            )
            for s in lock["seeds"]
        ]
        print(
            c,
            "net wins",
            sum(v > 0 for v in per),
            "/",
            len(per),
            "seed margins gross",
            *[round(v, 6) for v in margins],
        )
    if prefix in ("frontier", "stream"):
        g = [result[focal][d] for d in result["domains"] if not d.startswith("stress")]
        print(
            "late wins",
            sum(d["late"]["net_loss"] < d["early"]["net_loss"] for d in g),
            "post-switch wins",
            sum(
                int(
                    d["switch"]["net_loss"]
                    < result[controls[0]][k]["switch"]["net_loss"]
                )
                for k, d in zip(result["domains"], g)
                if d["switch"]
            ),
        )
        trace = [g[focal] for g in joined.values() if g[focal]["changed"]]
        if trace:
            print("first switch", trace[0]["update"], "->", trace[0]["winner"])
    if prefix == "reuse":
        for d in result["domains"]:
            print(d, *[round(result[a][d]["net_loss"], 6) for a in [focal, *controls]])


if __name__ == "__main__":
    report("stream", "evolve", ["reset", "fixed", "static", "cv"])
    report("frontier", "online", ["restart", "constant", "random", "cv"])
    report("feedback", "adaptive", ["reset", "equal", "constant", "cv15"])
    report("reuse", "reuse", ["reset15", "equal15", "constant15", "online15", "cv15"])
