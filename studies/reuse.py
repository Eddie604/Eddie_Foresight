"""Follow-up to delayed.py. Give every predictor all 15 labels before grading."""

import gzip
import json
import secrets
import sys
import time

import numpy as np
from rinko.evolution import fit
from rinko.feedback import trial
from rinko.reuse import refit
from rinko.online import learn
from .transfer_stream import BASE, FILES, digest, metric
from .frontier_cases import streams as other
from .sealed_domains import streams

LOCK = BASE / "reuse_lock.json"
ARMS = ("reuse", "equal15", "cv15", "constant15", "online15", "reset15")


def freeze():
    files = FILES + [
        "rinko/online.py",
        "rinko/feedback.py",
        "rinko/reuse.py",
        "studies/frontier_cases.py",
        "studies/reuse.py",
    ]
    with LOCK.open("x") as f:
        json.dump(
            dict(
                hashes={k: digest(k) for k in files},
                seeds=[secrets.randbits(31) for _ in range(3)],
                gate="Same score and prices. Compare reuse against equal15, cv15, constant15, online15, reset15 on each domain and overall. Fifteen revealed labels. New samples of known families.",
            ),
            f,
            indent=2,
        )


def run():
    lock = json.loads(LOCK.read_text())
    if any(digest(k) != v for k, v in lock["hashes"].items()):
        raise ValueError("changed experiment")
    rows = []
    start = time.perf_counter()
    cpu = time.process_time()
    for seed in lock["seeds"]:
        rng = np.random.default_rng(seed)
        tasks = {**streams(seed), **other(seed)}
        states = {}
        for name in rng.permutation(list(tasks)).tolist():
            states.pop("reset15", None)
            for i, (x, y, z, truth) in enumerate(tasks[name]):
                key = int(rng.integers(2**30))
                idx = rng.permutation(len(z))
                fb, test = idx[:3], idx[3:]
                for arm in rng.permutation(ARMS).tolist():
                    then = time.perf_counter()
                    state = states.get(arm)
                    labels = len(y) + 3
                    info = {}
                    if arm in ("reuse", "reset15"):
                        m, state, info = refit(x, y, z[fb], truth[fb], state, seed=key)
                        pred = m.predict(z[test])
                        info["weights"] = m.weights.tolist()
                        solves = 2 * sum(a.audit["solves"] for a in m.models)
                    else:
                        xx, yy = np.vstack([x, z[fb]]), np.r_[y, truth[fb]]
                        if arm == "equal15":
                            m = trial(xx, yy, state, seed=key)
                            state = {"experts": [a.state for a in m.models]}
                            pred = m.predict(z[test])
                            solves = sum(a.audit["solves"] for a in m.models)
                        else:
                            if arm == "cv15":
                                m = fit(xx, yy, mode="cv", seed=key)
                            else:
                                m = learn(xx, yy, state, policy=arm[:-2], seed=key)
                            state = m.state
                            pred = m.predict(z[test])
                            solves = m.audit["solves"]
                    states[arm] = state
                    size = len(json.dumps(state, allow_nan=False))
                    seconds = time.perf_counter() - then
                    loss, rel = metric(truth[test], pred)
                    rows.append(
                        dict(
                            domain=name,
                            seed=seed,
                            i=i,
                            arm=arm,
                            loss=loss,
                            rel=rel,
                            net_loss=loss + 0.01 * seconds + 1e-5 * labels,
                            seconds=seconds,
                            solves=solves,
                            size=size,
                            labels=labels,
                            **info,
                        )
                    )
        print("completed", seed, flush=True)
    with gzip.open(BASE / "reuse.jsonl.gz", "wt", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    out = dict(
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time() - cpu,
        domains=list(tasks),
    )
    for arm in ARMS:
        out[arm] = {}
        for name in ["all", *tasks]:
            g = [r for r in rows if r["arm"] == arm and name in ("all", r["domain"])]
            stats = {
                k: sum(r[k] for r in g)
                for k in ["loss", "net_loss", "seconds", "solves", "labels"]
            }
            stats.update(n=len(g), peak_state_bytes=max(r["size"] for r in g))
            for k in ["loss", "net_loss"]:
                stats[k] /= len(g)
            out[arm][name] = stats
        print(arm, out[arm]["all"])
    (BASE / "reuse_results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--freeze"]:
        freeze()
    elif not sys.argv[1:]:
        run()
    else:
        raise SystemExit("use --freeze once or no arguments to evaluate")
