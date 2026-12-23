"""Prospective repair challenge. Keep the original experiment and its failures intact."""

import gzip
import json
import secrets
import sys
import time

from .transfer_stream import BASE, FILES, digest, metric
from rinko.online import learn
from rinko.evolution import fit
import numpy as np

TASKS = "studies/frontier_cases.py"
LOCK = BASE / "frontier_lock.json"
ARMS = (
    "online",
    "constant",
    "frozen",
    "random",
    "base",
    "single",
    "restart",
    "cv",
    "evolve",
    "net",
)
OFFLINE = ("evolve", "net")


def freeze():
    hashes = {
        k: digest(k) for k in FILES + [TASKS, "studies/frontier.py", "rinko/online.py"]
    }
    if (
        hashes[TASKS]
        != "9358de989e17e9851d21d179bfda36ecd519c84041126b2fccaa06b5cdc6e6ad"
    ):
        raise ValueError("challenge changed")
    with LOCK.open("x") as f:
        json.dump(
            dict(
                hashes=hashes,
                arms=ARMS,
                seeds=[secrets.randbits(31) for _ in range(4)],
                gate="Same endpoint/prices as transfer_stream. Online must beat ALL baselines in mean gross and charged loss on each domain, including first 8 after switches. Also compare each phase's last four against first four and paired restart. Report all failures.",
            ),
            f,
            indent=2,
        )


def run():
    lock = json.loads(LOCK.read_text())
    if any(digest(k) != v for k, v in lock["hashes"].items()):
        raise ValueError("sources changed")
    from .frontier_cases import streams

    train = json.loads((BASE / "prior_training.json").read_text())["training"]
    train_cost = (
        train["teacher_and_data_wall_s"] + train["optimization_and_save_wall_s"]
    ) * 0.01
    train_cost += 1.0e-5 * train["tasks"] * (train["queries"] + train["support"])
    start = time.perf_counter()
    cpu = time.process_time()
    rows = []
    for rep, seed in enumerate(lock["seeds"]):
        tasks = streams(seed)
        domains = list(tasks)
        assert len(tasks) == 4 and all(len(v) == 16 for v in tasks.values())
        rng = np.random.default_rng(seed)
        order = domains[rep:] + domains[:rep]
        states = {}
        for block, name in enumerate(order):
            states.pop("restart", None)
            for i, (x, y, z, truth) in enumerate(tasks[name]):
                key = int(rng.integers(2**30))
                for arm in rng.permutation(ARMS).tolist():
                    before = time.perf_counter()
                    if arm in (*OFFLINE, "cv"):
                        model = fit(x, y, states.get(arm), mode=arm, seed=key)
                    else:
                        policy = "online" if arm == "restart" else arm
                        model = learn(x, y, states.get(arm), policy=policy, seed=key)
                    prediction = model.predict(z)
                    states[arm] = model.state
                    size = len(json.dumps(model.state, allow_nan=False))
                    seconds = time.perf_counter() - before
                    loss, rel = metric(truth, prediction)
                    rows.append(
                        dict(
                            domain=name,
                            arm=arm,
                            seed=seed,
                            block=block,
                            i=i,
                            loss=loss,
                            rel=rel,
                            seconds=seconds,
                            labels=len(y),
                            size=size,
                            **model.audit,
                        )
                    )
        print("finished", rep, flush=True)
    output = dict(
        domains=domains,
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time() - cpu,
    )
    with gzip.open(BASE / "frontier.jsonl.gz", "wt", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    for arm in ARMS:
        data = [r for r in rows if r["arm"] == arm]

        def stats(g):
            loss = sum(r["loss"] for r in g) / len(g)
            wall = sum(r["seconds"] for r in g)
            add = train_cost / len(data) if arm in OFFLINE else 0.0
            net = (
                loss
                + add
                + (0.01 * wall + 1.0e-5 * sum(r["labels"] for r in g)) / len(g)
            )
            return dict(
                n=len(g),
                loss=loss,
                net_loss=net,
                seconds=wall,
                changes=sum(r["changed"] for r in g),
                solves=sum(r["solves"] for r in g),
                active=sum(bool(r["rules"]) for r in g),
                peak_state_bytes=max(r["size"] for r in g),
                capped=sum(r["rel"] > 100 for r in g),
            )

        out = {"all": stats(data)}
        for name in domains:
            g = [r for r in data if r["domain"] == name]
            out[name] = stats(g)
            out[name]["switch"] = stats([r for r in g if r["block"] and r["i"] < 8])
            out[name]["early"] = stats([r for r in g if r["i"] % 8 < 4])
            out[name]["late"] = stats([r for r in g if r["i"] % 8 >= 4])
        output[arm] = out
        print(
            arm,
            *[round(out[k]["loss"], 6) for k in ["all"] + domains],
            round(out["all"]["net_loss"], 6),
        )
    (BASE / "frontier_results.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--freeze"]:
        freeze()
    elif not sys.argv[1:]:
        run()
    else:
        raise SystemExit("use --freeze once or no arguments to evaluate")
