"""Freeze first. Only the evaluator handles query targets."""

import gzip
import hashlib
import json
import secrets
import sys
import time
from pathlib import Path
from rinko.evolution import fit, MODES
import numpy as np

BASE = Path(__file__).parent
LOCK = BASE / "stream_lock.json"
FILES = [
    "rinko/evolution.py",
    "rinko/induction.py",
    "rinko/prior.py",
    "rinko/prior.npz",
    "studies/train_prior.py",
    "studies/sealed_domains.py",
    "studies/transfer_stream.py",
]
ARMS = (*MODES, "reset", "scramble", "ridge")
SEALED = "3b96a3569a10e3a4410b80ccd0c0cad7008a5e30fcaad31070486c5ed5c8cfbd"


def digest(name):
    b = (BASE.parent / name).read_bytes()
    return hashlib.sha256(
        b if name.endswith(".npz") else b.replace(b"\r\n", b"\n")
    ).hexdigest()


def freeze():
    hashes = {name: digest(name) for name in FILES}
    if hashes["studies/sealed_domains.py"] != SEALED:
        raise ValueError("challenge changed")
    with LOCK.open("x") as f:
        json.dump(
            dict(
                seeds=[secrets.randbits(30) for _ in range(3)],
                hashes=hashes,
                endpoint="mean log(1+min(100,RMSE/max(test_sd,1e-9))) + 0.01 per wall second + 1e-5 per acquired label including training once per arm",
                gate="On every nonstress domain beat every static baseline and reset, net and gross, both across all tasks and on first eight after switch. Beat fixed over whole stream. Improve final vs first eight within every primary domain. Report stress separately.",
                arms=ARMS,
            ),
            f,
            indent=2,
        )


def metric(y, z):
    if not np.isfinite(z).all():
        raise ValueError("nonfinite")
    rel = float(np.sqrt(np.mean((z - y) ** 2)) / max(y.std(), 1.0e-9))
    return float(np.log1p(min(100.0, rel))), rel


def run():
    lock = json.loads(LOCK.read_text())
    if any(digest(k) != v for k, v in lock["hashes"].items()):
        raise ValueError("frozen sources changed")
    from .sealed_domains import streams

    train = json.loads((BASE / "prior_training.json").read_text())["training"]
    total_train = train["tasks"] * (train["queries"] + train["support"])
    train_s = train["teacher_and_data_wall_s"] + train["optimization_and_save_wall_s"]
    rows = []
    begin = time.perf_counter()
    cpu = time.process_time()
    for seed in lock["seeds"]:
        cases = streams(seed)
        rng = np.random.default_rng(seed)
        primary = [k for k in cases if not k.startswith("stress")]
        rng.shuffle(primary)
        order = primary + [k for k in cases if k.startswith("stress")]
        states = {}
        for block, domain in enumerate(order):
            states.pop("reset", None)
            for i, (x, y, z, truth) in enumerate(cases[domain]):
                key = int(rng.integers(2**30))
                for arm in rng.permutation(ARMS).tolist():
                    start = time.perf_counter_ns()
                    if arm == "ridge":
                        sx = np.column_stack((np.ones(len(x)), x))
                        v = np.linalg.solve(
                            sx.T @ sx + 1e-3 * np.eye(sx.shape[1]), sx.T @ y
                        )
                        pred = v[0] + z @ v[1:]
                        audit = dict(
                            solves=1,
                            programs=1,
                            shadows=0,
                            changed=False,
                            share=0,
                            rules=[],
                        )
                        size = 0
                    else:
                        mode = "evolve" if arm in ("reset", "scramble") else arm
                        support = (
                            np.random.default_rng(key).permutation(y)
                            if arm == "scramble"
                            else y
                        )
                        model = fit(x, support, states.get(arm), mode=mode, seed=key)
                        pred = model.predict(z)
                        states[arm] = model.state
                        audit = model.audit
                        size = len(json.dumps(model.state, allow_nan=False))
                    elapsed = (time.perf_counter_ns() - start) * 1e-9
                    loss, rel = metric(truth, pred)
                    rows.append(
                        dict(
                            seed=seed,
                            domain=domain,
                            block=block,
                            i=i,
                            arm=arm,
                            loss=loss,
                            rel=rel,
                            elapsed=elapsed,
                            labels=len(x),
                            size=size,
                            **audit,
                        )
                    )
        print("completed", seed, len(rows), flush=True)
    domains = list(cases)
    out = dict(
        training=train,
        total_training_labels=total_train,
        domains=domains,
        evaluation_wall=time.perf_counter() - begin,
        evaluation_cpu=time.process_time() - cpu,
    )
    with gzip.open(BASE / "stream.jsonl.gz", "wt", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    for arm in ARMS:
        data = [r for r in rows if r["arm"] == arm]
        paid = arm not in ("cv", "symbolic", "ridge")

        def stats(group):
            wall = sum(r["elapsed"] for r in group)
            labels = sum(r["labels"] for r in group)
            loss = sum(r["loss"] for r in group)
            cost = 0.01 * wall + 1.0e-5 * labels
            if paid:
                cost += (0.01 * train_s + 1.0e-5 * total_train) * len(group) / len(data)
            return dict(
                n=len(group),
                loss=loss / len(group),
                net_loss=(loss + cost) / len(group),
                seconds=wall,
                changes=sum(r["changed"] for r in group),
                solves=sum(r["solves"] for r in group),
                shadow_steps=sum(r["shadows"] for r in group),
                peak_state_bytes=max(r["size"] for r in group),
                active=sum(bool(r["rules"]) for r in group),
                composite_share=float(np.mean([r["share"] for r in group])),
                capped=sum(r["rel"] > 100 for r in group),
            )

        report = {
            "all": stats(data),
            "primary": stats([r for r in data if not r["domain"].startswith("stress")]),
        }
        for name in domains:
            group = [r for r in data if r["domain"] == name]
            report[name] = stats(group)
            report[name]["late"] = stats([r for r in group if r["i"] >= 16])
            switch = [r for r in group if r["block"] > 0 and r["i"] < 8]
            report[name]["switch"] = stats(switch) if switch else None
            report[name]["early"] = stats([r for r in group if r["i"] < 8])
        out[arm] = report
        print(
            arm,
            *[round(report[name]["loss"], 5) for name in ["all", "primary", *domains]],
            round(report["primary"]["net_loss"], 6),
        )
    (BASE / "stream_results.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--freeze"]:
        freeze()
    elif not sys.argv[1:]:
        run()
    else:
        raise SystemExit("use --freeze once or no arguments to evaluate")
