"""Prospective black boxes. The solver is frozen before constructing any world."""

from pathlib import Path
import hashlib
import json
from time import perf_counter, process_time
import numpy as np
from rinko.world_cycle import MODES, WorldCycle

HERE = Path(__file__)
LOCK = "29aebe2ed5e92662551816a1e2fc29a0392f4a3906723f4697a6282421de8d8f"
SEEDS = (28526181, 956392387, 62220856)
SOURCE = ("linear", "wave", "hill", "linear", "hill", "wave")
TARGET = (
    "transport",
    "resonance",
    "piecewise",
    "switch",
    "memoryless",
    "transport",
    "piecewise",
    "switch",
    "resonance",
)
BUDGET = 24
SLOTS = 48
PRICE = dict(label=0.001, second=0.01, byte=1.0e-7)
GRID = np.linspace(-1, 1, SLOTS)
UNSEEN = (GRID[1:] + GRID[:-1]) / 2


def fingerprint(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def generate(family, seed):
    """Only the independent evaluator knows the world and the hidden coordinates."""
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0.55, 1.25, 2)

    def response(u, j):
        if family == "linear":
            return a * u - 0.25 * b
        if family == "wave":
            return a * np.sin(3.5 * u + b)
        if family == "hill":
            return a * np.exp(-6 * (u - 0.4 * b) ** 2)
        if family == "transport":
            return b * np.tanh(4 * (u - a * 0.25)) * np.exp(-u * u)
        if family == "resonance":
            return 0.65 * np.cos(4 * u + 3 * a * u * u) / (b + 0.5 * u * u)
        if family == "piecewise":
            return a * np.maximum(u + 0.1, 0.0) - 0.5 * (u < -0.35 * b)
        if family == "switch":
            return a * np.sin(4 * u + b) if j < 11 else 0.8 * np.cos(5 * u - a) + 0.45
        if family == "memoryless":
            return rng.uniform(-1.0, 1.0, len(u))
        raise KeyError(family)

    observed = []
    hidden = []
    for j in range(BUDGET):
        observed.append(response(GRID, j) + rng.uniform(-0.02, 0.02, SLOTS))
        hidden.append(response(UNSEEN, j))
    return np.array(observed), np.array(hidden)


def _trial(env, seed, mode, memory):
    obs, labels = env
    agent = WorldCycle(
        budget=BUDGET, seed=seed, actions=SLOTS, mode=mode, memory=memory
    )
    clocks = 0.0
    initial = agent.predict()
    snapshots = []
    for _ in range(BUDGET):
        k = agent.ask()
        agent.observe(k, obs[len(snapshots), k])
        snapshots.append(agent.predict())
    start = perf_counter()
    state = agent.finish()
    clocks += perf_counter() - start
    # Nothing from the following evaluation is ever fed back into WorldCycle.
    prediction = np.array([(p[:-1] + p[1:]) / 2 for p in [initial, *snapshots]])
    error = np.abs(prediction[1:] - labels)
    curve = error.mean(1)
    credit = np.abs(prediction[:-1] - labels).mean(1) - curve
    questions = np.array([q["kind"] == "distinguish" for q in state["trace"]])
    cost = state["cost"]
    charge = (
        PRICE["label"] * cost["queries"]
        + PRICE["second"] * cost["compute_seconds"]
        + PRICE["byte"] * cost["storage_bytes"]
    )
    return state["memory"], dict(
        cost=cost,
        charge=charge,
        decision=state["decision"],
        before=state["committed_before"],
        questions=int(questions.sum()),
        useful=int((credit[questions] > 0).sum()),
        finish_wall_s=clocks,
        question_credit=float(credit[questions].sum()),
        explore_credit=float(credit[~questions].sum()),
        errors=curve.tolist(),
        mean_mae=float(curve.mean()),
        net_loss=float(curve.mean() + charge),
        accuracy=float((error <= 0.15).mean()),
        final_mae=float(curve[-1]),
        actions=[q["action"] for q in state["trace"]],
        resets=[i + 1 for i, q in enumerate(state["trace"]) if q["reset"]],
    )


def stats(rows):
    def mean(key):
        return float(np.mean([r[key] for r in rows]))

    def total(key):
        return sum(r["cost"][key] for r in rows)

    n = sum(r["questions"] for r in rows)
    return dict(
        episodes=len(rows),
        mean_mae=mean("mean_mae"),
        net_loss=mean("net_loss"),
        accuracy=mean("accuracy"),
        final_mae=mean("final_mae"),
        queries=total("queries"),
        seconds=total("compute_seconds"),
        solves=total("solves"),
        replay_steps=total("replay_steps"),
        peak_storage_bytes=max(r["cost"]["storage_bytes"] for r in rows),
        cost=sum(r["charge"] for r in rows),
        accuracy_curve_mae=np.mean([r["errors"] for r in rows], axis=0).tolist(),
        questions=n,
        question_improvements=sum(r["useful"] for r in rows),
        mean_question_credit=sum(r["question_credit"] for r in rows) / n if n else None,
        resets=sum(len(r["resets"]) for r in rows),
    )


def report(records):
    summary = {}
    for mode in MODES:
        summary[mode] = {}
        for part in ("source", "unseen", "all", *sorted(set(TARGET))):
            group = [r for r in records if part in ("all", r["part"], r["family"])]
            rows = [r["arms"][mode] for r in group]
            delta = [
                r["arms"]["cold"]["net_loss"] - r["arms"][mode]["net_loss"]
                for r in group
            ]
            summary[mode][part] = dict(
                **stats(rows),
                gain_vs_cold=float(np.mean(delta)),
                negative=sum(v < 0 for v in delta),
                positive=sum(v > 0 for v in delta),
            )
    targets = [r for r in records if r["part"] == "unseen"]
    matched = [r["matched_gain"] for r in targets]
    summary["modification"] = dict(
        unseen=len(targets),
        net_gain_vs_tools=float(
            np.mean(
                [
                    r["arms"]["tools"]["net_loss"] - r["arms"]["modify"]["net_loss"]
                    for r in targets
                ]
            )
        ),
        matched_net_gain=float(np.mean(matched)),
        matched_wins=sum(x > 0 for x in matched),
        expected_positive=sum(
            r["arms"]["modify"]["before"]["expected_vs_fixed"] > 0 for r in targets
        ),
        expected_positive_and_won=sum(
            r["arms"]["modify"]["before"]["expected_vs_fixed"] > 0
            and r["matched_gain"] > 0
            for r in targets
        ),
        rollbacks=sum(
            r["arms"]["modify"]["decision"]["action"] == "rollback" for r in targets
        ),
        modifications=sum(
            r["arms"]["modify"]["decision"]["action"] == "modify" for r in targets
        ),
    )
    return summary


def run():
    if fingerprint(HERE.parent.parent / "rinko/world_cycle.py") != LOCK:
        raise ValueError("solver freeze mismatch")
    cpu = process_time()
    start = perf_counter()
    records = []
    for seed in SEEDS:
        order = np.random.default_rng(seed)
        targets = list(TARGET)
        order.shuffle(targets)
        state = {k: None for k in MODES}
        cumulative = {k: 0.0 for k in MODES}
        for i, family in enumerate([*SOURCE, *targets]):
            # Even the random draws for this task follow the previous commitments.
            before = json.dumps(state["modify"], sort_keys=True, allow_nan=False)
            task_seed = int(order.integers(2**31))
            env = generate(family, task_seed)
            key = int(order.integers(2**31))
            arms = {}
            for mode in order.permutation(MODES).tolist():
                state[mode], arms[mode] = _trial(env, key, mode, state[mode])
                cumulative[mode] += arms[mode]["net_loss"]
            old = json.loads(before)
            assert arms["modify"]["before"] == (old["decision"] if old else None)
            # Audit-only counterfactual, reusing the same prior and empirical coordinates.
            _, twin = _trial(env, key, "tools", old)
            records.append(
                dict(
                    seed=seed,
                    index=i,
                    part="source" if i < len(SOURCE) else "unseen",
                    commitment=hashlib.sha256(before.encode()).hexdigest(),
                    family=family,
                    task_seed=task_seed,
                    arms=arms,
                    audit_only=twin,
                    matched_gain=twin["net_loss"] - arms["modify"]["net_loss"],
                    cumulative_net_loss=cumulative.copy(),
                )
            )
    return dict(
        solver=LOCK,
        evaluator=fingerprint(HERE),
        price=PRICE,
        scope="Ordered 48-slot action grid, anonymous scalar response. Agent sees only chosen observations and slot indices. Every episode is a fresh budgeted world.",
        metric="MAE averaged over all steps and 47 unseen midpoints, using linear interpolation of committed slot predictions. Accuracy uses absolute tolerance .15. Net loss adds prices per label, learner wall second and stored byte per episode. Whole-run timings include audit, which has no learner feedback.",
        questions="Improvement measured immediately before vs after the action on the same-step private world. This is not the causal advantage over another action.",
        transfer="Different functional families across source and target. Repeated families within the stream are correlated. Matched comparator uses the modified arm's exact incoming memory but fixed update; its additional audit cost is separate.",
        audit_cost=stats([r["audit_only"] for r in records]),
        summary=report(records),
        overall_wall=perf_counter() - start,
        overall_cpu=process_time() - cpu,
        rows=records,
    )


if __name__ == "__main__":
    result = run()
    HERE.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    for mode in MODES:
        row = result["summary"][mode]["unseen"]
        print(
            mode,
            *[
                row[k]
                for k in ("mean_mae", "accuracy", "net_loss", "negative", "positive")
            ],
        )
    print(result["summary"]["modification"])
