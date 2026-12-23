"""Retrospective paired ablations for the disclosed SharedObjects math cases.

Run from the repository root with python -B -m studies.active_diagnosis.
Nothing in this module is imported by the solver. No cases are dropped.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from rinko.response_rules import _fit, evolve, predict
from .blind_fresh import MATH, SEEDS, math_task, score

HERE = Path(__file__).resolve().parent
BANDS = ("inside", "shell")
REPEATS = 8
BOUNDS = [[-1.7, 1.7]] * 2


def case(source):
    family, seed = source["family"], source["seed"]
    x, y, eps, truth, tests, rng = math_task(family, seed)
    tape = []

    def observe(a, b):
        p = np.array([[a, b]])
        noise = rng.uniform(-eps, eps, p.shape)
        obs = truth(p) + noise
        tape.append((p[0], obs[0], noise[0]))
        return obs[0]

    old = evolve(x, y, epsilon=eps, oracle=observe, bounds=BOUNDS)
    points, labels, noise = np.stack(tape, axis=0).transpose(1, 0, 2)
    n = len(points)
    assert old["queries"] == n
    np.testing.assert_array_equal(points, source["queries"])
    probes = 4 * len(old["probes"])
    assert n == probes + 16 + 20
    assert [e["role"] for e in old["experiments"]] == ["development", "veto"]
    np.testing.assert_array_equal(
        np.vstack([e["x"] for e in old["experiments"]]), points[probes:]
    )
    random_x = rng.uniform(-1.7, 1.7, points.shape)
    random_y = truth(random_x) + rng.uniform(-eps, eps, points.shape)
    common_y = truth(random_x) + noise
    scores = {}

    def evaluate(model):
        return {
            band: score(predict(model, xx), truth(xx))["nrmse"]
            for band, xx in zip(BANDS, tests)
        }

    def pooled(p, q, indices=None):
        a, b = np.vstack([x, p]), np.vstack([y, q])
        if indices is not None:
            a, b = a[indices], b[indices]
        return evolve(a, b, epsilon=eps)

    def refit(extra_x, extra_y):
        return _fit(np.vstack([x, extra_x]), np.vstack([y, extra_y]), old["rule"])

    def add(name, m):
        scores[name] = evaluate(m)

    # Reproduce original rows and ordering, then pair the perturbations by call index.
    add("active", old)
    add("random", pooled(random_x, random_y))
    add("random_common", pooled(random_x, common_y))
    add("active_pooled", pooled(points, labels))
    add("passive", evolve(x, y, epsilon=eps))
    for method in ("active", "random", "passive"):
        for band in BANDS:
            np.testing.assert_allclose(
                scores[method][band],
                source["scores"][band][method]["nrmse"],
                rtol=1e-9,
                atol=1e-11,
            )

    # The internal coefficients and structure stay fixed except for the final
    # linear readout. These are post-selection estimates, not new certificates.
    assert old["decision"] in ("accepted", "rolled_back")
    add("no_veto", _fit(x[:32], y[:32], old["proposal"]))
    add("fixed48", _fit(x, y, old["rule"]))
    # Keep the original reserved 8 and the separate 20 fresh/veto observations
    # outside the final linear regression. Model selection has already happened.
    add(
        "fixed_no_audit",
        _fit(
            np.vstack([x[:40], points[:-20]]),
            np.vstack([y[:40], labels[:-20]]),
            old["rule"],
        ),
    )
    # Match the appended baseline’s readout row count without changing structure.
    matched = 48 + n - 2 * ((48 + n) // 6)
    add("fixed_appended", refit(points[: matched - 48], labels[: matched - 48]))
    add(
        "fixed_random_appended",
        refit(random_x[: matched - 48], common_y[: matched - 48]),
    )
    add("fixed_plus_diagnosis", refit(points[:probes], labels[:probes]))
    add("fixed_plus_development", refit(points[:-20], labels[:-20]))
    add("fixed_plus_uniform_veto", refit(points[:-8], labels[:-8]))
    add("fixed_all", refit(points, labels))
    add("fixed_random", refit(random_x, common_y))

    # Hold the entire pre-disagreement path fixed. Only change the last 8 inputs.
    # The replacement positions are taken from the same deterministic pool
    # that generated the original 8 high-disagreement points.
    replay = np.random.default_rng(113019)
    for _ in range(probes // 4):
        replay.uniform(-1.7, 1.7, (2, 2))
    np.testing.assert_array_equal(
        replay.uniform(-1.7, 1.7, (16, 2)), points[probes:-20]
    )
    pool = replay.uniform(-1.7, 1.7, (120, 2))
    np.testing.assert_array_equal(pool[:12], points[-20:-8])
    assert all(any(np.array_equal(p, q) for q in pool[12:]) for p in points[-8:])
    pair_rng = np.random.default_rng([40517, MATH.index(family), seed])
    independent_rng = np.random.default_rng([19523, MATH.index(family), seed])
    draws = []
    for _ in range(REPEATS):
        pos = pair_rng.choice(108, 8, replace=False)
        substitute = pool[12:][pos]
        swap_x = np.vstack([points[:-8], substitute])
        swap_y = np.vstack([labels[:-8], truth(substitute) + noise[-8:]])
        idx = pair_rng.permutation(len(x) + n)
        # Predefined order shared across every pooled arm, never selected by loss.
        independent_x = independent_rng.uniform(-1.7, 1.7, points.shape)
        independent_y = truth(independent_x) + noise
        trial = {
            "new_uniform_shuffle": pooled(independent_x, independent_y, idx),
            "new_uniform_fixed": refit(independent_x, independent_y),
            "active_shuffle": pooled(points, labels, idx),
            "random_shuffle": pooled(random_x, common_y, idx),
            "swap8_shuffle": pooled(swap_x, swap_y, idx),
            "swap8_fixed": refit(swap_x, swap_y),
        }
        draws.append(
            dict(
                pool_indices=pos.tolist(),
                scores={k: evaluate(v) for k, v in trial.items()},
            )
        )

    # Equal weight per source case. Use mean loss over repeats, never best of N.
    for key in draws[0]["scores"]:
        scores[key] = {
            band: float(np.mean([r["scores"][key][band] for r in draws]))
            for band in BANDS
        }

    # The original random arm appended labels in acquisition order.
    train = 48 + n - 2 * ((48 + n) // 6)
    return dict(
        family=family,
        seed=seed,
        noise=eps,
        queries=n,
        probe_rows=probes,
        active_fit_rows=32,
        passive_appended_fit_rows=train,
        new_in_appended_fit=train - 48,
        active_rule=old["rule"],
        decision=old["decision"],
        vetoes=old.get("vetoes", []),
        members=old["challenge"]["members"],
        scores=scores,
        draws=draws,
    )


PAIRS = [
    ("random", "active"),
    ("random_common", "random"),
    ("active", "passive"),
    ("no_veto", "active"),
    ("fixed48", "active"),
    ("fixed_no_audit", "active"),
    ("fixed_appended", "active"),
    ("fixed_random_appended", "fixed_appended"),
    ("active_pooled", "fixed_appended"),
    ("new_uniform_shuffle", "active_shuffle"),
    ("new_uniform_fixed", "fixed_all"),
    ("fixed_plus_diagnosis", "fixed48"),
    ("fixed_plus_development", "fixed_plus_diagnosis"),
    ("fixed_plus_uniform_veto", "fixed_plus_development"),
    ("fixed_all", "fixed_plus_uniform_veto"),
    ("fixed_all", "fixed48"),
    ("fixed_all", "active"),
    ("fixed_random", "fixed_all"),
    ("active_pooled", "active"),
    ("random_common", "active_pooled"),
    ("active_shuffle", "active_pooled"),
    ("random_shuffle", "random_common"),
    ("random_shuffle", "active_shuffle"),
    ("swap8_shuffle", "active_shuffle"),
    ("swap8_fixed", "fixed_all"),
]


def summarize(rows, band):
    def vector(k):
        return np.asarray([row["scores"][k][band] for row in rows])

    def paired(a, b):
        diff = vector(a) - vector(b)
        return dict(
            wins=int((diff < -1e-12).sum()),
            ties=int((abs(diff) <= 1e-12).sum()),
            losses=int((diff > 1e-12).sum()),
            median_delta=float(np.median(diff)),
            mean_delta=float(diff.mean()),
        )

    return dict(
        methods={
            k: dict(
                median=float(np.median(vector(k))),
                mean=float(vector(k).mean()),
                below_5pct=int((vector(k) < 0.05).sum()),
                max=float(vector(k).max()),
            )
            for k in rows[0]["scores"]
        },
        pairs={a + "_vs_" + b: paired(a, b) for a, b in PAIRS},
    )


def main():
    archive = HERE / "blind_fresh_first.json"
    cases = json.loads(archive.read_text(encoding="utf8"))["math"]
    assert [(c["family"], c["seed"]) for c in cases] == [
        (f, s) for f in MATH for s in SEEDS
    ]
    rows = [case(c) for c in cases]
    files = [
        archive,
        HERE / "blind_fresh.py",
        HERE.parent / "rinko/response_rules.py",
        HERE.parent / "rinko/concepts.py",
        Path(__file__),
    ]
    data = dict(
        scope="Post-disclosure paired sensitivity study. No held-out label selects an arm.",
        sha256_lf={
            p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in files
        },
        repeats=REPEATS,
        aggregation="Mean over repeated permutations within each task, then median across tasks. Delta = first minus second. Tie tolerance 1e-12.",
        counts=Counter(r["decision"] for r in rows),
        queries=Counter(r["queries"] for r in rows),
        summary={band: summarize(rows, band) for band in BANDS},
        by_seed={
            str(seed): {
                band: summarize([r for r in rows if r["seed"] == seed], band)
                for band in BANDS
            }
            for seed in SEEDS
        },
        rows=rows,
    )
    print(json.dumps(data["summary"]["shell"], indent=2))
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
