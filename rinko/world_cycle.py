"""An ordered-action black box. Every question is committed before its response."""

from copy import deepcopy
import json
import time

import numpy as np

MODES = ("cold", "knowledge", "tools", "modify")
DEFAULT = (0.87, 1.15, 1.0)
PRIOR_SIZE = 4


def _bytes(obj):
    return len(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode())


def _initial(rule):
    return dict(decay=float(rule[0]), gain=float(rule[1]), power=float(rule[2]))


def _weights(score):
    a = np.exp(score - max(score))
    return a / a.sum()


def _advance(score, err, prior, rule):
    # The mutable part of the learner: how a new discrepancy revises log weights.
    decay, gain, power = rule
    return prior + decay * (score - prior) - gain * np.minimum(2.0, err) ** power


def _proxy(trace, rule):
    # Only replay facts already observed; never use evaluator labels.
    regret = []
    for row in trace:
        if row["fresh"]:
            base = np.asarray(row["prior"])
            score = base
        pred = np.asarray(row["forecasts"])
        regret.append(min(2.0, abs(float(_weights(score) @ pred) - row["response"])))
        score = _advance(score, abs(pred - row["response"]), base, rule)
    return float(np.mean(regret))


def _choose(trace, rule, rng):
    current = _proxy(trace, rule)
    default = _proxy(trace, DEFAULT)
    # Estimate the gain before any information about the next episode arrives.
    # Counterfactual replay keeps the action path fixed; the next episode need not.
    rollback = current > default + 0.001
    if rollback:
        chosen = DEFAULT
        score = default
        tested = 2
        decision = "rollback"
    else:
        chosen = rule
        score = current
        tested = 2
        decision = "keep"
        variation = np.std([r["response"] for r in trace])
        for _ in range(5):
            delta = (
                rng.normal(size=3)
                * np.array([0.1, 0.75, 0.42])
                * (0.5 + min(variation, 1.0))
            )
            mutant = np.clip(
                np.asarray(rule) + delta, [0.35, 0.1, 0.35], [0.998, 4.0, 2.7]
            )
            value = _proxy(trace, mutant)
            tested += 1
            if value < score - 0.001:
                score = value
                chosen = mutant
                decision = "modify"
    return dict(
        action=decision,
        previous=_initial(rule),
        next=_initial(chosen),
        expected_improvement=current - score,
        expected_vs_fixed=default - score,
        comparisons=tested,
        proxy="mean clipped prequential absolute error; previous actions only",
    )


def _features(u):
    return np.column_stack((np.ones_like(u), u, u * u, u**3))


class WorldCycle:
    """Bounded online learner for scalar observations on an ordered finite grid.

    ask -> observe must alternate. Call finish once per environment and pass
    only the returned memory to a new instance. No target, labels, world name
    or environmental reset is required by this interface.
    """

    def __init__(self, budget=24, seed=42, mode="modify", memory=None, actions=48):
        if mode not in MODES or type(actions) is not int or not 8 <= actions <= 4096:
            raise ValueError("mode or action count")
        if type(budget) is not int or not 1 <= budget <= actions:
            raise ValueError("budget must be within action count")
        self._start = time.perf_counter()
        self.mode = mode
        self.budget = budget
        self.actions = actions
        self._rng = np.random.default_rng(seed)
        self._memory = deepcopy(memory or {}) if mode != "cold" else {}
        self._x = np.linspace(-1, 1, actions)
        self._observations = []
        self._trace = []
        self._steps = []
        self.question = None
        self._done = None
        self._cache = None
        self._spent = 0.0
        self._builds = 0
        self._solves = 0
        self._birth = self._memory.get("decision")
        self._rule = DEFAULT
        if self._birth and mode == "modify":
            self._rule = tuple(
                self._birth["next"][k] for k in ("decay", "gain", "power")
            )
        self._tools = []
        if mode in ("tools", "modify"):
            for curve in self._memory.get("coordinates", [])[-4:]:
                vec = np.asarray(curve, dtype=float)
                if vec.ndim != 1 or not np.isfinite(vec).all():
                    raise ValueError("invalid coordinate")
                self._tools.append(
                    np.interp(self._x, np.linspace(-1, 1, len(vec)), vec)
                )
        credit = np.asarray(self._memory.get("credit", [0.0] * PRIOR_SIZE), float)
        if credit.shape != (PRIOR_SIZE,) or not np.isfinite(credit).all():
            raise ValueError("invalid credit")
        self._prior = np.r_[credit, 0.0] if self._tools else credit
        self._score = self._prior.copy()
        self._fresh = True
        self._spent += time.perf_counter() - self._start

    def _ensemble(self):
        if self._cache is not None:
            return self._cache
        self._builds += 1
        n = len(self._observations)
        if n == 0:
            self._cache = np.zeros((len(self._score), self.actions))
            return self._cache
        slots, y = np.asarray(self._observations).T
        ids = slots.astype(int)
        order = np.argsort(ids)

        def ridge(matrix):
            self._solves += 1
            a = matrix[ids]
            return matrix @ np.linalg.solve(
                a.T @ a + 0.018 * np.eye(a.shape[1]), a.T @ y
            )

        basis = _features(self._x)
        out = [
            ridge(basis[:, :2]),
            ridge(basis),
            np.interp(self._x, self._x[ids[order]], y[order]),
        ]
        k = np.exp(-(((self._x[:, None] - self._x[ids]) / 0.24) ** 2))
        self._solves += 1
        out.append(
            y.mean() + k @ np.linalg.solve(k[ids] + 0.04 * np.eye(n), y - y.mean())
        )
        if self._tools:
            out.append(ridge(np.column_stack((basis[:, :2], *self._tools))))
        self._cache = np.clip(np.asarray(out), -10.0, 10.0)
        return self._cache

    def predict(self):
        """Predict all action slots. This operation receives no evaluator truth."""
        t = time.perf_counter()
        values = _weights(self._score) @ self._ensemble()
        self._spent += time.perf_counter() - t
        return values

    def ask(self):
        if self._done or len(self._steps) >= self.budget:
            raise RuntimeError("cycle exhausted")
        if self.question is not None:
            return self.question["action"]
        t = time.perf_counter()
        models = self._ensemble()
        weights = _weights(self._score)
        mean = weights @ models
        disagreement = np.sqrt(weights @ ((models - mean) ** 2))
        seen = [r["action"] for r in self._steps]
        # Explore gaps to avoid mistaking current model agreement for certainty.
        if seen:
            distance = np.min(abs(self._x[:, None] - self._x[seen]), axis=1)
            utility = disagreement + 0.45 * np.sqrt(distance)
            utility[seen] = -np.inf
            j = int(np.argmax(utility))
        else:
            j = int(self._rng.integers(self.actions))
        p = models[:, j]
        self.question = dict(
            action=j,
            estimate=float(mean[j]),
            low=float(p.min()),
            high=float(p.max()),
            disagreement=float(disagreement[j]),
            kind="distinguish" if disagreement[j] > 0.035 else "explore",
            text=f"在位置 {j} 测量，能区分 {p.min():.4g} 与 {p.max():.4g} 两种估计吗？"
            if disagreement[j] > 0.035
            else f"尚未覆盖位置 {j}，这里的响应是多少？",
        )
        self._spent += time.perf_counter() - t
        return j

    def observe(self, action, value):
        if self.question is None or action != self.question["action"]:
            raise ValueError("expected the pending action")
        v = float(value)
        if not np.isfinite(v) or abs(v) > 1.0e6:
            raise ValueError("finite response required")
        t = time.perf_counter()
        f = self._ensemble()[:, action]
        err = abs(f - v)
        surprise = abs(self.question["estimate"] - v)
        past = [r["error"] for r in self._steps[-6:]]
        reset = len(self._observations) >= 6 and surprise > max(
            0.42, 4 * np.median(past)
        )
        self._trace.append(
            dict(
                prior=self._prior.tolist(),
                fresh=self._fresh,
                response=v,
                forecasts=f.tolist(),
            )
        )
        self._steps.append(
            dict(**self.question, error=surprise, reset=bool(reset), response=v)
        )
        self._observations.append((action, v))
        self._cache = None
        if reset:
            self._observations = self._observations[-1:]
            self._score = self._prior.copy()
        else:
            self._score = _advance(self._score, err, self._prior, self._rule)
        self._fresh = bool(reset)
        self.question = None
        self._spent += time.perf_counter() - t
        return dict(
            error=surprise, reset=bool(reset), remaining=self.budget - len(self._steps)
        )

    def finish(self):
        if self._done is not None:
            return deepcopy(self._done)
        if self.question is not None or not self._steps:
            raise RuntimeError("unresolved or empty cycle")
        t = time.perf_counter()
        prior = self._prior[:PRIOR_SIZE]
        memory = {}
        decision = dict(
            action="keep",
            previous=_initial(DEFAULT),
            next=_initial(DEFAULT),
            comparisons=0,
            expected_improvement=0.0,
            expected_vs_fixed=0.0,
        )
        if self.mode != "cold":
            errors = np.array(
                [
                    np.abs(np.array(row["forecasts"][:PRIOR_SIZE]) - row["response"])
                    for row in self._trace
                ]
            )
            loss = np.minimum(errors, 2.0).mean(0)
            credit = 0.66 * prior + 3 * (loss.mean() - loss)
            memory["credit"] = np.clip(credit, -1.5, 1.5).tolist()
        if self.mode in ("tools", "modify"):
            # Variable-size action histories become reusable empirical coordinates.
            curve = _weights(self._score) @ self._ensemble()
            new = (curve - curve.mean()) / max(float(curve.std()), 1e-8)
            bank = list(self._tools)
            if (
                len(self._observations) >= 5
                and new.std() > 0.1
                and all(abs(old @ new / self.actions) < 0.995 for old in bank)
            ):
                bank.append(new)
            memory["coordinates"] = [a.tolist() for a in bank[-4:]]
        if self.mode == "modify":
            decision = _choose(self._trace, self._rule, self._rng)
            memory["decision"] = decision
        size = _bytes(memory)
        self._spent += time.perf_counter() - t
        self._done = dict(
            memory=memory,
            decision=decision,
            committed_before=self._birth,
            trace=self._steps,
            cost=dict(
                queries=len(self._steps),
                solves=self._solves,
                ensembles=self._builds,
                storage_bytes=size,
                replay_steps=decision["comparisons"] * len(self._trace),
                compute_seconds=self._spent,
            ),
        )
        return deepcopy(self._done)
