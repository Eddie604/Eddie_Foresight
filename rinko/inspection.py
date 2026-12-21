"""Generate a falsification suite for a learned deterministic machine.
The certificate has an explicit state-bound premise. It is never inferred from samples.
"""

from collections import deque
from itertools import combinations
from dataclasses import dataclass
from .discovery import Tool, renumber, scalar, encode
from .continual import Researcher
import random


def obligations(tool):
    """For each reachable state, force the destination of every transition."""
    rows = tool.rows
    _, P, states = renumber(rows)
    paths = dict(zip(states, P))
    if len(P) != len(rows):
        raise ValueError("remove unreachable states first")
    W = [{()} for _ in rows]
    for i, j in combinations(states, 2):
        seen = {(i, j)}
        queue = deque([(i, j, ())])
        while queue:
            x, y, w = queue.popleft()
            if scalar(tool.labels[x]) != scalar(tool.labels[y]):
                W[i].add(w)
                W[j].add(w)
                break
            for a, pair in enumerate(zip(rows[x], rows[y])):
                if pair not in seen:
                    queue.append((*pair, w + (a,)))
                    seen.add(pair)
        else:
            raise ValueError("minimize equivalent states first")
    tests = set()
    for q, p in paths.items():
        tests.update(p + w for w in W[q])
        for a, d in enumerate(rows[q]):
            tests.update(p + (a,) + w for w in W[d])
    return sorted(tests, key=lambda w: (len(w), w))


def verify_observations(tool, record):
    if not isinstance(tool, Tool):
        return None
    observed = {}
    for w, y, *_ in record:
        w = tuple(w)
        if scalar(tool(w)) != scalar(y):
            return None
        observed[w] = y
    needed = obligations(tool)
    if not set(needed) <= observed.keys():
        return None
    return dict(requires_max_states=len(tool.rows), checks=len(needed))


@dataclass
class Inspection:
    tool: object
    origin: str
    ledger: list
    failures: list
    certificate: dict | None

    @property
    def units(self):
        return sum(20 + len(w) for w, y, why in self.ledger)

    def dump(self):
        return {**vars(self), "tool": self.tool.dump() if self.tool else None}


def inspect(
    agent,
    k,
    oracle,
    *,
    budget=240,
    seed=0,
    policy="systematic",
    max_repairs=2,
    **kwargs,
):
    """Transactional test-and-replace. Rejected programs never enter the live library."""
    if policy not in ("none", "systematic", "random"):
        raise ValueError("policy")
    if not 0 <= max_repairs <= 8:
        raise ValueError("repairs")
    snapshot = agent.dump()
    cache = {}
    reasons = {}
    failures = []
    spent = 0

    def read(w):
        nonlocal spent
        if w not in cache:
            if spent + 20 + len(w) > 20 * budget:
                raise ArithmeticError("budget")
            cache[w] = oracle(w)
            scalar(cache[w])
            spent += 20 + len(w)
        return cache[w]

    def ledger():
        return [[w, v, reasons[w]] for w, v in cache.items()]

    rng = random.Random(seed + 916)
    for i in range(max_repairs + 1):
        candidate = Researcher.restore(snapshot)
        result = candidate.investigate(
            k, read, seed=seed, budget=budget, extra=list(cache), **kwargs
        )
        for w, y, why in result.record:
            reasons.setdefault(w, why)
        t = result.tool
        if t is None:
            break
        mismatch = None
        if isinstance(t, Tool) and policy != "none":
            tests = [w for w in obligations(t) if w not in cache]
            for word in tests:
                if spent + 20 + len(word) > 20 * budget:
                    break
                if policy == "random":
                    for _ in range(24):
                        other = tuple(rng.randrange(k) for _ in word)
                        if other not in cache:
                            word = other
                            break
                y = read(word)
                reasons.setdefault(word, policy)
                if scalar(t(word)) != scalar(y):
                    mismatch = word
                    break
        if mismatch is None:
            agent.__dict__.update(candidate.__dict__)
            return Inspection(
                t, result.origin, ledger(), failures, verify_observations(t, ledger())
            )
        failures.append(
            dict(
                word=mismatch,
                wrong=t(mismatch),
                observed=cache[mismatch],
                rejected=t.dump(),
            )
        )
    return Inspection(None, "abstain", ledger(), failures, None)
