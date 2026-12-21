"""A continual experiment loop on top of the frozen one-shot discovery study."""

from dataclasses import dataclass
import json, random
from .discovery import Workshop, Tool, distinguishing, encode, scalar, Discovery
from .linear import LinearTool, separate


def unpack(obj):
    return (Tool if "transitions" in obj else LinearTool).load(obj)


def witness(a, b):
    if type(a) == type(b):
        return (distinguishing if isinstance(a, Tool) else separate)(a, b)
    t, u = (a, b) if isinstance(a, Tool) else (b, a)
    if any(type(y) != int for y in t.labels):
        return ()
    # Mixed candidates are tested empirically, not compared using mixed output types.
    for w in [(), *((i,) for i in range(t.arity))]:
        if t(w) != u(w):
            return w
    return None


def discriminate(pool, seen):
    """In the absence of a task name, pose a cheap question splitting surviving hypotheses."""
    best = None
    top = 0.0
    for i, a in enumerate(pool):
        for b in pool[:i]:
            q = witness(a, b)
            if q is None or q in seen:
                continue
            values = [str(t(q)) + "/" + type(t(q)).__name__ for t in pool]
            score = (
                len(pool) ** 2 - sum(values.count(x) ** 2 for x in set(values))
            ) / (20 + len(q))
            if score > top:
                top = score
                best = q
    return best


def sentinels(k, seed, n):
    rng = random.Random(seed)
    # Small words expose rare acceptances. Random scales probe long dependencies.
    words = [(), *((a,) for a in range(k))]
    if n < len(words):
        rng.shuffle(words)
    if k == 1:
        n = min(n, 8)
    while len(words) < n:
        length = rng.choice((2, 3, 5, 9, 17, 33))
        w = tuple(rng.randrange(k) for _ in range(length))
        if w not in words:
            words.append(w)
        if k == 1 and len(words) == 8:
            break
    return words[:n]


class Researcher:
    """The book stores executable answers. The workshop stores representations."""

    def __init__(self, mode="directed", capacity=8):
        if mode not in ("directed", "uniform", "recent", "rebuild"):
            raise ValueError(mode)
        self.mode = mode
        self.capacity = capacity
        # A rank template is expensive to try blindly. Reuse whole tested arithmetic
        # programs, but refit a fresh basis on a new numerical behaviour.
        self.work = Workshop("product")
        self.book = []
        self.history = []

    def dump(self):
        return encode(
            dict(
                schema="rinko.research/1",
                mode=self.mode,
                capacity=self.capacity,
                work=json.loads(self.work.dump()),
                book=[x.dump() for x in self.book],
                history=self.history,
            )
        )

    @classmethod
    def restore(cls, text):
        obj = json.loads(text)
        if obj["schema"] != "rinko.research/1":
            raise ValueError("schema")
        a = cls(obj["mode"], obj["capacity"])
        a.work = Workshop.restore(encode(obj["work"]))
        a.book = [unpack(t) for t in obj["book"]]
        a.history = obj["history"]
        return a

    def investigate(
        self, k, oracle, *, seed=0, budget=240, checks=24, limit=12, audit=7, extra=()
    ):
        if (
            type(k) != int
            or not 1 <= k <= 16
            or not 1 <= audit <= 64
            or not 1 <= budget <= 100000
        ):
            raise ValueError("bounds")
        memo = {}
        front = []
        spent = 0

        def observe(word):
            nonlocal spent
            if word not in memo:
                memo[word] = oracle(word)
                scalar(memo[word])
                spent += 20 + len(word)
            return memo[word]

        relevant = [t for t in self.book if t.arity == k]
        if self.mode == "recent":
            relevant = relevant[:1]
        if self.mode == "rebuild":
            relevant = []
        # No inference if the only competing program cannot answer a charged witness.
        probes = sentinels(k, seed + 948, audit)
        mandatory = list(dict.fromkeys(tuple(x) for x in extra))
        if any(type(a) != int or not 0 <= a < k for w in mandatory for a in w):
            raise ValueError("challenge")
        for idx in range(audit + len(mandatory)):
            if not relevant:
                break
            word = mandatory[idx] if idx < len(mandatory) else None
            reason = "counterexample"
            if word is None and len(relevant) > 1 and self.mode == "directed":
                word = discriminate(relevant, memo)
                reason = "separate"
            if word is None:
                word = next((w for w in probes if w not in memo), None)
                reason = "monitor"
            if word is None or spent + 20 + len(word) > budget * 20:
                break
            y = observe(word)
            front.append([word, y, reason])
            relevant = [
                t for t in relevant if t(word) == y and type(t(word)) == type(y)
            ]
        if relevant and len(front) >= audit and all(w in memo for w in mandatory):
            r = Discovery(relevant[0], "reuse", spent, front, [], [], None)
        else:
            # Include all paid probes and keep the same fee ceiling. No free feedback.
            probes = list(
                dict.fromkeys(
                    [*memo, *mandatory, *sentinels(k, seed + 948, min(k + 1, 5))]
                )
            )
            r = self.work.discover(
                k,
                observe,
                budget=budget,
                seed=seed,
                limit=limit,
                checks=checks,
                extra=list(reversed(probes)),
                explore=True,
            )
            reasons = {w: m for w, _, m in front}
            for row in r.record:
                if row[0] in reasons:
                    row[2] = reasons[row[0]]
            # Budget exhaustion before processing all mandatory words still counts front.
            recorded = {row[0] for row in r.record}
            r.record.extend(row for row in front if row[0] not in recorded)
            r.units = spent
        if spent > 20 * budget:
            raise ArithmeticError("fee ceiling")
        if r.tool:
            self.book = ([r.tool] + [t for t in self.book if t != r.tool])[
                : self.capacity
            ]
        self.history = (self.history + [[r.origin, r.units]])[-16:]
        return r
