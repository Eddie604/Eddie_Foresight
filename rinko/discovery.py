"""Discover and reuse executable state spaces from priced observations of words.

Nothing here imports a benchmark, target evaluator or task identity. Words are
tuples of anonymous input indices. The callback must be repeatable on reset.
"""

from dataclasses import dataclass
from itertools import combinations
from collections import deque
import json, random, math


def encode(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def scalar(x):
    if type(x) not in (int, bool, float, str) or (
        type(x) == float and not math.isfinite(x)
    ):
        raise ValueError("need a finite JSON scalar")
    return encode(x)


def reach(start, k, step, cap):
    index = {start: 0}
    paths = [()]
    states = [start]
    rows = []
    for i, q in enumerate(states):
        row = []
        for a in range(k):
            nxt = step(q, a)
            if nxt not in index:
                if len(index) >= cap:
                    return None
                index[nxt] = len(index)
                states.append(nxt)
                paths.append(paths[i] + (a,))
            row.append(index[nxt])
        rows.append(tuple(row))
    return tuple(rows), tuple(paths), states


def follow(rows, w):
    i = 0
    for a in w:
        i = rows[i][a]
    return i


def renumber(rows):
    return reach(0, len(rows[0]), lambda q, a: rows[q][a], len(rows))


def minimal(rows, labels):
    """Refine indistinguishable outputs until each input acts on whole classes."""
    k = len(rows[0])

    def classes(v):
        seen = {}
        return tuple(seen.setdefault(x, len(seen)) for x in v)

    b = classes(labels)
    while True:
        c = classes((b[i], tuple(b[t] for t in r)) for i, r in enumerate(rows))
        if c == b:
            break
        b = c
    new, _, order = reach(b[0], k, lambda z, a: b[rows[b.index(z)][a]], len(b))
    return new, tuple(labels[b.index(z)] for z in order)


def factors(rows):
    """Find new carriers by generating the least stable equivalence from each merger."""
    n = len(rows)
    if not 4 <= n <= 16:
        return
    found = set()
    for i, j in combinations(range(n), 2):
        block = list(range(n))
        todo = [(i, j)]
        while todo:
            a, b = todo.pop()
            if block[a] == block[b]:
                continue
            u, v = block[a], block[b]
            block = [u if z == v else z for z in block]
            todo.extend(zip(rows[a], rows[b]))
        if len(set(block)) <= 1:
            continue
        f, _, _ = reach(
            block[0], len(rows[0]), lambda z, a: block[rows[block.index(z)][a]], n
        )
        if f not in found:
            found.add(f)
            yield f


def combine(u, v, cap=20):
    if len(u[0]) != len(v[0]):
        raise ValueError("different action sets")
    result = reach((0, 0), len(u[0]), lambda z, a: (u[z[0]][a], v[z[1]][a]), cap)
    return result[0] if result else None


@dataclass(frozen=True)
class Tool:
    rows: tuple
    labels: tuple

    def __post_init__(self):
        if not self.rows or len(self.labels) != len(self.rows) or not self.rows[0]:
            raise ValueError("invalid state count")
        if any(
            len(r) != self.arity
            or any(type(a) != int or not 0 <= a < len(self.rows) for a in r)
            for r in self.rows
        ):
            raise ValueError("invalid transition")
        for x in self.labels:
            scalar(x)

    @property
    def arity(self):
        return len(self.rows[0])

    def state(self, word):
        q = 0
        for a in word:
            if type(a) != int or not 0 <= a < self.arity:
                raise ValueError("invalid symbol")
            q = self.rows[q][a]
        return q

    def __call__(self, word):
        return self.labels[self.state(word)]

    def dump(self):
        return dict(transitions=self.rows, outputs=self.labels)

    @classmethod
    def load(cls, data):
        return cls(tuple(map(tuple, data["transitions"])), tuple(data["outputs"]))


def distinguishing(left, right):
    """Shortest word separating complete machines. None is an exact equivalence proof."""
    if left.arity != right.arity:
        raise ValueError("action sets")
    queue = deque([(0, 0, ())])
    seen = {(0, 0)}
    while queue:
        i, j, w = queue.popleft()
        if scalar(left.labels[i]) != scalar(right.labels[j]):
            return w
        for a, pair in enumerate(zip(left.rows[i], right.rows[j])):
            if pair not in seen:
                queue.append((*pair, w + (a,)))
                seen.add(pair)
    return None


class OutOfBudget(Exception):
    pass


class TooManyStates(OutOfBudget):
    pass


class Recorder:
    def __init__(self, k, oracle, budget):
        self.k = k
        self.oracle = oracle
        self.limit = budget
        self.data = {}
        self.units = 0
        self.log = []

    def ask(self, w, reason):
        w = tuple(w)
        if w not in self.data:
            fee = 20 + len(w)
            if self.units + fee > 20 * self.limit:
                raise OutOfBudget()
            y = scalar(self.oracle(w))
            self.data[w] = y
            self.units += fee
            self.log.append([w, json.loads(y), reason])
        return self.data[w]


def contradiction(graph, obs):
    groups = {}
    for w, y in obs.items():
        i = follow(graph, w)
        if i in groups and groups[i][1] != y:
            return (groups[i][0], w)
        groups[i] = (w, y)
    return None


def experiments(k, seed, n):
    rng = random.Random(seed)
    return [
        tuple(rng.randrange(k) for _ in range(rng.randrange(3, 13))) for _ in range(n)
    ]


def construct(rec, questions, cap, trace):
    """Observation closure with separating suffixes found by counterexample decomposition."""
    E = [()]
    k = rec.k

    def signature(w):
        return tuple(rec.ask(w + e, "identify") for e in E)

    while True:
        reps = [()]
        ids = {signature(()): 0}
        table = []
        for q in reps:
            row = []
            for a in range(k):
                w = q + (a,)
                s = signature(w)
                if s not in ids:
                    if len(ids) >= cap:
                        raise TooManyStates()
                    ids[s] = len(reps)
                    reps.append(w)
                row.append(ids[s])
            table.append(tuple(row))
        g = tuple(table)
        y = tuple(s[0] for s in ids)
        candidate = Tool(g, tuple(map(json.loads, y)))
        # A refuted candidate may not be used as a successful result.
        ce = next(
            (w for w, label in rec.data.items() if y[follow(g, w)] != label), None
        )
        if ce is None:
            ce = next(
                (w for w in questions if rec.ask(w, "challenge") != y[follow(g, w)]),
                None,
            )
        if ce is None:
            return candidate
        # The outputs at the ends of this list disagree. Find a change of value.
        p = [0]
        for a in ce:
            p.append(g[p[-1]][a])
        lo, hi = 0, len(ce)
        while hi - lo > 1:
            m = (lo + hi) // 2
            value = rec.ask(reps[p[m]] + ce[m:], "split")
            if value == rec.data[ce]:
                lo = m
            else:
                hi = m
        left = reps[p[lo]] + (ce[lo],)
        right = reps[p[hi]]
        test = ce[hi:]
        a = rec.ask(left + test, "split")
        b = rec.ask(right + test, "split")
        if a == b or test in E:
            raise RuntimeError("bad separating suffix")
        trace.append(
            dict(
                prefix=[left, right],
                tests=E.copy(),
                suffix=test,
                answers=[json.loads(a), json.loads(b)],
                states=len(g),
            )
        )
        E.append(test)


def transplant(rec, candidates, questions, refutations):
    """Try a different state algebra, including products and new output maps."""
    for origin, rows in candidates:
        w = contradiction(rows, rec.data)
        if w:
            refutations.append(dict(kind=origin, rows=rows, witness=w))
            continue
        _, paths, _ = renumber(rows)
        labels = tuple(rec.ask(v, "readout") for v in paths)
        if all(rec.ask(t, "challenge") == labels[follow(rows, t)] for t in questions):
            # Earlier failed candidates can disprove this one via an off-path input.
            w = contradiction(rows, rec.data)
            if w is None:
                g, y = minimal(rows, labels)
                return origin, Tool(g, tuple(map(json.loads, y)))
        w = contradiction(rows, rec.data)
        if w:
            refutations.append(dict(kind=origin, rows=rows, witness=w))
    return None


@dataclass
class Discovery:
    tool: object
    origin: str
    units: int
    record: list
    splits: list
    rejects: list
    question: tuple | None

    @property
    def cost(self):
        return self.units / 20

    def dump(self):
        return {**vars(self), "tool": self.tool.dump() if self.tool else None}


class Workshop:
    """Bounded, resumable library. Evidence is scoped to one task; tools survive."""

    def __init__(self, mode="live", capacity=12):
        if mode not in (
            "live",
            "cold",
            "single",
            "product",
            "frozen",
            "copy",
            "quotient",
        ):
            raise ValueError(mode)
        self.mode = mode
        self.capacity = capacity
        self.library = []
        self.linear = []
        self.count = 0

    def dump(self):
        return encode(
            dict(
                schema="rinko.workshop/1",
                mode=self.mode,
                capacity=self.capacity,
                count=self.count,
                linear=[t.dump() for t in self.linear],
                library=[t.dump() for t in self.library],
            )
        )

    @classmethod
    def restore(cls, text):
        d = json.loads(text)
        if d["schema"] != "rinko.workshop/1":
            raise ValueError("schema")
        x = cls(d["mode"], d["capacity"])
        from .linear import LinearTool

        x.linear = [LinearTool.load(t) for t in d["linear"]]
        x.library = [Tool.load(t) for t in d["library"]]
        x.count = d["count"]
        return x

    def candidates(self, k, limit):
        pool = {
            t.rows: "direct"
            for t in self.library
            if t.arity == k and len(t.rows) <= limit
        }
        initial = list(pool)
        if self.mode in ("live", "quotient", "frozen"):
            for g in initial[:5]:
                for f in factors(g):
                    pool.setdefault(f, "quotient")
        if self.mode in ("live", "product", "frozen"):
            for a, b in combinations(initial[:7], 2):
                joint = combine(a, b, limit)
                if joint and len(joint) > max(len(a), len(b)):
                    pool.setdefault(joint, "product")
        return [(pool[g], g) for g in sorted(pool, key=len)]

    def discover(
        self,
        k,
        oracle,
        *,
        budget=240,
        seed=0,
        checks=24,
        limit=12,
        allow_linear=True,
        explore=True,
        extra=(),
    ):
        if (
            not 1 <= k <= 16
            or not 1 <= limit <= 128
            or not 1 <= checks <= 1000
            or budget < 1
        ):
            raise ValueError("bounds")
        rec = Recorder(k, oracle, budget)
        trace = []
        rejections = []
        kind = "induced"
        tool = None
        questions = experiments(k, seed, checks)
        # Spend part of the existing budget on scale changes, using the same seed.
        if explore and checks >= 6:
            rng = random.Random(seed + 3007)
            for idx in range(min(4, checks // 4)):
                questions[idx] = tuple(rng.randrange(k) for _ in range(4 << idx))
        for word in extra:
            seq = tuple(word)
            if any(type(a) != int or not 0 <= a < k for a in seq):
                raise ValueError("invalid challenge")
            questions.insert(0, seq)
        try:
            from .linear import learn_linear

            for w in [(), *questions]:
                rec.ask(w, "probe")
            outputs = set(rec.data.values())

            def numeric():
                if (
                    not allow_linear
                    or not all(type(json.loads(z)) == int for z in rec.data.values())
                    or not any(json.loads(z) for z in rec.data.values())
                ):
                    raise OutOfBudget()
                kind, tool = learn_linear(
                    rec,
                    questions,
                    trace,
                    self.linear if self.mode in ("live", "frozen") else (),
                )
                if self.mode not in ("cold", "frozen"):
                    self.linear = (
                        [tool]
                        + [
                            o
                            for o in self.linear
                            if o.axes != tool.axes
                            or o.basis != tool.basis
                            or o.arity != k
                        ]
                    )[:4]
                self.count += 1
                return Discovery(
                    tool, kind, rec.units, rec.log, trace, rejections, None
                )

            if len(outputs) > limit:
                trace.append(
                    dict(limit=limit, distinct=len(outputs), proof="output-cardinality")
                )
                return numeric()
            candidates = (
                self.candidates(k, limit) if self.mode not in ("cold", "copy") else []
            )
            prior = None
            if self.library and self.mode == "copy":
                for old in self.library:
                    if old.arity != k:
                        continue
                    if all(
                        rec.ask(w, "copy") == scalar(old(w)) for w in [(), *questions]
                    ) and all(scalar(old(w)) == y for w, y in rec.data.items()):
                        prior = ("copy", old)
                        break
            if candidates:
                prior = transplant(rec, candidates, questions, rejections)
            if prior:
                kind, tool = prior
            else:
                try:
                    tool = construct(rec, questions, limit, trace)
                except TooManyStates:
                    if explore:
                        return numeric()
                    raise
        except OutOfBudget:
            kind = "abstain"
        # Keep a two-word obstruction to a previously stored representation.
        witness = next(
            (r["witness"] for r in rejections if r["kind"] == "direct"), None
        )
        self.count += 1
        if tool is not None and self.mode not in ("cold", "frozen"):
            self.library = [tool] + [o for o in self.library if o.rows != tool.rows]
            self.library = self.library[: self.capacity]
        return Discovery(tool, kind, rec.units, rec.log, trace, rejections, witness)
