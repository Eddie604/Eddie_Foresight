"""Exact, integer-observable linear tools. A separating experiment adds a coordinate."""

from fractions import Fraction as F
from dataclasses import dataclass
import json, math
from .discovery import OutOfBudget


def mul(row, A):
    return tuple(sum(a * b for a, b in zip(row, col)) for col in zip(*A))


def inverse(A):
    n = len(A)
    m = [[F(y) for y in r] + [F(i == j) for j in range(n)] for i, r in enumerate(A)]
    for j in range(n):
        pivot = next((i for i in range(j, n) if m[i][j]), None)
        if pivot is None:
            raise ValueError("dependent experiment")
        m[j], m[pivot] = m[pivot], m[j]
        m[j] = [v / m[j][j] for v in m[j]]
        for i in range(n):
            if i == j or not m[i][j]:
                continue
            m[i] = [a - m[i][j] * b for a, b in zip(m[i], m[j])]
    return tuple(tuple(r[n:]) for r in m)


def fit_maps(H, successors):
    inv = inverse(H)
    return tuple(tuple(mul(v, B) for v in inv) for B in successors)


@dataclass(frozen=True)
class LinearTool:
    initial: tuple
    maps: tuple
    axes: tuple
    basis: tuple

    def __post_init__(self):
        self._validate()

        # Common denominators keep inner loops on exact integer arithmetic.
        def scale(rows):
            d = math.lcm(*(a.denominator for row in rows for a in row))
            return tuple(tuple(int(a * d) for a in row) for row in rows), d

        object.__setattr__(self, "_origin", scale([self.initial]))
        object.__setattr__(self, "_operators", tuple(scale(m) for m in self.maps))

    def _validate(self):
        n = len(self.initial)
        if (
            not n
            or not self.maps
            or any(len(m) != n or any(len(row) != n for row in m) for m in self.maps)
        ):
            raise ValueError("shape")

    @property
    def arity(self):
        return len(self.maps)

    def state(self, w):
        (r,), d = self._origin
        for a in w:
            if type(a) != int or not 0 <= a < self.arity:
                raise ValueError("invalid symbol")
            m, scale = self._operators[a]
            r = mul(r, m)
            d *= scale
        return tuple(F(x, d) for x in r)

    def __call__(self, w):
        y = self.state(w)[0]
        return int(y) if y.denominator == 1 else y

    def dump(self):
        return dict(
            axes=self.axes,
            basis=self.basis,
            initial=list(map(str, self.initial)),
            maps=[[[str(z) for z in r] for r in M] for M in self.maps],
        )

    @classmethod
    def load(cls, d):
        t = cls(
            tuple(map(F, d["initial"])),
            tuple(tuple(tuple(map(F, r)) for r in M) for M in d["maps"]),
            tuple(map(tuple, d["axes"])),
            tuple(map(tuple, d["basis"])),
        )
        n = len(t.initial)
        if (
            not n
            or not t.arity
            or len(t.axes) != n
            or len(t.basis) != n
            or any(len(M) != n or any(len(r) != n for r in M) for M in t.maps)
        ):
            raise ValueError("invalid dimensions")
        return t


def separate(A, B):
    """Prove two linear tools agree on every word, or return a distinguishing word."""
    if A.arity != B.arity:
        raise ValueError("alphabet")
    basis = {}
    n = len(A.initial)
    queue = [((), tuple(map(F, A.initial + B.initial)))]
    for w, v in queue:
        if v[0] != v[n]:
            return w
        z = v
        for j, r in basis.items():
            if z[j]:
                z = tuple(x - z[j] * y for x, y in zip(z, r))
        j = next((i for i, x in enumerate(z) if x), None)
        if j is None:
            continue
        basis[j] = tuple(x / z[j] for x in z)
        for a in range(A.arity):
            queue.append((w + (a,), mul(v[:n], A.maps[a]) + mul(v[n:], B.maps[a])))
    return None


def learn_linear(rec, questions, trace, templates=(), cap=8):
    def get(w):
        y = json.loads(rec.ask(w, "coordinate"))
        if type(y) != int:
            raise ValueError("the exact linear family requires integer outputs")
        return y

    def compatible(t):
        return next((w for w, v in rec.data.items() if t(w) != json.loads(v)), None)

    def build(B, E):
        def row(p):
            return tuple(get(p + e) for e in E)

        H = tuple(map(row, B))
        T = [tuple(row(p + (a,)) for p in B) for a in range(rec.k)]
        try:
            maps = fit_maps(H, T)
        except ValueError:
            return None
        return LinearTool(row(()), maps, tuple(E), tuple(B))

    for old in templates:
        if old.arity != rec.k:
            continue
        candidate = build(old.basis, old.axes)
        if candidate is not None and compatible(candidate) is None:
            return "basis-transfer", candidate
    first = next((w for w, val in rec.data.items() if json.loads(val) != 0), None)
    if first is None:
        raise ValueError("need nonzero witness")
    B = [first]
    E = [()]
    while True:
        candidate = build(B, E)
        if candidate is None:
            raise ArithmeticError("failed rank invariant")
        w = compatible(candidate)
        if w is None:
            return "linear", candidate
        if len(B) >= cap:
            raise OutOfBudget()
        # An erroneous full prediction implies a one-step failure somewhere on its path.
        x = candidate.initial
        for j, a in enumerate(w):
            p = w[:j]
            y = tuple(get(w[: j + 1] + e) for e in E)
            approx = mul(x, candidate.maps[a])
            h = next((l for l in range(len(E)) if y[l] != approx[l]), None)
            if h is not None:
                suffix = (a,) + E[h]
                trace.append(
                    dict(
                        rank=len(B),
                        basis=B.copy(),
                        axes=E.copy(),
                        word=w,
                        prefix=p,
                        suffix=suffix,
                        expected=str(approx[h]),
                        observed=y[h],
                    )
                )
                B.append(p)
                E.append(suffix)
                break
            x = y
        else:
            raise ArithmeticError("counterexample decomposition failed")
