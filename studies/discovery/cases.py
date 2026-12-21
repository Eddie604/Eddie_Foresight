"""Evaluation only: the learner receives resettable word queries, never a family name."""

import random
from dataclasses import dataclass
from itertools import product
from rinko.discovery import Tool, reach
from rinko.linear import LinearTool
from fractions import Fraction as F


@dataclass
class Case:
    group: str
    oracle: object
    k: int
    truth: object = None


def finite(g, k, start, transition, read):
    rows, _, q = reach(start, k, transition, 1000)
    t = Tool(rows, tuple(map(read, q)))

    def simulate(w):
        z = start
        for a in w:
            z = transition(z, a)
        return read(z)

    return Case(g, simulate, k, t)


def suite(seed):
    rng = random.Random(seed)
    k = 3
    a, b, c = rng.sample(range(k), k)

    def motor(x, t):
        return (x + int(t == a)) % 3

    def latch(x, t):
        return bool(x) != (t == b)

    def merged(x, t):
        return motor(x[0], t), latch(x[1], t)

    tasks = [
        finite("cycle", k, 0, motor, lambda z: z),
        finite("switch", k, False, latch, lambda z: "on" if z else "off"),
        finite("joint", k, (0, False), merged, lambda z: 2 * z[0] + int(z[1])),
        finite("relabel", k, 0, motor, lambda z: ("red", "blue", "gold")[z]),
        finite("lossy", k, (0, False), merged, lambda z: z == (0, True)),
    ]
    for n in (4, 7, 10):
        perm = rng.sample(range(k), k)
        target = tuple(rng.choice(perm) for _ in range(n // 2 + 1))

        def next_state(q, t, v=target):
            w = v[:q] + (t,)
            return max(i for i in range(len(v) + 1) if not i or w[-i:] == v[:i])

        tasks.append(
            finite("pattern", k, 0, next_state, lambda z, n=len(target): z == n)
        )
    for n in (4, 7, 10):
        table = [[rng.randrange(n) for _ in range(k)] for _ in range(n)]
        for j in range(n):
            table[j][a] = (j + 1) % n
        t = [rng.randint(0, 1) for _ in range(n)]
        t[0] = 0
        t[1] = 1
        tasks.append(
            finite(
                "irregular", k, 0, lambda q, i, T=table: T[q][i], lambda q, v=t: v[q]
            )
        )
    for label, levels in [("meter", 6), ("coarse", 3)]:
        tasks.append(
            finite(
                label, k, 0, lambda z, i, m=levels: (z + int(i == c)) % m, lambda z: z
            )
        )
    for kind in ["distance", "integral", "area", "changed", "growth"]:
        tasks.append(numeric(kind, rng, k))
    # Two tasks with no finite completeness claim, including an unbounded dependency.
    tasks += [
        Case("unbounded", lambda w: w.count(a) == w.count(b), 3),
        Case("late", lambda w: len(w) >= 18, 3),
    ]
    return tasks


def numeric(group, rng, k):
    step = rng.sample([2, 3, 5, 7, 9], k)
    if group == "changed":
        step = [-x for x in step]
    init = rng.randrange(0, 6)
    velocity = rng.randint(1, 4)
    if group in ("distance", "changed", "growth"):
        factor = 2 if group == "growth" else 1
        matrices = [((factor, 0), (a, 1)) for a in step]
        initial = (init, 1)

        def f(w):
            p = init
            for i in w:
                p = factor * p + step[i]
            return p
    elif group == "integral":
        initial = (init, velocity, 1)
        matrices = [((1, 0, 0), (1, 1, 0), (0, a, 1)) for a in step]

        def f(w):
            p, v = init, velocity
            for i in w:
                p += v
                v += step[i]
            return p
    else:
        # Square of accumulated displacement
        initial = (init**2, init, 1)
        matrices = [((1, 0, 0), (2 * a, 1, 0), (a * a, a, 1)) for a in step]

        def f(w):
            return (init + sum(step[i] for i in w)) ** 2

    return Case(
        group, f, k, LinearTool(tuple(map(F, initial)), tuple(matrices), (), ())
    )


def external():
    import re

    # These are calls into real Python interfaces, not measurements of user data.
    cases = []
    for name, text, fn in [
        ("identifier", "a1_", str.isidentifier),
        ("decimal", "09_", str.isdecimal),
        ("title", "aA ", str.istitle),
        ("int", "1_+", lambda x: accepted(int, x)),
        ("float", "2e.+", lambda x: accepted(float, x)),
        ("regex", "xy0", lambda x: bool(re.fullmatch(r"(xy|0)*", x))),
        ("rfind", "a_b", lambda x: x.rfind("_")),
        ("tabs", "a\t ", lambda x: len(x.expandtabs(4))),
        ("utf8", "a凛🌙", lambda x: len(x.encode("utf8"))),
        ("difference", "abc", lambda x: x.count("a") - x.count("c")),
    ]:
        cases.append(
            Case(name, lambda w, t=text, f=fn: f("".join(t[i] for i in w)), len(text))
        )
    return cases


def accepted(fn, x):
    try:
        fn(x)
        return True
    except ValueError:
        return False
