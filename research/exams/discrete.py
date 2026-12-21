"""Eight independent streams of finite combinatorial decisions."""
from functools import partial
from itertools import permutations
from random import Random


def _mirror(x, a, b, c, d, fixed):
    # Two switches: reflection axis and whether the selector agrees.
    pivot = (fixed + (x[c] == x[d])) % 3
    return int((x[a] + x[b] + pivot) % 3 == 0)


def _paths(x, a, b, c, d, closed):
    # Two parallel routes, each comprising two links in series.
    return int((x[a] != closed[0] and x[b] != closed[1]) or
               (x[c] != closed[2] and x[d] != closed[3]))


def _packing(x, ring, blocked):
    ok = [x[i] != blocked for i in ring]
    # Every independent triple in C7 has cyclic gaps 2, 2, 3.
    return int(any(ok[i] and ok[(i+2) % 7] and ok[(i+4) % 7] for i in range(7)))


def _inversions(x, word, rank):
    seq = [rank[x[i]] for i in word]
    return int(sum(u > v for t, u in enumerate(seq) for v in seq[t+1:]) >= 4)


def _sets(x, left, right, rename):
    a = {x[i] for i in left}
    b = {rename[x[i]] for i in right}
    return int(len(a & b) >= 2)


_MATCHES = tuple(permutations(range(3)))


def _assignment(x, slots, rename):
    # Three people name two (possibly identical) jobs each.
    choices = [(x[i], rename[x[j]]) for i, j in slots]
    return int(any(all(t in pair for t, pair in zip(m, choices)) for m in _MATCHES))


def _ballot(x, word, order):
    h = 0
    for i in word:
        h += order[x[i]] - 1
        if h < 0:
            return 0
    return 1


def _line(x, coords, offset):
    (a, b), (c, d), (e, f) = coords
    dx, dy = x[c] - x[a], x[d] - x[b]
    u, v = x[e] + offset[0] - x[a], x[f] + offset[1] - x[b]
    return int((dx*v - dy*u) % 3 == 0)


def _build(family, p, arg):
    if family == 0:
        return partial(_mirror, a=p[0], b=p[1], c=p[2], d=p[3], fixed=arg)
    if family == 1:
        return partial(_paths, a=p[0], b=p[1], c=p[2], d=p[3], closed=arg)
    if family == 2:
        return partial(_packing, ring=p[:7], blocked=arg)
    if family == 3:
        return partial(_inversions, word=p[:5], rank=arg)
    if family == 4:
        return partial(_sets, left=p[:3], right=p[3:6], rename=arg)
    if family == 5:
        return partial(_assignment, slots=tuple(zip(p[:3], p[3:6])), rename=arg)
    if family == 6:
        return partial(_ballot, word=p[:5], order=arg)
    return partial(_line, coords=tuple(zip(p[:3], p[3:6])), offset=arg)


def domains():
    for family, cut in enumerate((9, 11, 10, 9, 10, 11, 9, 10)):
        rng = Random(820431 + family)
        p = tuple(rng.sample(range(8), 8))
        # Each break moves the two unused or less central axes to the front.
        new = tuple(p[i] for i in (7, 6, 3, 5, 0, 4, 2, 1))
        if family in (0, 2):
            params = range(3)
        elif family == 1:
            params = [(0, 0, a, b) for a in range(3) for b in range(3)]
        elif family == 7:
            params = [(a, b) for a in range(3) for b in range(3)]
        else:
            params = _MATCHES
        flow = []
        last = None
        for t in range(20):
            arg = rng.choice([v for v in params if v != last])
            fn = _build(family, p if t < cut else new, arg)
            flow.append((fn, t == cut))
            last = arg
        yield f"discrete_{family+1:02d}", flow
