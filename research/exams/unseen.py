"""Reserved streams of deterministic, fictional toy worlds."""

from functools import partial
from random import Random


def _dune(axes, p, x):
    # A visitor selects one of three sand textures.
    return int(x[axes[0]] == p)


def _grove(axes, p, x):
    # A resting spot has either a favourite canopy or the seasonal ground cover.
    a, b = axes[:2]
    return int(x[a] == 2 or x[b] == p)


def _terrace(axes, p, x):
    # Compare the silhouettes of two pairs of buildings.
    a, b, c, d = axes[:4]
    west = max(x[a], x[b])
    east = max(x[c], x[d])
    if west == east:
        return int((west == 2) == bool(p))
    return int(west > east)


def _matinee(axes, p, x):
    # One festival slot uses a guest's rule, the others the local rule.
    slot, guest, local = axes[:3]
    if x[slot] == p:
        return int(x[guest] == 1)
    return int(x[local] != 0)


def _plaza(axes, p, x):
    # The plaza moves round the middle floor of a three-level grid.
    a, b, c = axes[:3]
    u, v = p
    distance = abs(x[a] - u) + abs(x[b] - v) + abs(x[c] - 1)
    return int(distance <= 2)


def _round(axes, p, x):
    # Three steps of a round dance, on a three-position circle.
    a, b, c = axes[:3]
    return int((x[a] + x[b] + x[c]) % 3 == p)


def _panel(axes, p, x):
    # Opposed views with two double votes. Neutral votes contribute zero.
    a, b, c, d, e, f = axes[:6]
    score = 2 * (x[a] - x[b]) + x[c] + x[d] - x[e] - x[f]
    return int(score >= p)


def _mosaic(axes, p, x):
    # Is there a four-neighbour band from left to right on a 2 x 4 mosaic?
    # A column with both tiles usable allows changing rows.
    prev_top = prev_bottom = True
    for col in range(4):
        top = x[axes[2 * col]] != p
        bottom = x[axes[2 * col + 1]] != p
        if not ((prev_top and top) or (prev_bottom and bottom)):
            return 0
        prev_top, prev_bottom = top, bottom
    return 1


def domains():
    ternary = (0, 1, 2)
    perimeter = tuple((i, j) for i in ternary for j in ternary if (i, j) != (1, 1))
    for index, (name, rule, options) in enumerate((
        ("unseen_dune", _dune, ternary),
        ("unseen_grove", _grove, ternary),
        ("unseen_terrace", _terrace, (0, 1)),
        ("unseen_matinee", _matinee, ternary),
        ("unseen_plaza", _plaza, perimeter),
        ("unseen_round", _round, ternary),
        ("unseen_panel", _panel, (-1, 0, 1, 2)),
        ("unseen_mosaic", _mosaic, ternary),
    )):
        rng = Random(572631 + 7919 * index)
        first = tuple(rng.sample(range(8), 8))
        # Reassign each half to different roles. For small rules this
        # replaces the entire support. The ladder also changes neighbours.
        second = tuple(first[i] for i in (6, 4, 5, 7, 1, 3, 0, 2))
        change = rng.randrange(8, 13)
        flow = []
        for t in range(20):
            axes = first if t < change else second
            fn = partial(rule, axes, rng.choice(options))
            flow.append((fn, t == change))
        yield name, flow
