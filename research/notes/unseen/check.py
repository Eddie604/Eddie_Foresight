"""Validate the reserve without importing the host, other exams or any learner."""

from itertools import combinations, product
from pathlib import Path
import runpy

source = Path(__file__).resolve().parents[2] / 'exams' / 'unseen.py'
generate = runpy.run_path(str(source))['domains']
streams = list(generate())
assert len(streams) == len({name for name, _ in streams}) == 8
cube = list(product(range(3), repeat=8))
pairs = list(combinations(range(8), 2))
cheap = [[i for i, x in enumerate(cube) if x[j] == x[k]] for j, k in pairs]
assert all(len(ids) == 2187 for ids in cheap)


def support(labels):
    relevant = set()
    for j in range(8):
        stride = 3 ** (7 - j)
        if any(labels[i] != labels[i + stride] for i, x in enumerate(cube) if x[j] < 2):
            relevant.add(j)
    return tuple(sorted(relevant))


print('domain switch(1-based) distinct full cheap complement')
for (name, flow), (name2, again) in zip(streams, generate(), strict=True):
    assert name == name2 and type(name) is str
    assert type(flow) is list and len(flow) == 20
    change, = [i for i, (_, marker) in enumerate(flow) if marker]
    assert 8 <= change <= 12
    rates = [[], [], []]
    seen = {}
    regimes = [set(), set()]
    roles = [set(), set()]
    for t, ((fn, marker), (other, marker2)) in enumerate(zip(flow, again, strict=True)):
        assert type(marker) is bool and marker is marker2
        labels = [fn(x) for x in cube]
        assert all(type(y) is int and y in (0, 1) for y in labels)
        assert labels == [other(x) for x in cube]
        key = bytes(labels)
        regimes[int(t >= change)].add(key)
        if key not in seen:
            seen[key] = support(labels)
        roles[int(t >= change)].add(seen[key])
        total = sum(labels)
        rates[0].append(total / len(labels))
        for ids in cheap:
            hits = sum(labels[i] for i in ids)
            rates[1].append(hits / len(ids))
            rates[2].append((total - hits) / (len(labels) - len(ids)))
    assert regimes[0].isdisjoint(regimes[1])
    assert all(len(s) >= 2 for s in regimes)
    assert all(len(r) == 1 for r in roles)
    print(name, change+1, len(seen), *(f'{min(r):.3f}..{max(r):.3f}' for r in rates))
    for r, bound in zip(rates, (0.25, 0.15, 0.20), strict=True):
        assert bound <= min(r) and max(r) <= 1 - bound, (name, min(r), max(r))
print('OK')
