"""Eight synthetic procedural devices. All programs accept the full ternary cube."""
from datetime import date
from heapq import heapify, heappop
from operator import itemgetter
from random import Random
import re
from statistics import median


def _relay(read, rng, phase):
    # Heating relay. The third channel remembers the earlier state.
    low, high = rng.choice(((-1, 1), (-2, 1), (-1, 2)))
    hold = 1 if high == 2 else 2 if low == -2 else rng.choice((1, 2))

    def run(x):
        actual, target, previous, *_ = read(x)
        gap = target - actual
        return int(gap >= high or (gap > low and previous >= hold))
    return run


def _log(read, rng, phase):
    # Consecutive alarms versus a return to alarm after a single other sample.
    alarm = str(rng.randrange(3))
    between = f'[^{alarm}]' if phase else ''
    pattern = re.compile(alarm + between + alarm)
    length = rng.choice((7, 8))

    def run(x):
        return int(pattern.search(''.join(map(str, read(x)[:length]))) is not None)
    return run


def _dispatch(read, rng, phase):
    # Four simultaneous arrivals. Lower rank served first; stable tie order.
    target = rng.choice((1, 2))
    limit = rng.choice((1, 2, 3))

    def run(x):
        y = read(x)
        queue = [(y[i], i, y[4 + i] + 1) for i in range(4)]
        heapify(queue)
        elapsed = 0
        while True:
            _, job, duration = heappop(queue)
            if job == target:
                return int(elapsed <= limit)
            elapsed += duration
    return run


def _filter(read, rng, phase):
    # Median filter; one channel has a per-batch calibration offset.
    n = rng.choice((5, 7))
    correction = rng.choice((-1, 1))
    pos = rng.randrange(n)

    def run(x):
        signals = read(x)
        v = list(signals[:n])
        v[pos] += correction
        level = median(v)
        white = level > 1 or (level == 1 and signals[-1] >= 1 + (correction > 0))
        return int(white if phase else not white)
    return run


def _edit(read, rng, phase):
    # Fixed-width editor. Ignore backspace on empty and input at capacity.
    insert, erase = rng.choice(((0, 2), (0, 1))) if phase else rng.choice(((2, 0), (1, 0)))
    initial = rng.choice((0, 1))
    cap = rng.choice((3, 4, 5))

    def run(x):
        buf = ['.'] * initial
        for key in read(x):
            if key == insert and len(buf) < cap:
                buf.append('.')
            elif key == erase and buf:
                buf.pop()
        return int(len(buf) >= 2)
    return run


def _route(read, rng, phase):
    # Gates are closed, one-way or two-way. Four one-way signs can be reversed.
    edges = ((0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 4), (1, 2), (2, 3))
    reverse = set(rng.sample(range(6), 4))
    signs = tuple((b, a) if i in reverse else (a, b)
                  for i, (a, b) in enumerate(edges))

    def run(x):
        links = [[] for _ in range(5)]
        for gate, (a, b) in zip(read(x), signs):
            if gate:
                links[a].append(b)
            if gate == 2:
                links[b].append(a)
        seen = {0}
        fringe = [0]
        while fringe:
            for b in links[fringe.pop()]:
                if b not in seen:
                    seen.add(b)
                    fringe.append(b)
        return int(4 in seen)
    return run


def _calendar(read, rng, phase):
    # Base-three fields: year offset 0..26, month 1..9, day 1..27.
    epoch = rng.randrange(2000, 2030)
    start = rng.choice((3, 4, 5))

    def run(x):
        a, b, c, d, e, f, g, h = read(x)
        stamp = date(epoch + 9*a + 3*b + c, 1 + 3*d + e, 1 + 9*f + 3*g + h)
        return int((stamp.weekday() - start) % 7 < 3)
    return run


def _box(read, rng, phase):
    # Rotate the parcel in right-angle steps. One axis may need extra padding.
    axis = rng.randrange(3)
    pad = rng.choice((0, 1))

    def run(x):
        v = read(x)
        parcel = list(v[:3])
        parcel[axis] += int(v[6] == pad)
        space = list(v[3:6])
        space[axis] += int(v[7] == 2)
        return int(all(a <= b for a, b in zip(sorted(parcel), sorted(space))))
    return run


def domains():
    programs = (_relay, _log, _dispatch, _filter, _edit, _route, _calendar, _box)
    for index, build in enumerate(programs):
        rng = Random(701935 + index)
        boundary = rng.randrange(8, 13)
        pins = rng.sample(range(8), 8)
        flow = []
        for t in range(20):
            if t == boundary:
                # A replacement board remaps every channel in one operation.
                old = pins
                while True:
                    pins = rng.sample(range(8), 8)
                    if all(a != b for a, b in zip(old, pins)):
                        break
            fn = build(itemgetter(*pins), rng, t >= boundary)
            flow.append((fn, t == boundary))
        yield 'process' + build.__name__, flow
