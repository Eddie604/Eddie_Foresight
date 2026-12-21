"""Eight small deterministic decision procedures. All randomness is local."""
from random import Random
from functools import partial
from operator import itemgetter


def _ledger(x, new, a, b, c):
    # Four income lines and four cost lines. Replace a unit subsidy
    # with a deduction capped by the last cost line.
    p, q, r, s, u, v, w, z = x
    profit = a*p + b*q + 2*r + s - 2*u - v - c*w - 2*z
    return profit + (min(z, s) if new else s)


def _assembly(x, new, a, b, c):
    # Two lines. Shared cutters under the new rule.
    raw, stock, cutters, saws, staff, temps, cell, bench = x
    left = min(a*raw + 1, 2*staff + cell)
    right = min(b*stock + 1, 2*temps + bench)
    if new:
        return min(left + right, c*cutters + 2*saws + 1)
    return min(left, c*cutters + 1) + min(right, 2*saws + 1)


def _battery(x, new, a, b, c):
    # Four intervals. Old meter credits generation before load.
    charge, loss, spill = b-1, 0, 0
    for t in range(4):
        supply, load = 2*x[2*t], 2*x[2*t+1]
        if t == 1:
            load += c-2
        if new:
            supply, load = -load, -supply
        for delta in (supply, -load):
            charge += delta
            loss += max(0, -charge)
            spill += max(0, charge-a-1)
            charge = max(0, min(charge, a+1))
    return charge - 7*loss - spill


def _packing(x, new, a, b, c):
    # Sequential parcel packing. The new depot sorts heaviest first.
    parcels = [v + 1 + (i == c) for i, v in enumerate(x)]
    if new:
        parcels.sort(reverse=True)
    free = []
    for size in parcels:
        for i, room in enumerate(free):
            if room >= size:
                free[i] -= size
                break
        else:
            free.append(a+3-size)
    return -10*len(free) + max(free) - b*free.count(1)


def _market(x, new, a, b, c):
    # Four unit bids meet four unit asks. A fee applies to each
    # trade. The new rebate credits every trade at the marginal gain.
    bids = sorted((2*v+1+(i == a) for i, v in enumerate(x[:4])), reverse=True)
    asks = sorted(2*v+(i == b) for i, v in enumerate(x[4:]))
    edges = [bid-ask-(c-1) for bid, ask in zip(bids, asks)]
    gains = [g for g in edges if g >= 0]
    if not gains:
        return 0
    if new:
        return len(gains) * (1 + gains[-1])
    return len(gains) + sum(gains)


def _roads(x, new, a, b, c):
    # Two lanes, three segments each and two crossover links.
    # Minimise total time or worst single delay.
    north, south = a*x[0]+1, b*x[1]+1
    combine = max if new else int.__add__
    for i in (2, 5):
        cross = c*x[i] + 1
        north, south = (combine(min(north, combine(south, cross)), 2*x[i+1]+1),
                        combine(min(south, combine(north, cross)), 2*x[i+2]+1))
    return -20*min(north, south) - sum(x)


def _queues(x, new, a, b, c):
    # Two parallel machines with family-specific tooling. Old dispatcher
    # chooses earliest start. New dispatcher chooses earliest completion.
    busy = [0, 0]
    for t, family in enumerate(x):
        times = (1 + (family == 1)*a + (family == 2),
                 1 + (family == 0)*b + (family == 2))
        if t == c:
            times = (times[0]+1, times[1]+1)
        line = int(busy[1] + new*times[1] < busy[0] + new*times[0])
        busy[line] += times[line]
    return -4*max(busy) - min(busy)


def _coop(x, new, a, b, c):
    # Three proposals. Each director votes for one option. Measure
    # the lead of the designated proposal before or after a runoff.
    votes = [0, 0, 0]
    for i, choice in enumerate(x):
        votes[choice] += 1 + (i == a) + (i == b)
    target = c % 3
    if new:
        out = min(range(3), key=votes.__getitem__)
        if target == out:
            return -12
        for i, choice in enumerate(x):
            if choice == out:
                votes[(choice+1+i%2) % 3] += 1 + (i == a) + (i == b)
        votes[out] = 0
    return votes[target] - max(votes[(target+1)%3], votes[(target+2)%3])


def _judge(x, *, procedure, order, regime, rates, threshold):
    return int(procedure(order(x), regime, *rates) >= threshold)


def domains():
    for index, procedure in enumerate((_ledger, _assembly, _battery, _packing,
                                       _market, _roads, _queues, _coop)):
        rng = Random(438125 + index*719)
        switch = rng.randrange(9, 12)
        flow = []
        for episode in range(20):
            if episode in (0, switch):
                base = rng.sample(range(8), 8)
            if episode == 0:
                signatures = set()
                probes = [tuple(rng.choices(range(3), k=8)) for _ in range(401)]
            for _ in range(100):
                roles = base.copy()
                i, j = rng.sample(range(8), 2)
                roles[i], roles[j] = roles[j], roles[i]
                order = itemgetter(*roles)
                rates = tuple(rng.randint(1, 3) for _ in range(3))
                regime = episode >= switch
                # Pick a feasible service standard using independent synthetics.
                values = sorted(procedure(tuple(rng.choices(range(3), k=8)), regime,
                                          *rates) for _ in range(401))
                cut = min(set(values), key=lambda v: (abs(values.index(v)-200), v))
                trial = partial(_judge, procedure=procedure, order=order,
                                regime=regime, rates=rates, threshold=cut)
                signature = bytes(map(trial, probes))
                if signature not in signatures and 145 <= sum(signature) <= 256:
                    signatures.add(signature)
                    flow.append((trial, episode == switch))
                    break
            else:
                raise RuntimeError('No suitable candidate')
        yield 'closure' + procedure.__name__, flow
