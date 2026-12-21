"""Deterministic engineering models with discrete controls."""
from functools import partial
from math import cos, sin, pi
from random import Random


def _tip(q, gap):
    # End displacement of a clamped beam with eight equally spaced loads.
    displacement = sum(i*i*(24-i)*p for i, p in enumerate(q, 1))
    return displacement >= gap


def _bridge(q, trim):
    # Two series resistors per arm. Compare divider voltages without division.
    a, b, c, d = (2 + 2*q[i] + q[i+1] for i in range(0, 8, 2))
    return 100*b*(c+d) > trim*d*(a+b)


def _stop(q, margin):
    # cm, 0.1 s. Coast during latency then apply a constant net deceleration.
    v = 14 + 2*q[0] + q[1]
    lag = 2 + q[2]
    decel = 5 + q[3] + q[4] - q[5]
    distance = 60 + 9*q[6] + 4*q[7] - margin
    return 2*decel*(distance - v*lag) < v*v


def _relay(q, params):
    low, high = params
    # Temperature after each heating period, in scaled units.
    temp = 100
    on = False
    for setting in q:
        temp = (3*temp + 100*setting)//4
        if temp >= high:
            on = True
        elif temp <= low:
            on = False
    return on


_COS = tuple(round(1000*cos(i*pi/4)) for i in range(8))
_SIN = tuple(round(1000*sin(i*pi/4)) for i in range(8))


def _reach(q, target):
    # Serial manipulator with eight unit links, +/- 45 degrees per joint.
    x = y = angle = 0
    for turn in q:
        angle = (angle + turn - 1) % 8
        x += _COS[angle]
        y += _SIN[angle]
    u, v, radius = target
    return (x-u)**2 + (y-v)**2 <= radius**2


def _spill(q, params):
    volume, capacity = params
    for inflow in q:
        volume = max(0, volume + inflow - 1)
        if volume > capacity:
            return True
    return False


def _light(q, threshold):
    # Three coherent beams. Selectable phase shifters in the last two arms.
    a, b, c = 1+q[0], 1+q[1], 1+q[2]
    j = (q[3]+2*q[4]+q[5]) % 8
    k = (q[6]+3*q[7]) % 8
    intensity = 1000*(a*a+b*b+c*c) + 2*(
        a*b*_COS[j] + a*c*_COS[k] + b*c*_COS[(j-k) % 8])
    return intensity >= threshold


def _power(q, sensitive):
    # Three series stages, each with parallel contacts.
    p, r = sensitive
    return ((q[0] >= 1 or q[1] == 2)
            and max(q[2:5]) == 2
            and (max(q[5:]) == 2 or q[p] >= r))


def _run(fn, wiring, param, x):
    return int(fn(tuple(x[i] for i in wiring), param))


def domains():
    specs = (
        (_tip, (3300, 3500, 3700, 3900)),
        (_bridge, (92, 97, 101, 106)),
        (_stop, (-3, 0, 2, 4)),
        (_relay, ((78, 122), (75, 120), (84, 121), (80, 116))),
        (_reach, ((4000, 0, 4100), (3700, 500, 4200),
                  (4200, -500, 4300), (4300, 300, 4400))),
        (_spill, ((0, 1), (0, 2), (1, 2), (2, 3))),
        (_light, (8500, 9500, 11000, 12000)),
        (_power, ((5, 1), (6, 1), (7, 1), (5, 2))),
    )
    for n, (fn, params) in enumerate(specs):
        rng = Random(417170 + n)
        change = rng.randrange(8, 13)
        wiring = rng.sample(range(8), 8)
        flow = []
        for t in range(20):
            if t == change:
                while True:
                    fresh = rng.sample(range(8), 8)
                    if all(a != b for a, b in zip(fresh, wiring)):
                        wiring = fresh
                        break
            if t % 4 == 0:
                sequence = rng.sample(params, 4)
            flow.append((partial(_run, fn, tuple(wiring), sequence[t % 4]), t == change))
        yield f'equip_{n+1:02d}', flow
