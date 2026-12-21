"""Exhaustively check public behavior and balance without using any solver."""
from itertools import combinations, product
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from exams.equip import domains

xs = list(product(range(3), repeat=8))
x = np.asarray(xs)
masks = np.array([x[:, i] == x[:, j] for i,j in combinations(range(8),2)])
cheap, remote = [np.asarray(m, dtype=float) / m.sum(1)[:, None] for m in (masks, ~masks)]
runs = list(domains())
assert len(runs) == len(dict(runs)) == 8
for (name, flow), (name2, again) in zip(runs, domains(), strict=True):
    assert name == name2 and len(flow) == 20
    switch, = [i for i, (_, s) in enumerate(flow) if s]
    assert 8 <= switch <= 12
    labels = []
    for (fn,s), (other, flag) in zip(flow,again,strict=True):
        assert type(s) is bool and s == flag
        outputs = list(map(fn, xs))
        assert all(type(y) is int and y in (0,1) for y in outputs)
        assert outputs == list(map(other, xs))
        labels.append(outputs)
    y = np.asarray(labels)
    means, a, b = y.mean(1), cheap @ y.T, remote @ y.T
    jump = np.mean(y[switch] != y[switch-1])
    print(name, 'all / cheap / costly / switch', *(f'{n:.3f}' for n in
          [means.min(), means.max(), a.min(), a.max(), b.min(), b.max(), jump]), flush=True)
    assert jump > 0.15
    assert np.min([a.min(), b.min()]) > 0.2
    assert np.max([a.max(), b.max()]) < 0.8
    assert len(np.unique(y[:switch], axis=0)) >= 3
    assert len(np.unique(y[switch:], axis=0)) >= 3

# Independent, batched recalculation from the inputs and parameter values.
def reference(n, wiring, p):
    q = x[:, wiring].T
    if n == 1:
        return np.array([23,88,189,320,475,648,833,1024]) @ q >= p
    if n == 2:
        a,b,c,d = (q[::2]+1)*2+q[1::2]
        return b/(a+b) - p*d/(100*(c+d)) > 1e-10
    if n == 3:
        v = 14 + 2*q[0] + q[1]
        stopped = (2+q[2])*v + v**2/(10+2*(q[3]+q[4]-q[5]))
        return stopped+p > 60+9*q[6]+4*q[7]+1e-10
    if n == 4:
        t = 100
        traces = []
        for level in q:
            t = np.floor(.75*t + 25*level)
            traces.append(t)
        events = np.arange(1,9)[:,None]
        return ((events*(np.array(traces)>=p[1])).max(0) >
                (events*(np.array(traces)<=p[0])).max(0))
    if n == 5:
        phases = np.exp(.25j*np.pi*np.cumsum(q-1,axis=0))
        end = np.round(phases*1000).sum(0)
        return np.abs(end-complex(*p[:2])) <= p[2]+1e-9
    if n == 6:
        trajectory = p[0]+np.cumsum(q-1,axis=0)
        reflected = trajectory - np.minimum(0,np.minimum.accumulate(trajectory,axis=0))
        return reflected.max(0) > p[1]
    if n == 7:
        angles = np.vstack((q[0]*0, q[3]+q[5]+2*q[4], q[6]+3*q[7]))
        cosines = np.rint(1000*np.cos((angles[:,None]-angles[None,:])*np.pi/4))
        return np.einsum('ik,jk,ijk->k', q[:3]+1, q[:3]+1, cosines) >= p
    threshold = np.full(8,2)
    threshold[0], threshold[p[0]] = 1,p[1]
    closed = q >= threshold[:,None]
    return closed[:2].any(0) & closed[2:5].any(0) & closed[5:].any(0)

for n, (_, flow) in enumerate(runs,1):
    for fn, _ in flow:
        _, wiring, param = fn.args
        assert sorted(wiring) == list(range(8))
        assert np.array_equal(reference(n, wiring, param), list(map(fn, xs)))
print('Independent calculations agree.')
