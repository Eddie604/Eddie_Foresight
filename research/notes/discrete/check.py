"""Run python notes/discrete/check.py from the project root."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from exams.discrete import domains
from itertools import combinations, product
from hashlib import sha256
import numpy as np

def check():
    X = list(product(range(3), repeat=8))
    arr = np.asarray(X)
    cheap = np.stack([arr[:, j] == arr[:, k] for j,k in combinations(range(8), 2)])
    counts = cheap.astype('int32')
    left, right = list(domains()), list(domains())
    assert len(left) == len({n for n, _ in left}) == 8
    assert len(right) == 8
    seen = set()
    for (name, stream), (n2, clone) in zip(left, right):
        assert name == n2 and len(stream) == len(clone) == 20
        assert all(type(s) is bool for _, s in stream)
        cuts = [i for i, (_, s) in enumerate(stream) if s]
        assert len(cuts) == 1 and 9 <= cuts[0] <= 11
        yy = []
        for (fn, switch), (g, switch2) in zip(stream, clone):
            y = list(map(fn, X))
            assert all(type(t) is int and t in (0,1) for t in y)
            assert y == list(map(g, X)) and switch == switch2
            yy.append(y)
        Y = np.asarray(yy, dtype='int32').T
        assert (np.mean(Y[:,1:] != Y[:,:-1], axis=0) > .01).all()
        before, after = (set(map(bytes, mat.T.astype('uint8'))) for mat in np.split(Y, cuts, axis=1))
        assert before.isdisjoint(after) and (before | after).isdisjoint(seen)
        seen |= before | after
        A = counts @ Y
        B = Y.sum(axis=0) - A
        rates = [Y.mean(axis=0), A/2187, B/4374]
        print(name, *(f'{r.min():.3f}–{r.max():.3f}' for r in rates), flush=True)
        assert all(r.min() > .1 and r.max() < .9 for r in rates)

if __name__ == '__main__':
    check()
    print(sha256((Path(__file__).resolve().parents[2]/'exams/discrete.py').read_bytes()).hexdigest())
