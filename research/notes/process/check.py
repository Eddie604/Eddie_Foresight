"""From the project root: python notes/process/check.py"""
import hashlib
from itertools import combinations, product
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from exams.process import domains


def main():
    cube = list(product(range(3), repeat=8))
    masks = [int.from_bytes(bytes(int(x[j] != x[k]) for x in cube), 'big')
             for j, k in combinations(range(8), 2)]
    streams = list(domains())
    assert len(streams) == len(set(name for name, _ in streams)) == 8
    digest = hashlib.sha256()
    print('domain switch(1-based) distinct global-range cheap-range costly-range change')
    for (name, flow), (other, repeat) in zip(streams, domains(), strict=True):
        assert name == other and len(flow) == 20 and isinstance(flow, list)
        assert all(type(b) is bool for f, b in flow)
        [boundary] = [t for t, (_, change) in enumerate(flow) if change]
        assert 8 <= boundary <= 12
        labels, cheap, costly, global_p = [], [], [], []
        digest.update(name.encode('ascii'))
        for (fn, flag), (again, marker) in zip(flow, repeat, strict=True):
            assert flag == marker
            raw = [fn(x) for x in cube]
            assert all(type(y) is int and y in (0, 1) for y in raw)
            assert raw == [again(x) for x in reversed(cube)][::-1]
            digest.update(bytes([flag]) + bytes(raw))
            word = int.from_bytes(bytes(raw), 'big')
            labels.append(word)
            total = word.bit_count()
            global_p.append(total / 6561)
            for mask in masks:
                pos = (mask & word).bit_count()
                costly.append(pos / 4374)
                cheap.append((total - pos) / 2187)
        delta = (labels[boundary-1] ^ labels[boundary]).bit_count() / 6561
        ranges = [f'{min(ps):.3f}..{max(ps):.3f}' for ps in (global_p, cheap, costly)]
        print(name, boundary+1, len(set(labels)), *ranges, f'{delta:.3f}', flush=True)
        assert delta > 0.25
        assert min(global_p) > 0.30 and max(global_p) < 0.70
        assert min(cheap + costly) > 0.15 and max(cheap + costly) < 0.85
    print('SHA256', digest.hexdigest())


if __name__ == '__main__':
    main()
