"""独立枚举所有输入，验证题库完整性。"""
from itertools import product, combinations
from pathlib import Path
from runpy import run_path
from hashlib import sha256

source = Path(__file__).resolve().parents[2] / 'exams/closure.py'
domains = run_path(str(source))['domains']
cube = list(product(range(3), repeat=8))
seen = {}
families = list(domains())
assert len({n for n, _ in families}) == len(families) == 8
for name, flow in families:
    assert len(flow) == 20
    idx, = [i for i, (_, changed) in enumerate(flow) if changed]
    assert idx in (9, 10, 11)
    balance, dimensions, tables = [], [], []
    for k, (fn, flag) in enumerate(flow):
        y = [fn(x) for x in cube]
        assert type(flag) is bool and all(type(v) is int and v in (0, 1) for v in y)
        key = bytes(y)
        if key in seen:
            print('重复', name, k, seen[key])
        seen[key] = (name, k)
        balance.append(sum(y)/len(y))
        dimensions.append(sum(any(y[t] != y[t+s] for t in range(len(y)-s) if t//s%3<2)
                              for s in (3**j for j in range(8))))
        tables.append(int.from_bytes(key))
    assert min(balance) >= 0.35 and max(balance) <= 0.65
    assert min(dimensions) == 8
    print(name, round(min(balance), 3), round(max(balance), 3), min(dimensions),
          round(min((a^b).bit_count() for a,b in combinations(tables,2))/len(cube),3))
assert len(seen) == 160
print('文件摘要', sha256(source.read_bytes()).hexdigest())
