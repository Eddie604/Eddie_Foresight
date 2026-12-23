"""Observation -> neural program proposal -> execution -> disproof -> online update."""

from time import perf_counter
import numpy as np
from .programs import decode, execute, forecast, space


def render(code):
    z = "x"
    for op in code:
        if op in ("sin", "cos", "sqrt"):
            z = f"{op}({z})"
        elif op == "inv":
            z = f"(1/({z}))"
        else:
            suffix = dict(
                sq="**2", inc="+1", dec="-1", plus="+x", minus="-x", mul="*x", div="/x"
            )[op]
            z = f"({z}{suffix})"
    return z


def fit(code, x, y):
    z = execute(code, x)
    if not np.isfinite(z).all() or np.max(abs(z)) > 1e20:
        return
    d = z - z.mean()
    v = d @ d
    if v < 1e-16:
        return
    a = float(d @ (y - y.mean()) / v)
    b = float(y.mean() - a * z.mean())
    error = float(np.sqrt(np.mean((a * z + b - y) ** 2)) / max(1e-9, np.std(y)))
    if not np.isfinite([a, b, error]).all():
        return
    return dict(code=list(code), a=a, b=b, error=error)


def apply(tool, x):
    return tool["a"] * execute(tool["code"], x) + tool["b"]


def formula(tool):
    from fractions import Fraction

    def fmt(v):
        r = Fraction(v).limit_denominator(1000)
        return str(r) if abs(float(r) - v) < 1e-11 else f"{v:.10g}"

    a, b = fmt(tool["a"]), fmt(tool["b"])
    body = render(tool["code"])
    return (body if a == "1" else f"{a}*{body}") + (
        "" if b == "0" else ("+" if tool["b"] >= 0 else "") + b
    )


def norm(x):
    return x / max(float(np.linalg.norm(x)), 1e-9)


def candidates(state, text, bank, neural, mode):
    # The online classifier has one learned row for each newly admitted program.
    # A macro R(z,x) substitutes z for the accumulator while x stays bound.
    cold = space()[0]
    if mode == "cold":
        yield from cold
        return
    if mode == "neural":
        yield from neural
        return
    rows = bank.get("rows", [])
    scored = []
    for row in rows:
        score = state @ row["w"] + 0.15 * (text @ row["language"]) + row["bias"]
        scored.append((float(score), tuple(row["code"])))
    scored.sort(reverse=True)
    reuse = [c for score, c in scored if score > 0]
    # Learned chunks may apply to expressions longer than the four-slot decoder.
    rules = [tuple(c) for c in bank.get("rules", [])]
    # A poor direct prediction can still be a useful intermediate coordinate.
    inputs = list(dict.fromkeys([c for _, c in scored] + neural[:4]))
    extensions = [p + r for p in inputs for r in rules if 4 < len(p + r) <= 8]
    streams = [iter(s) for s in [cold, neural, reuse + extensions]]
    order = (
        [0, 1]
        if mode == "mixed"
        else [0, 1, 2]
        if mode == "fixed"
        else ([2, 0, 1] if scored and scored[0][0] > 0.6 else [0, 1, 0, 2])
    )
    seen = set()
    for _ in range(512):
        for i in order:
            c = next(streams[i], None)
            if c is not None and c not in seen:
                seen.add(c)
                yield c


def update(bank, tool, h, t, tried):
    code = tool["code"]
    rows = bank.setdefault("rows", [])
    row = next((r for r in rows if r["code"] == code), None)
    if row is None:
        row = dict(
            code=code, w=[0.0] * len(h), language=[0.0] * len(t), bias=0.0, hits=0
        )
        rows.append(row)
    # Normalized online delta rule. Penalize rejected tools only if a verified replacement exists.
    for r in rows:
        if r is not row and tuple(r["code"]) not in tried:
            continue
        target = 1.0 if r is row else -0.25
        delta = 0.8 * (target - (h @ r["w"] + 0.15 * (t @ r["language"]) + r["bias"]))
        r["w"] = (np.asarray(r["w"]) + delta * h).tolist()
        r["language"] = (np.asarray(r["language"]) + delta * t).tolist()
        r["bias"] = float(np.clip(r["bias"] + 0.03 * delta, -0.25, 0.25))
    row["hits"] += 1
    if len(rows) > 32:
        rows.pop(0)
    # Mine repeated parameterized instruction subsequences across DISTINCT programs.
    support = {}
    for r in rows:
        seq = r["code"]
        for i in range(len(seq)):
            for j in range(i + 2, len(seq) + 1):
                support.setdefault(tuple(seq[i:j]), set()).add(tuple(seq))
    ranked = sorted(
        (
            (len(v) * (len(k) - 1) - len(k), k)
            for k, v in support.items()
            if len(v) >= 2
        ),
        reverse=True,
    )
    bank["rules"] = [list(k) for gain, k in ranked if gain >= 0][:8]


def solve(
    x,
    y,
    test=None,
    *,
    bank=None,
    language=None,
    mode="online",
    cap=64,
    learn=True,
    epsilon=1e-7,
):
    start = perf_counter()
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if not (
        x.ndim == 1
        and x.shape == y.shape
        and 3 <= len(x) <= 256
        and np.all(np.isfinite([x, y]))
        and np.max(abs(x)) <= 1e8
        and np.max(abs(y)) <= 1e12
        and len(set(x)) >= 3
    ):
        raise ValueError("需要至少三个不同的有限输入，且数据应在计算范围内。")
    bank = {} if bank is None else bank
    if mode == "cold":
        h, neural = np.zeros(96), []
    else:
        z, neural = decode(x, y)
        h = norm(z)
    t = np.zeros(32) if language is None else norm(np.asarray(language, float))
    best = None
    tried = set()
    checks = 0
    rejected = None
    for code in candidates(h, t, bank, neural, mode):
        if len(tried) >= cap:
            break
        tried.add(code)
        trial = fit(code, x, y)
        if not trial:
            continue
        if best is None or trial["error"] < best["error"]:
            best = trial
        if trial["error"] <= epsilon:
            best = trial
            break
    # One sealed check, never used for reranking or a retry.
    passed = False
    if best and test is not None and best["error"] <= epsilon:
        xx, yy = map(lambda v: np.asarray(v, float), test)
        if not (
            xx.shape == yy.shape
            and xx.ndim == 1
            and len(set(xx)) >= 2
            and np.isfinite([xx, yy]).all()
            and set(xx).isdisjoint(x)
        ):
            raise ValueError("验证集需要两个以上独立输入，且不得与训练集重复。")
        pred = apply(best, xx)
        checks = len(xx)
        diff = abs(pred - yy)
        passed = bool(
            np.isfinite(pred).all()
            and np.max(diff) <= epsilon * max(1.0, float(np.std(yy)))
        )
        if not passed:
            j = int(np.argmax(diff))
            rejected = dict(
                x=float(xx[j]),
                actual=float(yy[j]),
                predicted=float(pred[j]) if np.isfinite(pred[j]) else None,
            )
    if passed and learn and mode == "online":
        update(bank, best, h, t, tried)
    return dict(
        tool=best,
        passed=passed,
        checks=checks,
        candidates=len(tried),
        counterexample=rejected,
        top=[render(c) for c in neural[:3]],
        elapsed_ms=round(1000 * (perf_counter() - start), 3),
    )


def explore(oracle, grid, *, active=True):
    # Only these queries reach the instrument. Reserve two additional independent probes downstream.
    grid = np.asarray(grid, float)
    ids = [0, len(grid) // 2, len(grid) - 1]
    vals = [oracle(grid[i]) for i in ids]
    for j in range(4):
        x = grid[ids]
        y = np.array(vals)
        rest = np.delete(np.arange(len(grid)), ids)
        if active:
            _, proposed = decode(x, y)
            trial = [fit(c, x, y) for c in proposed[:24] + list(space()[0][:12])]
            valid = sorted((v for v in trial if v), key=lambda v: v["error"])[:6]
            guesses = [apply(v, grid[rest]) for v in valid] + [
                forecast(x, y, grid[rest])
            ]
            score = np.std(np.nan_to_num(guesses, nan=0, posinf=0, neginf=0), axis=0)
            idx = rest[score.argmax()]
        else:
            idx = rest[np.argmax(abs(grid[rest, None] - x).min(1))]
        ids.append(int(idx))
        vals.append(oracle(grid[idx]))
    return grid[ids], np.asarray(vals)


def neural_readout(x, y, query, codes, *, control=None):
    """Fit output weights after augmenting frozen tanh units with executable features."""
    from .programs import weights

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    query = np.asarray(query, float)
    both = np.r_[x, query]
    raw = weights()["W"][0, :8].astype(float) * 4
    phi = np.tanh(both[:, None] * raw)
    if control is not None:
        phi = np.c_[phi, control]
    elif codes:
        added = np.column_stack([execute(d, both) for d in codes])
        # Eligibility only depends on the observed support.
        keep = np.all(
            np.isfinite(added[: len(x)]) & (np.abs(added[: len(x)]) < 1e18), axis=0
        )
        phi = np.c_[phi, added[:, keep]]
    v = phi[: len(x)]
    phi = (phi - v.mean(0)) / np.maximum(v.std(0), 1e-9)
    v = phi[: len(x)]
    w = np.linalg.solve(v.T @ v + 0.001 * np.eye(v.shape[1]), v.T @ (y - y.mean()))
    with np.errstate(all="ignore"):
        return phi[len(x) :] @ w + y.mean()
