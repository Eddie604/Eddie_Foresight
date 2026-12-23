"""Independent NumPy replay of the supplied JavaScript rectangle protocol."""

from __future__ import annotations

import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

FAMILIES = (
    "sin(a-b)",
    "tanh(ga+kb)",
    "exp(-(ga-kb)^2)",
    "none",
    "sin(3ab)",
    "cos(2(a^2+b^2))",
    "sin(5a+3b)",
)
EXPECTED = (
    (0.53139, 0.00266),
    (0.25130, 0.01721),
    (0.67563, 0.06456),
    (0.00240, 0.00240),
    (1.34536, 0.00246),
    (1.30161, 0.00246),
    (1.29529, 1.60194),
)
SEEDS = tuple((((i + 35) * 0x9E3779B9 + 2**31) % 2**32) - 2**31 for i in range(12))
TRANSFORMS = ("sin", "cos", "tanh", "gaussian", "square", "cube")
PRODUCTS = ("ab", "a²+b²", "a²−b²", "a²b", "b²a")


class Oracle:
    def __init__(self, seed, family):
        self.state = (int(seed) + 3245) % 2**32
        self.family = FAMILIES.index(family) if isinstance(family, str) else int(family)
        if not 0 <= self.family < len(FAMILIES):
            raise ValueError("unknown family")
        self.params = dict(
            g=0.4 + self.random(),
            k=0.4 + self.random(),
            c=0.5 + self.random(),
            d=-0.6 - self.random(),
        )
        self.calls = 0

    def random(self):
        self.state = (1664525 * self.state + 1013904223) % 2**32
        return self.state / 2**32

    def __call__(self, a, b):
        a, b = float(a), float(b)
        g, k, c, d = self.params.values()
        z = (
            math.sin(a - b),
            math.tanh(g * a + k * b),
            math.exp(-((g * a - k * b) ** 2)),
            0.0,
            math.sin(3 * a * b),
            math.cos(2 * (a * a + b * b)),
            math.sin(5 * a + 3 * b),
        )[self.family]
        self.calls += 1
        return np.array(
            [
                -3 * math.sin(a) + c * z + 0.002 * (2 * self.random() - 1),
                -1.8 * math.sin(b) + d * z + 0.002 * (2 * self.random() - 1),
            ]
        )

    def rectangle(self):
        a0, a1, b0, b1 = [2 * self.random() - 1 for _ in range(4)]
        x = np.array([[a0, b0], [a0, b1], [a1, b0], [a1, b1]])
        return x, np.array([self(a, b) for a, b in x])


def generate(seed, family):
    """Sample three independent blocks in stream order and return the live oracle."""
    oracle = Oracle(seed, family)

    def block(n, radius):
        x = np.empty((n, 2))
        y = np.empty((n, 2))
        for i in range(n):
            x[i] = [(2 * oracle.random() - 1) * radius for _ in range(2)]
            y[i] = oracle(*x[i])
        return x, y

    return block(48, 1.0), block(24, 1.0), block(250, 1.7), oracle


def _features(x, order):
    a, b = x.T
    if order == 1:
        values = np.stack(
            [u / 4 * a + v / 8 * b for u in range(1, 7) for v in range(-16, 17) if v]
        )
    else:
        values = np.stack(
            [
                s / 4 * h
                for h in (a * b, a * a + b * b, a * a - b * b, a * a * b, b * b * a)
                for s in range(1, 21)
            ]
        )
    return np.concatenate(
        [
            np.sin(values),
            np.cos(values),
            np.tanh(values),
            np.exp(-(values**2)),
            values**2,
            values**3,
        ]
    )


def _label(order, index):
    if order == 1:
        f, r = divmod(index, 192)
        u, v = divmod(r, 32)
        return dict(
            f=TRANSFORMS[f], u=(u + 1) / 4, v=(v - 16 if v < 16 else v - 15) / 8
        )
    f, r = divmod(index, 100)
    h, s = divmod(r, 20)
    return dict(f=TRANSFORMS[f], h=PRODUCTS[h], s=(s + 1) / 4)


def _design(x):
    return np.column_stack((np.ones(len(x)), x, np.sin(x)))


def _fit(tr, val, order):
    x, y = tr
    xv, yv = val
    tx, vx = _design(x), _design(xv)
    if order:

        def augment(data, base):
            extra = _features(data, order)
            return np.concatenate(
                (np.broadcast_to(base, (len(extra), *base.shape)), extra[:, :, None]),
                axis=-1,
            )

        tx, vx = augment(x, tx), augment(xv, vx)
    else:
        tx, vx = tx[None], vx[None]
    a = tx.swapaxes(1, 2)
    coeff = np.linalg.solve(a @ tx + 1e-8 * np.eye(tx.shape[-1]), a @ y)
    val_errors = np.sqrt(np.mean((vx @ coeff - yv) ** 2, axis=(1, 2)))
    j = int(np.argmin(val_errors))
    return dict(
        order=order,
        index=j,
        feature=_label(order, j) if order else None,
        validation=float(val_errors[j]),
        coeff=coeff[j].tolist(),
    )


def _test(model, te):
    x, y = te
    base = _design(x)
    if model["order"]:
        base = np.column_stack((base, _features(x, model["order"])[model["index"]]))
    return float(np.sqrt(np.mean((base @ model["coeff"] - y) ** 2)))


def evaluate(seed, family):
    train, valid, test, oracle = generate(seed, family)
    base = _fit(train, valid, 0)
    best = base
    probes = []
    candidates = []
    triggered = False
    for _ in range(6):
        points, y = oracle.rectangle()
        mixed = y[0] - y[1] - y[2] + y[3]
        probes.append(dict(x=points.tolist(), y=y.tolist(), mixed=mixed.tolist()))
        if np.max(np.abs(mixed)) > 0.00800001:
            triggered = True
            break
    if triggered:
        first = _fit(train, valid, 1)
        candidates.append(first)
        if first["validation"] <= 0.95 * base["validation"]:
            best = first
        if best["validation"] > 0.006:
            second = _fit(train, valid, 2)
            candidates.append(second)
            if (
                second["validation"] <= 0.95 * base["validation"]
                and second["validation"] < best["validation"]
            ):
                best = second
    return dict(
        seed=seed,
        params=oracle.params,
        triggered=triggered,
        probes=probes,
        training=base,
        candidates=candidates,
        order=best["order"],
        baseline=_test(base, test),
        adaptive=_test(best, test),
    )


def run():
    report = dict(
        protocol="48/24/250, independent uniform noise ±0.002, 6 random rectangles at most, 1e-8 ridge for all coefficients",
        conventions="Signed Math.imul seeds. Each rectangle draws a0,a1,b0,b1 on [-1,1], then noise in row-major order. Both expansions compete against 95% of baseline validation RMSE. Retain the smallest qualifying validation error and score on 250 held-out rows. No refit.",
        families={},
    )
    start = perf_counter()
    for name, reference in zip(FAMILIES, EXPECTED):
        rows = [evaluate(s, name) for s in SEEDS]
        means = [float(np.mean([r[k] for r in rows])) for k in ("baseline", "adaptive")]
        diff = [a - b for a, b in zip(means, reference)]
        report["families"][name] = dict(
            expected=reference,
            observed=means,
            difference=diff,
            agree_at_5dp=[round(a, 5) == b for a, b in zip(means, reference)],
            triggered=sum(r["triggered"] for r in rows),
            orders=[sum(r["order"] == i for r in rows) for i in (0, 1, 2)],
            trials=rows,
        )
        print(name, means, reference, report["families"][name]["orders"], flush=True)
    report["seconds"] = perf_counter() - start
    return report


if __name__ == "__main__":
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(run(), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
