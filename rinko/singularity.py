"""Bounded numerical domain checks on one-coordinate slices of frozen programs."""

import math

import numpy as np

from .rollout import _rhs, _term


def walk(expr):
    yield expr
    for child in expr[1:]:
        if isinstance(child, list):
            yield from walk(child)


def _finite(call, *args):
    try:
        result = float(call(*args))
    except (ArithmeticError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _roots(function, center, scale):
    """Check origin, affine zero, sign changes and interior tangencies.

    A sign change at a discontinuity is not itself a zero. Check the residual
    against the denominator's own scale before admitting each trial.
    """
    from scipy.optimize import brentq, minimize_scalar

    points = np.unique(np.r_[0.0, center, center + scale * np.linspace(-3, 3, 49)])
    values = [_finite(function, z) for z in points]
    magnitude = max((abs(v) for v in values if v is not None), default=0)
    if not magnitude:
        return [0.0] if _finite(function, 0.0) == 0 else []

    trials = [0.0]
    b, a = _finite(function, 0.0), _finite(function, 1.0)
    if b is not None and a is not None and b != a:
        trials.append(b / (b - a))
    for i, val in enumerate(values):
        if val is None:
            continue
        if val == 0:
            trials.append(float(points[i]))
            continue
        if i == 0 or values[i - 1] is None:
            continue
        if (values[i - 1] < 0) != (val < 0):
            try:
                trials.append(brentq(function, points[i - 1], points[i], maxiter=64))
            except (ArithmeticError, ValueError, RuntimeError):
                pass
        if (
            0 < i < len(points) - 1
            and values[i + 1] is not None
            and abs(val) < min(abs(values[i - 1]), abs(values[i + 1]))
        ):
            try:
                minimum = minimize_scalar(
                    lambda z: abs(function(z)),
                    bounds=(points[i - 1], points[i + 1]),
                    method="bounded",
                    options={"xatol": 1e-13, "maxiter": 64},
                )
                if minimum.success:
                    trials.append(float(minimum.x))
            except (ArithmeticError, ValueError):
                pass
    roots = []
    for root in trials:
        if not math.isfinite(root):
            continue
        gap = _finite(function, root)
        if gap is None or abs(gap) > 1e-11 * magnitude:
            continue
        if all(abs(root - v) > 1e-7 * scale for v in roots):
            roots.append(root)
    return sorted(roots, key=lambda v: abs(v - center))[:3]


def _classify(sides, key):
    values = [[row[key] for row in side] for side in sides]
    if any(v is None for side in values for v in side):
        return "inconclusive"
    for side in values:
        if all(abs(b) > abs(a) * 5 for a, b in zip(side[-3:], side[-2:])):
            return "pole_like"
    left, right = values
    tol = 1e-5 * max(abs(left[-1]), abs(right[-1]), 1.0)
    if max(abs(side[-1] - side[-2]) for side in values) <= tol:
        return "finite_like" if abs(left[-1] - right[-1]) <= tol else "jump_like"
    return "inconclusive"


def _slices(programs):
    for name, p in programs.items():
        for j, term in enumerate(p["terms"]):
            for node in walk(term["expr"]):
                if node[0] == "div":
                    yield name, j, node[2]


def _weighted(term, v):
    return term["weight"] * _term(term["expr"], v, None)


def _sample(p, j, v, i, root, width):
    v[i] = root
    central = _finite(_rhs, p, v, None)
    sides = []
    for sign in (-1, 1):
        rows = []
        for power in (3, 5, 7, 9):
            step = sign * width * 10 ** (-power)
            v[i] = root + step
            rows.append(
                {
                    "offset": step,
                    "term": _finite(_weighted, p["terms"][j], v),
                    "rhs": _finite(_rhs, p, v, None),
                }
            )
        sides.append(rows)
    return {
        "rhs_at_root": central,
        "left": sides[0],
        "right": sides[1],
        "term_behavior": _classify(sides, "term"),
        "rhs_behavior": _classify(sides, "rhs"),
    }


def inspect_divisions(programs, t, x, max_cases=12):
    """Return finite, two-sided probes, including any cancellations in the RHS."""
    slopes = np.diff(x, axis=0) / np.diff(t)[:, None]
    features = np.column_stack((x[1:], slopes))
    vector = features[-1]
    scale = np.maximum(features.std(0), np.maximum(abs(vector) * 0.25, 1e-8))
    cases = []
    result = {"cases": cases, "divisions_examined": 0, "truncated": False}
    for name, j, den in _slices(programs):
        result["divisions_examined"] += 1
        p = programs[name]
        for i in sorted({u[1] for u in walk(den) if u[0] == "input"}):
            v = vector.copy()

            def evaluate(z, v=v, i=i, den=den):
                v[i] = z
                return _term(den, v, None)

            for root in _roots(evaluate, float(vector[i]), float(scale[i])):
                if len(cases) >= max_cases:
                    result["truncated"] = True
                    return result
                cases.append(
                    {
                        "name": name,
                        "index": j,
                        "input_index": i,
                        "input": p["inputs"][i],
                        "root": root,
                        "residual": evaluate(root),
                        "observed_range": [
                            float(features[:, i].min()),
                            float(features[:, i].max()),
                        ],
                        **_sample(p, j, v, i, root, max(abs(root), float(scale[i]))),
                    }
                )
    return result


def describe(result):
    if not result["divisions_examined"]:
        return ""
    if not result["cases"]:
        return "在所测单坐标切片未定位到分母零点，仍可能漏检。"
    cases = result["cases"]
    poles = [case for case in cases if case["rhs_behavior"] == "pole_like"]
    case = (poles or cases)[0]
    outcome = {
        "pole_like": "右端随扰动缩小出现发散迹象",
        "finite_like": "右端双侧趋于相近有限值，仍须遵守原定义域",
        "jump_like": "右端双侧存在跳变迹象",
        "inconclusive": "右端极限未判定",
    }[case["rhs_behavior"]]
    note = "达到探测上限。" if result["truncated"] else ""
    return (
        f"检验 {len(cases)} 处分母零点候选，其中 {len(poles)} 处疑似极点。"
        f"{case['name']} 在 {case['input']} 接近 {case['root']:.6g} 时，{outcome}。"
        f"有限切片的数值趋势不能证明极限。{note}"
    )
