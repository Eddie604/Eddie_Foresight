"""Replay the fitted, full-precision expression trees. Labels are never executable."""

import math

import numpy as np


def chain(code, feature):
    """Expand the accumulator instructions in programs.execute, keeping x bound."""
    expr = feature
    binary = {"plus": "add", "minus": "sub", "mul": "mul", "div": "div"}
    for op in code:
        if op in binary:
            expr = [binary[op], expr, feature]
        elif op in ("inc", "dec"):
            expr = ["add" if op == "inc" else "sub", expr, ["const", 1.0]]
        elif op == "inv":
            expr = ["div", ["const", 1.0], expr]
        elif op in ("sq", "sqrt", "sin", "cos"):
            expr = [op, expr]
        else:
            raise ValueError("未知的特征指令。")
    return expr


def _finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ArithmeticError("中间值非有限。")
    return value


def _term(expr, x, diag, depth=0):
    if depth > 16 or not isinstance(expr, list) or len(expr) not in (2, 3):
        raise ValueError("表达式超出深度或节点格式无效。")
    op = expr[0]
    if len(expr) == 2:
        if op == "input":
            if type(expr[1]) is not int or not 0 <= expr[1] < len(x):
                raise ValueError("未知输入索引。")
            return float(x[expr[1]])
        if op == "const":
            return _finite(expr[1])
        v = _term(expr[1], x, diag, depth + 1)
        if op == "sq":
            return _finite(v * v)
        if op == "sqrt":
            if v < 0:
                raise ArithmeticError("根号内为负数。")
            return math.sqrt(v)
        if op == "sqrt_pos":
            return math.sqrt(max(0, v))
        if op == "abs":
            return abs(v)
        if op == "sin":
            return math.sin(v)
        if op == "cos":
            return math.cos(v)
    else:
        a = _term(expr[1], x, diag, depth + 1)
        b = _term(expr[2], x, diag, depth + 1)
        if op == "add":
            return _finite(a + b)
        if op == "sub":
            return _finite(a - b)
        if op == "mul":
            return _finite(a * b)
        if op == "div":
            if diag is not None:
                prev = diag["min_abs_denominator"]
                diag["min_abs_denominator"] = (
                    abs(b) if prev is None else min(prev, abs(b))
                )
                if abs(b) <= 1e-9:
                    diag["near_singular"] = True
            if b == 0:
                raise ArithmeticError("表达式分母为零。")
            return _finite(a / b)
    raise ValueError("表达式含未知运算或参数个数不匹配。")


def _validate(program, d):
    if program.get("version") != 1 or program.get("mode") not in ("rate", "value"):
        raise ValueError("无法执行该版本或类型的公式。")
    if len(program["inputs"]) != d:
        raise ValueError("输入维数与公式不符。")
    if not isinstance(program["terms"], list):
        raise ValueError("公式项必须以数组给出。")


def _rhs(program, x, diag):
    parts = (
        _finite(term["weight"]) * _term(term["expr"], x, diag)
        for term in program["terms"]
    )
    return _finite(math.fsum(parts) + _finite(program["bias"]))


def execute(program, inputs):
    """One scalar rate or response, with no dependence on a parent dataset."""
    x = np.asarray(inputs, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("需要一行有限输入。")
    _validate(program, len(x))
    return _rhs(program, x, None)


def predict(programs, last_two, intervals, *, limit=1e12):
    """Advance all components synchronously from exactly two observed states.

    intervals[0] spans those two rows. The remaining intervals specify the
    entire requested horizon. Invalid shapes raise. Arithmetic failure returns
    only complete rows and a one-based stop index.
    """
    initial = np.asarray(last_two, dtype=float)
    steps = np.asarray(intervals, dtype=float)
    d = len(programs)
    if not d or initial.shape != (2, d) or not np.isfinite(initial).all():
        raise ValueError("需要按公式顺序排列的两行有限状态。")
    if (
        steps.ndim != 1
        or len(steps) < 2
        or not np.isfinite(steps).all()
        or np.any(steps <= 0)
    ):
        raise ValueError("需提供正且有限的上一段和全部未来采样间隔。")
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("数值上限无效。")
    for p in programs:
        _validate(p, 2 * d)
        if p["mode"] != "rate" or p["inputs"] != programs[0]["inputs"]:
            raise ValueError("联合递推需要输入顺序一致的变化率公式。")
    rows = []
    diag = dict(
        requested=len(steps) - 1,
        completed=0,
        reason=None,
        stopped_at=None,
        min_abs_denominator=None,
        near_singular=False,
        min_interval=float(min(steps)),
        max_abs_state=float(abs(initial).max()),
        limit=float(limit),
    )
    prev, current = initial
    for k in range(1, len(steps)):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if diag["max_abs_state"] > limit:
                    raise ArithmeticError("初始状态超出数值上限。")
                x = np.concatenate((current, (current - prev) / steps[k - 1]))
                if not np.isfinite(x).all():
                    raise ArithmeticError("变化率输入非有限。")
                rates = np.array([_rhs(p, x, diag) for p in programs])
                nxt = current + steps[k] * rates
                if not np.isfinite(nxt).all():
                    raise ArithmeticError("预测出现非有限状态。")
                diag["max_abs_state"] = max(
                    diag["max_abs_state"], float(abs(nxt).max())
                )
                if diag["max_abs_state"] > limit:
                    raise ArithmeticError("预测超出数值上限。")
        except ArithmeticError as exc:
            diag.update(stopped_at=k, reason=str(exc))
            break
        rows.append(nxt.tolist())
        prev, current = current, nxt
    diag["completed"] = len(rows)
    return dict(
        rows=rows,
        status="complete" if len(rows) == len(steps) - 1 else "stopped",
        diagnostics=diag,
    )
