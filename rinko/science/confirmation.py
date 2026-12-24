"""Predictive evidence on labels that neither search nor model selection can read."""

from dataclasses import replace
import numpy as np

from .ast_dsl import BinaryOp, Const, Var, eval_expr, expr_to_str, description_length
from .units import DIMLESS


def partition(x, y, sampling):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.ndim == 1:
        x = x[:, None]
    if sampling not in ("iid", "ordered"):
        raise ValueError("sampling 必须是 iid 或 ordered")
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or not len(y)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("需要有限且行数一致的输入和一列响应。")
    unique, groups = np.unique(x, axis=0, return_inverse=True)
    groups = groups.reshape(-1)
    if sampling == "ordered":
        split = len(x) - len(x) // 3
        fit = np.arange(split)
        test = np.arange(split, len(x))
        return x, y, fit, test
    # Repeated inputs must not occur on both sides of the split. Aggregate
    # replicas for the test statistic, giving each design point one vote.
    random = np.random.default_rng(285702)
    order = random.permutation(len(unique))
    cut = len(order) // 3
    test = np.flatnonzero(np.isin(groups, order[:cut]))
    fit = np.flatnonzero(~np.isin(groups, order[:cut]))
    return x, y, fit, test


def select(result, x, y, specs, dim):
    """A training-only linear challenger for weak dimensionless signals."""
    if (
        dim != DIMLESS
        or any(s.dim != DIMLESS for s in specs)
        or len(x) < max(12, 4 * (x.shape[1] + 1))
        or result.status == "MISSING_CONSTANT"
    ):
        return result
    a = np.column_stack((np.ones(len(x)), x))
    w = np.linalg.lstsq(a, y, rcond=1.0e-10)[0]
    pred = a @ w
    mse = float(np.mean((pred - y) ** 2))
    var = float(y.var())
    if var <= 0 or mse >= 0.97 * var or mse >= 0.95 * result.mse:
        return result
    expr = Const(float(w[0]))
    for j, weight in enumerate(w[1:]):
        expr = BinaryOp(
            "add", expr, BinaryOp("mul", Const(float(weight)), Var(j, specs[j].name))
        )
    dl = description_length(expr, n_samples=len(y))
    text = expr_to_str(expr, [s.name for s in specs])
    # A backup predictor by itself carries no MDL evidence for library promotion.
    return replace(
        result,
        method="linear-challenger",
        formula=text,
        sympy_expr=text,
        ast_expr=expr,
        dimless_ast=None,
        r2=1 - mse / var,
        mse=mse,
        dl=dl,
        delta_mdl_bits=0.0,
        mdl_score=float(0.5 * len(x) * np.log(max(mse, 1.0e-12)) + dl * np.log(2)),
    )


def evaluate(result, x, y, fit, test, sampling):
    candidate = result.ast_expr is not None
    info = dict(
        executed=True,
        candidate=candidate,
        validated=False,
        persisted=False,
        admitted=False,
        sampling=sampling,
        search_status=result.status,
        train_rows=len(fit),
        test_rows=len(test),
        p_value=None,
        holdout_skill=None,
        alpha=0.01,
        minimum_skill=0.02,
        scope="独立留出的预测证据，不推断因果、结构唯一性或跨域有效性",
    )

    def decide(reason, valid=False):
        info.update(reason=reason, validated=bool(valid))
        status = (
            "DISCOVERED" if valid else "INCONCLUSIVE" if candidate else result.status
        )
        return replace(result, status=status, evidence=info)

    if not candidate:
        return decide("未得到可计算的候选。")
    u, v = x[test], y[test]
    if sampling == "iid":
        u, idx = np.unique(u, axis=0, return_inverse=True)
        v = np.bincount(idx.reshape(-1), weights=v) / np.bincount(idx.reshape(-1))
    n = len(v)
    info["test_units"] = n
    if n < 8 or len(fit) < 12 or (sampling == "ordered" and n < 24):
        return decide("独立检验点不足，保留候选，需补测后再核验。")
    with np.errstate(all="ignore"):
        p = np.asarray(eval_expr(result.ast_expr, u), float)
    if p.shape != v.shape or not np.isfinite(p).all():
        return decide("候选在留出域存在未定义的预测。")
    loss = float(np.mean((v - p) ** 2))
    ref = float(np.mean((v - y[fit].mean()) ** 2))
    info.update(
        holdout_mse=loss,
        baseline_mse=ref,
        holdout_skill=1 - loss / ref if ref else None,
    )
    if not ref or not np.ptp(v) or not np.ptp(p):
        return decide("留出响应或候选为常数，缺少可区分的输入效应。")
    # Conditional on the frozen predictor, permuting labels calibrates the
    # entire training search. No alternative gets to inspect the holdout.
    rng = np.random.default_rng(92771)
    count = 0
    draws = 499
    if sampling == "ordered":
        block = max(3, int(np.sqrt(n)))
        m = n // block
        tail = v[: m * block].reshape(m, block)
        p = p[: m * block]
        v = tail.ravel()
        info["block_rows"] = block
        if m < 5:
            return decide("可交换的时间块不足，不能确认。")
    pred = p - p.mean()
    target = v - v.mean()
    observed = float(pred @ target)
    for _ in range(draws):
        other = (
            rng.permutation(target)
            if sampling == "iid"
            else rng.permutation(target.reshape(m, block)).ravel()
        )
        count += float(pred @ other) >= observed
    prob = (count + 1) / (draws + 1)
    info.update(p_value=prob, permutations=draws)
    if info["holdout_skill"] < info["minimum_skill"] or prob > info["alpha"]:
        return decide("相对训练均值的留出增益或置换证据不足，暂不采纳。")
    return decide("冻结候选通过独立留出与置换对照。", True)
