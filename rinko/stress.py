"""Counterexamples for frozen joint update programs, with a separate rollback gate."""

from copy import deepcopy
import numpy as np

from .discovery_table import _fit
from .rollout import _term, predict

_FAILURES = (ArithmeticError, ValueError, np.linalg.LinAlgError)


def _walk(expr):
    yield expr
    for child in expr[1:]:
        if isinstance(child, list):
            yield from _walk(child)


def _suspects(programs):
    """Prefer true domain boundaries to nonsmooth terms, then try nonlinear ablation."""
    found = []
    for name, prog in programs.items():
        for i, term in enumerate(prog["terms"]):
            ops = {node[0] for node in _walk(term["expr"])}
            if ops <= {"input", "const"}:
                continue
            rank = (
                0
                if "div" in ops
                else 1
                if "sqrt" in ops
                else 2
                if "sqrt_pos" in ops
                else 3
            )
            found.append((rank, name, i, term.get("label", str(term["expr"]))))
    return sorted(found)


def _probes(programs, t, x):
    pair = x[-2:].copy()
    dt = float(t[-1] - t[-2])
    scale = np.maximum(x.std(0), np.maximum(abs(pair[-1]) * 0.1, 1e-10))
    eps = scale * 1e-6
    yield "reference", pair
    p = pair.copy()
    p[-1] += eps
    yield "perturb", p
    yield "shifted", pair + scale * 0.25
    yield "cross_zero", np.stack((-0.01 * scale, 0.01 * scale))
    yield "near_zero", np.stack((eps, eps * 1.0e-6))
    yield "zero", np.zeros_like(pair)
    # Seek the boundary in a term's own input coordinate, including lagged
    # slopes. A secant solves affine denominators exactly, e.g. 1/(v+1).
    vector = np.r_[pair[1], (pair[1] - pair[0]) / dt]
    seen = set()
    for program in programs.values():
        for term in program["terms"]:
            for node in _walk(term["expr"]):
                if node[0] not in ("div", "sqrt"):
                    continue
                bound = node[-1]
                for leaf in _walk(bound):
                    if leaf[0] != "input":
                        continue
                    i = leaf[1]
                    u = vector.copy()
                    try:
                        u[i] = 0.0
                        b = _term(bound, u, None)
                        u[i] = 1.0
                        m = _term(bound, u, None) - b
                        root = -b / m if m else 0.0
                    except _FAILURES:
                        root = 0.0
                    if not np.isfinite(root) or (i, root) in seen:
                        continue
                    seen.add((i, root))
                    for delta in [0.0, -1.0e-11, 1.0e-11]:
                        p = pair.copy()
                        if i < len(scale):
                            p[1, i] = root + delta
                        else:
                            j = i - len(scale)
                            p[0, j] = p[1, j] - dt * (root + delta)
                        if np.isfinite(p).all():
                            yield f"boundary[{i}]={root + delta:.16g}", p


def _stress(programs, names, tests, dt, h):
    ordered = [programs[k] for k in names]
    intervals = np.full(h + 1, dt)
    traces = []
    for label, pair in tests:
        result = predict(ordered, pair, intervals)
        d = result["diagnostics"]
        traces.append(
            dict(
                name=label,
                initial=pair.tolist(),
                status=result["status"],
                diagnostics=d,
                last=result["rows"][-1] if result["rows"] else None,
            )
        )
    if traces[0]["last"] is not None and traces[1]["last"] is not None:
        delta = np.linalg.norm(tests[0][1] - tests[1][1])
        if delta > 0:
            traces[1]["final_amplification"] = float(
                np.linalg.norm(np.subtract(traces[0]["last"], traces[1]["last"]))
                / delta
            )
    return traces


def _bad(traces):
    return sum(
        r["status"] != "complete" or r["diagnostics"]["near_singular"] for r in traces
    )


def _refit(programs, names, t, x, k):
    """Keep only the prior structure. Re-estimate every coefficient from prefix rows."""
    out = deepcopy(programs)
    dx = np.diff(x[:k], axis=0) / np.diff(t[:k])[:, None]
    feat = np.column_stack((x[1 : k - 1], dx[:-1]))
    for j, name in enumerate(names):
        p = out[name]
        a = np.empty((len(feat), len(p["terms"])))
        for i, term in enumerate(p["terms"]):
            a[:, i] = [_term(term["expr"], v, None) for v in feat]
        _, weights, bias = _fit(a, dx[1:, j], len(feat), list(range(a.shape[1])))
        if not np.isfinite(weights).all() or not np.isfinite(bias):
            raise ArithmeticError("前缀拟合不稳定。")
        p["bias"] = bias
        for term, w in zip(p["terms"], weights):
            term["weight"] = float(w)
    return out


def _grade(programs, names, t, x, k, stop, scale):
    run = predict(
        [programs[name] for name in names], x[k - 2 : k], np.diff(t[k - 2 : stop])
    )
    item = dict(status=run["status"], diagnostics=run["diagnostics"])
    if run["status"] == "complete":
        err = np.asarray(run["rows"]) - x[k:stop]
        item["rmse"] = dict(zip(names, np.sqrt(np.mean(err * err, axis=0)).tolist()))
        item["score"] = float(np.sqrt(np.mean((err / scale) ** 2)))
    return item


def _better(candidate, base):
    if "score" not in candidate:
        return False
    if "score" not in base:
        return True
    a, b = candidate["score"], base["score"]
    return a < 0.99 * b - 1.0e-10 or (
        candidate["stress_failures"] < base["stress_failures"] and a <= b + 1.0e-8
    )


def audit(programs, t, x, names, h):
    """Probe frozen formulas. Only one validation-selected candidate may be promoted."""
    names = list(names)
    x, t = np.asarray(x, float), np.asarray(t, float)
    n = len(t)
    if (
        x.shape != (n, len(names))
        or t.shape != (n,)
        or not names
        or set(programs) != set(names)
        or not np.isfinite(t).all()
        or not np.isfinite(x).all()
        or not np.all(np.diff(t) > 0)
    ):
        raise ValueError("稳定性检验需要完整的联合方程和严格递增的时间。")
    if n < 10:
        return dict(
            status="insufficient",
            candidate=None,
            tests=[],
            validation={},
            holdout={},
            diagnostics={},
            summary="不足 10 行，不能划分拟合、选择与回滚区间。",
        )
    h = h or n // 5
    if int(h) != h or h < 1:
        raise ValueError("预测步数必须为正整数。")
    h = int(h)
    k = n - 2 * (n // 5)
    end = n - n // 5
    scale = np.maximum(x[:k].std(0), np.maximum(abs(x[:k].mean(0)) * 1.0e-10, 1.0e-12))
    # Holdout is never used to design stress probes, generate variants or rank them.
    probes = list(_probes(programs, t[:k], x[:k]))
    dt = float(t[k - 1] - t[k - 2])
    bad = _suspects(programs)
    variants = {"original": programs, "refit": programs}
    removed = {}
    for _, name, i, label in bad[:6]:
        key = f"delete:{name}:{i}"
        variant = deepcopy(programs)
        variant[name]["terms"].pop(i)
        variants[key] = variant
        removed[key] = [dict(name=name, index=i, label=label)]
    if sum(rank < 2 for rank, *_ in bad) > 1:
        variant = deepcopy(programs)
        removed["remove_domains"] = []
        for rank, name, i, label in sorted(bad, key=lambda a: -a[2]):
            if rank < 2:
                variant[name]["terms"].pop(i)
                removed["remove_domains"].append(dict(name=name, index=i, label=label))
        variants["remove_domains"] = variant
    linear = deepcopy(programs)
    for p in linear.values():
        p["terms"] = [
            dict(label=p["inputs"][i], expr=["input", i], weight=0.0)
            for i in range(len(names))
        ]
    variants["linear"] = linear
    validation = {}
    valid = {}
    traces = {}
    for key, v in variants.items():
        try:
            p = v if key == "original" else _refit(v, names, t, x, k)
            row = _grade(p, names, t, x, k, end, scale)
            runs = _stress(p, names, probes, dt, h)
            row["stress_failures"] = _bad(runs)
            validation[key] = row
            valid[key] = p
            traces[key] = runs
        except _FAILURES as exc:
            validation[key] = dict(status="failed", reason=str(exc))
    ref = validation["refit"]
    eligible = [
        key
        for key, v in validation.items()
        if key not in ("original", "refit")
        and _better(v, ref)
        and v["stress_failures"] <= ref.get("stress_failures", len(probes))
    ]
    winner = (
        min(
            eligible,
            key=lambda key: (
                validation[key]["stress_failures"],
                validation[key]["score"],
            ),
        )
        if eligible
        else None
    )
    # Evaluate all fixed, predeclared comparisons. Never replace the winner with a
    # runner-up if it fails the suffix gate.
    holdout = {}
    for key, p in valid.items():
        item = _grade(p, names, t, x, end, n, scale)
        item["stress_failures"] = validation[key]["stress_failures"]
        holdout[key] = item
    candidate = None
    status = "unchanged"
    if winner:
        version = holdout[winner]
        if all(
            _better(version, holdout.get(key, {}))
            and version["stress_failures"]
            <= holdout.get(key, {}).get("stress_failures", len(probes))
            for key in ("original", "refit")
        ):
            candidate = valid[winner]
            status = "adopted"
        else:
            status = "rolled_back"

    def score_text(key):
        row = holdout.get(key, {})
        return f"{row['score']:.6g}" if "score" in row else "未能完成"

    original = traces.get("original", [])
    if not original:
        raise ValueError("历史公式无法执行，不能据此比较稳定性。")
    failures = _bad(original)
    message = {
        "unchanged": "没有通过中段筛选的改动，保留原式。",
        "adopted": "候选通过末段复核，返回独立修正版。",
        "rolled_back": "候选未通过末段复核，回滚至原式。",
    }[status]
    comparison = (
        f"末段连续推演 {n - end} 步，归一化均方根误差为原式 {score_text('original')}、"
        f"原结构重估 {score_text('refit')}、线性替代 {score_text('linear')}。"
    )
    if winner:
        if winner in removed:
            dropped = "、".join(
                f"{item['name']} 的 {item['label']}" for item in removed[winner]
            )
            comparison += f"删除 {dropped} 后重拟合，末段误差 {score_text(winner)}。"
        comparison += (
            f"候选在相同压力测试中出现 {validation[winner]['stress_failures']} 组异常。"
        )
    return dict(
        status=status,
        candidate=candidate,
        tests=original,
        selected_tests=traces.get(winner, []),
        validation=validation,
        holdout=holdout,
        selected=winner,
        removed=removed,
        diagnostics=dict(
            suspects=len(bad),
            split=[k, end - k, n - end],
            horizon=h,
            interval=dt,
            tested_variants=len(variants),
            stress_failures=failures,
            caveat="合成初态只检查数值行为。历史结构曾接触旧样本，末段仅隔离本次修改选择，不能替代未来盲测。",
        ),
        summary=f"原式从 {len(original)} 组初态分别推演 {h} 步，{failures} 组出现数值中断或分母接近零。"
        + comparison
        + message,
    )
