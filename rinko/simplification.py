"""Compare fixed-support physical refits using only a chronological prefix."""

from collections import Counter
from copy import deepcopy
from time import perf_counter
import numpy as np
from . import canonical as ca
from . import shared_dynamics as sd


def _fit(A, b):
    col = np.linalg.norm(A, axis=0)
    if np.any(col == 0) or len(A) <= len(col) or np.linalg.cond(A / col) > 1e7:
        raise ValueError("基底列不可辨识")
    return np.linalg.lstsq(A / col, b, rcond=None)[0] / col


def _design(t, x, keys, order):
    if order == 1 and np.allclose(np.diff(t), np.median(np.diff(t)), rtol=1e-6, atol=0):
        # Integrate a local interpolant over its central cell. No future rows.
        r = np.arange(-3, 5)
        weights = np.linalg.solve(
            np.vander(r, 8, increasing=True).T, 1 / np.arange(1, 9)
        )
        i = np.linspace(3, len(t) - 5, min(len(t) - 7, 2048), dtype=int)
        A = np.einsum("j,ijk->ik", weights, ca.features(keys, x)[i[:, None] + r])
        return A, (x[i + 1] - x[i]) / (t[i + 1] - t[i])[:, None]
    p, v, a = sd._derivatives(t, x)
    return ca.features(keys, np.column_stack((p, v))), v if order == 1 else a


def _dimension(key, j, units, order):
    op, seq = key
    dim = Counter([units[j]])
    dim[None] -= order
    if op == "product":
        for i in seq:
            dim[units[i % len(units)]] -= 1
            dim[None] += int(i >= len(units))
    dim.pop("1", None)
    return dim


def _constrain(A, Y, w, keys, order, units, log):
    """Test one joint proportionality structure, without rounding coefficients."""
    active = [tuple(map(int, p)) for p in np.argwhere(w)]
    if not 2 <= len(active) <= 48:
        return None
    blocks = []
    for rows in (slice(None, 4 * len(A) // 5), slice(len(A) // 5, None)):
        alt = np.zeros_like(w)
        for j in range(w.shape[1]):
            keep = w[:, j] != 0
            if keep.any():
                alt[keep, j] = _fit(A[rows][:, keep], Y[rows, j])
        blocks.append(alt)
    links = {}
    for i, p in enumerate(active):
        for q in active[:i]:
            if q in links:
                continue
            ratio = min(
                (s * r for r in (1, 2, 0.5, 3, 1 / 3) for s in (1, -1)),
                key=lambda a: abs(w[p] - a * w[q]),
            )
            if abs(w[p] - ratio * w[q]) > 0.005 * abs(w[p]):
                continue
            reason = "候选"
            if units and _dimension(keys[p[0]], p[1], units, order) != _dimension(
                keys[q[0]], q[1], units, order
            ):
                reason = "量纲冲突"
            elif any(
                abs(v[k] - w[k]) > 0.02 * abs(w[k]) for v in blocks for k in (p, q)
            ):
                reason = "分块不稳"
            log.append(
                dict(dependent=list(p), base=list(q), ratio=ratio, status=reason)
            )
            if reason == "候选":
                links[p] = (q, ratio)
                break
    if not links:
        return None
    roots = [p for p in active if p not in links]
    matrix = np.zeros((Y.shape[1], len(A), len(roots)))
    norms = np.maximum(np.linalg.norm(Y, axis=0), 1e-15)
    for p in active:
        q, r = links.get(p, (p, 1))
        matrix[p[1], :, roots.index(q)] += A[:, p[0]] * r / norms[p[1]]
    params = _fit(matrix.reshape(-1, len(roots)), (Y / norms).T.ravel())
    result = np.zeros_like(w)
    for p in active:
        q, r = links.get(p, (p, 1))
        result[p] = params[roots.index(q)] * r
    return result, len(links)


def _materialize(base, keys, w):
    """Keep the existing executor. Convert physical rates to its internal clock."""
    # Prune only exact zero rows after refitting. Keep index maps in audit.
    used = np.any(w != 0, axis=1)
    keys = [key for key, keep in zip(keys, used) if keep]
    w = w[used]
    m = deepcopy(base)
    d = len(m["names"])
    tau = m["time_unit"]
    m.update(location=[0.0] * d, scale=[1.0] * d)
    if m["kind"] != "weak":
        m["kind"] = "compact"
    m["basis"] = [
        list(seq) if op == "product" else [int(np.argmax(seq))] for op, seq in keys
    ]
    if m["kind"] == "weak":
        m["operators"] = [op for op, _ in keys]
    rate = np.array(
        [
            row
            * tau
            ** (
                m["order"] - sum(i >= d for i in seq) if op == "product" else m["order"]
            )
            for (op, seq), row in zip(keys, w)
        ]
    )
    i = max(
        range(len(rate)),
        key=lambda k: (
            ca.label(keys[k], m["names"]) != "",
            np.count_nonzero(rate[k]),
            np.linalg.norm(rate[k]),
        ),
    )
    coeff = np.zeros(len(rate))
    coeff[i] = 1
    m["object"] = dict(
        coefficients=coeff.tolist(),
        loadings=rate[i].tolist(),
        supported=False,
        interpretation="重拟合后的计算项，未证明物理因果。",
    )
    rate[i] = 0
    m["remainder"] = rate.tolist()
    sd._describe(m)
    return m


def _scores(m, t, x, starts, scale):
    scores = []
    for i in starts:
        out = sd.simulate(m, x[i - 2 : i], np.diff(t[i - 2 :]))
        if out["status"] != "complete":
            return None
        scores.append(
            float(np.sqrt(np.mean(((np.array(out["rows"]) - x[i:]) / scale) ** 2)))
        )
    return scores if np.isfinite(scores).all() else None


def _proposals(A, Y, w):
    from .science.physics import _stlsq

    candidates = {}
    scores = {}
    for fraction in (0, 0.00001, 0.0001, 0.001, 0.005, 0.02, 0.06, 0.15, 0.3):
        result = np.zeros_like(w)
        for j, b in enumerate(Y.T):
            active = np.flatnonzero(w[:, j])
            if not len(active):
                continue
            if fraction:
                mask = _stlsq(A[:, active], b, fraction * np.linalg.norm(b)) != 0
                active = active[mask]
            if len(active):
                result[active, j] = _fit(A[:, active], b)
        if not np.any(result):
            continue
        n = len(Y)
        loss = np.mean((A @ result - Y) ** 2, axis=0)
        key = (result != 0).tobytes()
        candidates[key] = result
        scores[key] = float(
            n * np.log(loss + 1e-30).sum() + np.count_nonzero(result) * np.log(n)
        )
    return [(scores[k], candidates[k]) for k in sorted(scores, key=scores.get)]


def _review(model, anchor, t, x, cut, units, audit):
    keys, old = ca.signature(anchor)
    if cut < 32 or len(keys) > 36 or x.shape[1] > 5 or not keys:
        audit["decision"] = "保留原式，数据量或搜索预算不足。"
        return model
    if anchor["kind"] == "modal":
        audit["decision"] = "保留共享投影，已在生成时进行删除投影后的重拟合对照。"
        return model
    A, Y = _design(t[:cut], x[:cut], keys, anchor["order"])
    scale = np.maximum(x[:cut].std(0), 1e-10)
    starts = [cut + i * (len(t) - cut) // 3 for i in range(3)]
    ref = _scores(anchor, t, x, starts, scale)
    audit.update(
        origins=starts,
        reference_errors=ref,
        features=[ca.label(k, model["names"]) for k in keys],
        prefix=ca.describe(anchor),
    )
    if not ref:
        return model
    viable = []
    proposed = _proposals(A, Y, old)
    audit["bic_path"] = [
        dict(bic=b, terms=int(np.count_nonzero(w))) for b, w in proposed
    ]
    for bic, w in proposed[:5]:
        variants = [(w, 0)]
        log = []
        try:
            link = _constrain(A, Y, w, keys, anchor["order"], units, log)
            if link:
                variants.append(link)
        except ValueError as exc:
            log.append(dict(status=str(exc)))
        for weights, ties in variants:
            m = _materialize(anchor, keys, weights)
            description = ca.describe(m, ties)
            scores = _scores(m, t, x, starts, scale)
            eq = ca.equivalence(m, t, x)
            # A constraint must also compete against the same support with
            # independent coefficients, including when that support is dense.
            if not ties:
                untied = scores
            accepted = bool(
                (
                    not ties
                    or (
                        untied
                        and scores
                        and all(a <= 1.01 * b + 1e-9 for a, b in zip(scores, untied))
                    )
                )
                and scores
                and eq["passed"]
                and description["cost"]
                < min(audit["prefix"]["cost"], audit["before"]["cost"])
                and all(a <= b * 1.01 + 1e-9 for a, b in zip(scores, ref))
            )
            row = dict(
                bic_without_ties=bic,
                errors=scores,
                description=description,
                ties=ties,
                constraints=log if ties else [],
                proposed_constraints=log if not ties else [],
                equivalence=eq,
                eligible=accepted,
                removed=np.argwhere((old != 0) & (weights == 0)).tolist(),
            )
            audit["trials"].append(row)
            if accepted:
                viable.append(
                    dict(
                        rmse=float(np.sqrt(np.mean(np.square(scores)))),
                        complexity=description,
                        index=len(audit["trials"]) - 1,
                        model=m,
                    )
                )
    if not viable:
        audit["decision"] = "保留原式，未找到同时降低成本并通过三起点回测的简化式。"
        return model
    pick = ca.prefer(viable)
    m = pick["model"]
    row = audit["trials"][pick["index"]]
    audit.update(
        original=model,
        selected=pick["index"],
        after=row["description"],
        equivalence=row["equivalence"],
        decision=f"采用前缀重拟合，绑定 {row['ties']} 个参数。每个起点的归一化误差增幅不超过 1% 加 1e-9。",
    )
    m["diagnostics"] = deepcopy(model["diagnostics"])
    m["diagnostics"].update(
        fitted_rows=cut,
        validation_rmse=row["errors"][0],
        muted_validation_rmse=None,
        scope="搜索与原分支诊断见原式，重拟合证据见 audit",
        limits={
            "representation": "原坐标固定支持重拟合",
            "coefficient_relative_change": None,
            "half_integration_step_delta": None,
            "blocks": 0,
            "suggestions": ["用独立新初态复核。"],
        },
    )
    m["summary"] = "原坐标重拟合，验证限于同轨迹，需独立新初态复核。"
    return m


def review(model, anchor, t, x, cut, units=None):
    if units is not None and (
        len(units) != x.shape[1] or not all(isinstance(u, str) and u for u in units)
    ):
        raise ValueError("需为每个变量给出量纲标识，1 表示无量纲。")
    start = perf_counter()
    before = ca.describe(model)
    audit = dict(
        before=before,
        after=before,
        before_equivalence=ca.equivalence(model, t, x),
        trials=[],
        decision="保留原式，验证不足。",
        dimensions=list(units) if units else "未提供量纲，比例只作数值假设。",
        scope="同轨迹前缀拟合、多起点重叠内部验证，非独立外推。",
    )
    audit["equivalence"] = audit["before_equivalence"]
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            result = _review(model, anchor, t, x, cut, units, audit)
    except (FloatingPointError, ValueError, np.linalg.LinAlgError) as exc:
        audit["decision"] = f"保留原式，未通过重拟合检查。{exc}"
        result = model
    audit["milliseconds"] = 1000 * (perf_counter() - start)
    result["audit"] = audit
    return result


def rollback(model):
    """Restore the exact executable, without fitting or altering the submitted record."""
    return deepcopy(model.get("audit", {}).get("original", model))


def _resolution(model, t, x, starts, scale):
    """Measured RK4 discretization ambiguity, not a statistical confidence interval."""
    values = []
    for start in starts:
        steps = np.diff(t[start - 2 :])
        initial = x[start - 2 : start]
        raw = sd.simulate(model, initial, steps)
        half = sd.simulate(
            model, initial, np.r_[steps[0], np.repeat(steps[1:] * 0.5, 2)]
        )
        if raw["status"] != "complete" or half["status"] != "complete":
            return None
        delta = np.asarray(half["rows"])[1::2] - raw["rows"]
        values.append(float(np.sqrt(np.mean((delta / scale) ** 2))))
    return values if np.isfinite(values).all() else None


def compare_orders(model, anchor, t, x, cut, units, valid):
    """Don't eliminate a state dimension before the competing refit is tested."""
    result = review(model, anchor, t, x, cut, units)
    audit = result["audit"]
    others = [r for r in valid if r["spec"][0] != anchor["order"]]
    if (
        not others
        or anchor["kind"] in ("weak", "modal")
        or "origins" not in audit
        or not audit["reference_errors"]
    ):
        return result
    probe = audit["order_check"] = dict(decision="保留当前阶数")
    try:
        row = ca.prefer(others)
        alt = sd._candidate(
            t[:cut], x[:cut], anchor["names"], row["spec"], row.get("added", [])
        )
        probe["prefix"] = ca.describe(alt)
        if len(alt["basis"]) > 36:
            probe["decision"] = "超出重拟合预算"
            return result
        # Refit each family on the same prefix. Compare only prefix-frozen rates.
        alternative = dict(before=probe["prefix"], trials=[], decision="未压缩")
        temp = dict(alt, diagnostics={})
        fitted = _review(temp, alt, t, x, cut, units, alternative)
        probe.update(
            trials=alternative["trials"],
            features=alternative.get("features", []),
            refit=alternative["decision"],
        )
        if "selected" not in alternative:
            return result
        incumbent = result if "selected" in audit else anchor
        starts = audit["origins"]
        scale = np.maximum(x[:cut].std(0), 1e-10)
        left = _scores(incumbent, t, x, starts, scale)
        right = _scores(fitted, t, x, starts, scale)
        coarse = _resolution(incumbent, t, x, starts, scale)
        fine = _resolution(fitted, t, x, starts, scale)
        probe.update(
            previous_errors=left,
            errors=right,
            previous_step_delta=coarse,
            step_delta=fine,
            index=alternative["selected"],
        )
        if not all((left, right, coarse, fine)):
            return result
        # Require agreement within measured solver resolution at every origin.
        # Never admit a large error just because the integrator is unstable.
        if alternative["after"]["cost"] >= min(
            audit["after"]["cost"], audit["prefix"]["cost"]
        ):
            return result
        if not all(
            y <= 1.01 * z + min(a + b, 1e-6)
            for y, z, a, b in zip(right, left, coarse, fine)
        ):
            return result
        probe["decision"] = "跨阶数重拟合更简洁，各起点误差处于积分分辨范围内。"
        audit["original"] = {k: v for k, v in model.items() if k != "audit"}
        audit["previous_selection"] = audit.get("selected")
        audit["selected"] = len(audit["trials"])
        chosen = dict(probe["trials"][probe["index"]], features=probe["features"])
        audit["trials"].append(chosen)
        audit.update(
            after=alternative["after"],
            equivalence=alternative["equivalence"],
            decision=probe["decision"]
            + f"采用 {fitted['order']} 阶模型，绑定 {chosen['ties']} 个参数。",
        )
        fitted["diagnostics"] = {**model["diagnostics"], **fitted["diagnostics"]}
        fitted["audit"] = audit
        return fitted
    except (FloatingPointError, ValueError, np.linalg.LinAlgError) as exc:
        probe["decision"] = f"跨阶数复核中止。{exc}"
        return result
