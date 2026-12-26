"""Sparse, shared proportionality proposals on a fixed support.

Only rows supplied by the caller are used. Both disjoint windows participate
in model selection. An outer evaluation is still needed before deployment.
"""

from fractions import Fraction
from math import isqrt

import numpy as np
from .math_options import enabled

_RATIOS = (1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0, -3.0, 1 / 3, -1 / 3)


def _reconstruct(a, b, height):
    """Bound both integers by reconstructing whichever quotient is smaller."""
    if not a or not b:
        return None
    swap = abs(a) > abs(b)
    value = float(b / a if swap else a / b)
    rational = Fraction(value).limit_denominator(height)
    if not rational:
        return None
    return 1 / rational if swap else rational


def _description(fraction):
    # Signed numerator and positive denominator, encoded independently.
    return 1 + sum(
        2 * abs(v).bit_length() - 1 for v in (fraction.numerator, fraction.denominator)
    )


def _block(A, Y, support):
    """Solve the unconstrained problem and retain inverse curvature on its support."""
    n = len(A)
    cols = np.linalg.norm(A, axis=0)
    outputs = np.linalg.norm(Y, axis=0)
    k = len(support)
    beta = np.zeros(k)
    cov = np.zeros((k, k))
    scale = np.zeros(k)
    data = {}
    for j in sorted({p[1] for p in support}):
        idx = np.array([i for i, p in enumerate(support) if p[1] == j])
        features = [support[i][0] for i in idx]
        scale_x = cols[features]
        if n <= len(idx) or np.any(scale_x == 0) or not outputs[j]:
            raise ValueError("分窗不可辨识")
        X = A[:, features] / scale_x
        y = Y[:, j] / outputs[j]
        u, s, vh = np.linalg.svd(X, full_matrices=False)
        if s[-1] * 1e7 <= s[0]:
            raise ValueError("分窗不可辨识")
        # beta is in original units. Preconditioning must not redefine a ratio.
        scale[idx] = outputs[j] / scale_x
        beta[idx] = scale[idx] * (vh.T @ ((u.T @ y) / s))
        cov[np.ix_(idx, idx)] = (vh.T / (s * s)) @ vh
        data[j] = (idx, X, y)
    if not np.isfinite(beta).all():
        raise ValueError("系数非有限")
    return beta, scale, cov, data


def _refit(block, links):
    """Exact equality-constrained least squares by projection in the fit metric."""
    beta, scale, cov, _ = block
    C = np.zeros((len(links), len(beta)))
    for row, (i, j, ratio) in zip(C, links):
        row[i] = 1.0
        row[j] = -ratio
    S = C * scale
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    h = cov @ S.T
    matrix = S @ h
    if np.linalg.cond(matrix) > 1e10:
        raise ValueError("联合约束不可辨识")
    result = beta - scale * (h @ np.linalg.solve(matrix, S @ (beta / scale)))
    for i, j, ratio in links:
        result[i] = ratio * result[j]
    if not np.isfinite(result).all():
        raise ValueError("约束重拟合非有限")
    return result


def _contrast(blocks, links, targets):
    """Compare affected outputs separately so one noisy channel cannot hide a bad tie."""
    fits = [_refit(b, links) for b in blocks]
    evidence = []
    for train, test in ((0, 0), (1, 2), (2, 1)):
        free = blocks[train][0]
        constrained = fits[train]
        _, scale, _, data = blocks[test]
        for j in sorted(targets):
            idx, X, y = data[j]
            before = float(np.linalg.norm(X @ (free[idx] / scale[idx]) - y))
            after = float(np.linalg.norm(X @ (constrained[idx] / scale[idx]) - y))
            if not np.isfinite([before, after]).all():
                raise ValueError("对照误差非有限")
            evidence.append(
                dict(train=train, test=test, output=j, free=before, tied=after)
            )
            # Within-fit changes are compared with the per-parameter noise scale.
            # Disjoint windows use a separate prediction-drift guard.
            tol = np.log(len(y)) / len(y) if train == test else 0.05
            if after > before * np.sqrt(1 + tol) + 1e-11:
                return None, evidence
    return fits[0], evidence


def _precision(block, i, j, r):
    """Relative contrast uncertainty in physical units under a local LS noise model.

    Sum marginal errors across channels to avoid assuming independent sensors.
    The 95% normal half-width is a screening diagnostic after selection.
    """
    beta, scale, cov, data = block
    c = np.zeros(len(beta))
    c[i] = 1.0
    c[j] = -r
    radius = 0.0
    for idx, X, y in data.values():
        if not c[idx].any():
            continue
        sigma = np.linalg.norm(y - X @ (beta[idx] / scale[idx])) / np.sqrt(
            len(y) - len(idx)
        )
        v = scale[idx] * c[idx]
        radius += sigma * np.sqrt(max(0.0, float(v @ cov[np.ix_(idx, idx)] @ v)))
    return float((abs(c @ beta) + 1.96 * radius) / abs(beta[i]))


def propose(A, Y, w, dimensions, log):
    """Return (refitted matrix, tie count) or None. Coefficients must be in A's units."""
    if not enabled("constraints"):
        return None
    A, Y, w = (np.asarray(item, float) for item in (A, Y, w))
    if (
        A.ndim != 2
        or Y.ndim != 2
        or w.shape != (A.shape[1], Y.shape[1])
        or len(A) != len(Y)
    ):
        raise ValueError("样本、输出与系数形状不匹配")
    if dimensions is not None and (
        len(dimensions) != len(w) or any(len(row) != w.shape[1] for row in dimensions)
    ):
        raise ValueError("量纲标识必须逐系数提供")
    if not all(np.isfinite(v).all() for v in (A, Y, w)):
        raise ValueError("约束输入须为有限数值")
    active = [tuple(map(int, p)) for p in np.argwhere(w)]
    if not 2 <= len(active) <= 48:
        return None
    mid = len(A) // 2
    # Adjacent derivative stencils may share samples. Leave a small guard band.
    gap = min(4, mid // 8)
    slices = (slice(None), slice(None, mid - gap), slice(mid + gap, None))
    evolve = enabled("evolution")
    # O(height²) possible coprime pairs. Restrict model resolution by sample
    # count, independently of the decimal precision of a fitted coefficient.
    height = min(128, isqrt(len(A)))
    pairs = []
    for i, p in enumerate(active):
        for j, q in enumerate(active[:i]):
            if evolve:
                fraction = _reconstruct(w[p], w[q], height)
                if fraction is None:
                    continue
                ratio = float(fraction)
            else:
                ratio = min(_RATIOS, key=lambda r: abs(w[p] - r * w[q]))
                fraction = Fraction(ratio).limit_denominator(3)
            if abs(w[p] - ratio * w[q]) > 0.005 * abs(w[p]):
                continue
            record = dict(dependent=list(p), base=list(q), ratio=ratio, status="未采用")
            record.update(
                source="rational_reconstruction" if evolve else "fixed_table",
                numerator=fraction.numerator,
                denominator=fraction.denominator,
                description_bits=_description(fraction),
                height_limit=height if evolve else 3,
            )
            if dimensions is not None:
                u, v = dimensions[p[0]][p[1]], dimensions[q[0]][q[1]]
                if u is None or v is None or u != v:
                    record["status"] = "量纲冲突"
                    log.append(record)
                    continue
            pairs.append((i, j, ratio, record))
    if not pairs:
        return None
    if mid - gap < 4:
        log.append(dict(status="独立分窗样本不足"))
        return None
    try:
        blocks = [_block(A[s], Y[s], active) for s in slices]
    except (ValueError, np.linalg.LinAlgError) as exc:
        log.append(dict(status=str(exc)))
        return None
    links = []
    dependent = set()
    accepted = []
    for i, j, r, row in pairs:
        if i in dependent or j in dependent:
            continue
        log.append(row)
        # Check against the input proposal as well as both independent fits.
        if any(
            abs(b[0][k] - w[active[k]]) > 0.02 * abs(w[active[k]])
            for b in blocks
            for k in (i, j)
        ):
            row["status"] = "分窗不稳"
            continue
        if evolve:
            # Refuse a ratio selected by pooling incompatible regimes. The two
            # windows reconstruct independently, before the restricted refit.
            local = [_reconstruct(b[0][i], b[0][j], height) for b in blocks[1:]]
            row["window_fractions"] = [str(f) if f else None for f in local]
            if any(f != Fraction(row["numerator"], row["denominator"]) for f in local):
                row["status"] = "分窗比例不一致"
                continue
            row["relative_upper"] = _precision(blocks[0], i, j, r)
            if row["relative_upper"] > 0.005:
                row["status"] = "精度不足以支持比例约束"
                continue
        trial = links + [(i, j, r)]
        targets = {active[k][1] for a, b, _ in trial for k in (a, b)}
        try:
            result, errors = _contrast(blocks, trial, targets)
        except (ValueError, np.linalg.LinAlgError) as exc:
            row["status"] = str(exc)
            continue
        row["comparison"] = errors
        if result is None:
            row["status"] = "约束偏差过大"
            continue
        if np.any(result == 0):
            row["status"] = "约束改变支持集"
            continue
        row["status"] = "候选"
        links = trial
        dependent.add(i)
        accepted = result
    if not links:
        return None
    out = np.zeros_like(w)
    for p, value in zip(active, accepted):
        out[p] = value
    return out, len(links)
