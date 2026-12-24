"""Finite-time evidence for an executable flow, with no access to future labels.

Benettin-style paired trajectories in model coordinates. The reported rate is
per unit of the observation clock, not per sample or internal integration step.
The convergence and stationarity gates are diagnostics, not statistical tests.
"""

import math
from time import perf_counter
import numpy as np
from .shared_dynamics import _compile


def _advance(rate, y, h):
    a = rate(y)
    b = rate(y + 0.5 * h * a)
    c = rate(y + 0.5 * h * b)
    e = rate(y + h * c)
    y = y + h * (a + 2 * b + 2 * c + e) / 6
    if not np.isfinite(y).all() or abs(y).max() > 1e7:
        raise FloatingPointError("积分状态越界")
    return y


def _start(rate, model, z, elapsed, h):
    cur = z[-1]
    if model["order"] == 1:
        return cur
    pieces = max(1, math.ceil(elapsed / h - 1e-10))
    if pieces > 32:
        raise ValueError("末两行时间跨度过大，无法在预算内估计速度")
    v = (cur - z[-2]) / elapsed
    for _ in range(10):
        y = np.concatenate((cur, v))
        back = y
        for _ in range(pieces):
            back = _advance(rate, back, -elapsed / pieces)
        residual = back[: len(cur)] - z[-2]
        if abs(residual).max() < 1e-7:
            return y
        v = v + residual / elapsed
    raise ValueError("末端速度反演未收敛")


def _orbit(rate, y, d, h, unit, steps, subdivisions):
    # Match the physical renormalization interval and sampling times at both
    # resolutions. Use a reproducible generic direction, not a selected axis.
    direction = np.random.default_rng(173).normal(size=len(y))
    epsilon = 1e-7 * max(1.0, float(np.linalg.norm(y)))
    companion = y + epsilon * direction / np.linalg.norm(direction)
    burn = steps // 4
    trajectory = np.empty((steps - burn, d))
    stretches = []
    for i in range(steps):
        for _ in range(subdivisions):
            y = _advance(rate, y, h / subdivisions)
            companion = _advance(rate, companion, h / subdivisions)
        if i >= burn:
            trajectory[i - burn] = y[:d]
        if (i + 1) % 4 == 0:
            diff = companion - y
            r = float(np.linalg.norm(diff))
            if r <= 1e-14 or not np.isfinite(r):
                raise FloatingPointError("扰动低于数值分辨率或出现非有限值")
            if i >= burn:
                stretches.append(math.log(r / epsilon))
            companion = y + diff * (epsilon / r)
    span = (steps - burn) * h * unit
    rates = np.mean(np.reshape(stretches, (6, -1)), axis=1) / (4 * h * unit)
    value = float(rates.mean())
    drift = float(abs(rates[:3].mean() - rates[3:].mean()))
    scatter = float(rates.std(ddof=1) / np.sqrt(len(rates)))
    return trajectory, dict(
        estimate=value,
        block_rates=rates.tolist(),
        half_drift=drift,
        block_se=scatter,
        elapsed=span,
        perturbation=epsilon,
        converged=drift <= max(4 / span, 0.5 * abs(value)),
        positive=value > max(4 / span, 2 * scatter),
    )


def _stats(rows):
    x = rows - rows.mean(0)
    energy = np.sum(x * x, axis=0)
    lag = np.divide(
        np.sum(x[1:] * x[:-1], axis=0),
        energy,
        out=np.zeros_like(energy),
        where=energy > 0,
    )
    return dict(
        mean=rows.mean(0).tolist(),
        std=rows.std(0).tolist(),
        q05_q50_q95=np.quantile(rows, [0.05, 0.5, 0.95], axis=0).tolist(),
        lag1=[float(a) if e > 0 else None for a, e in zip(lag, energy)],
        covariance=(x.T @ x / len(x)).tolist(),
    )


def _gap(p, q, scale):
    # RMS distance of marginal quantiles in observed standard deviations.
    levels = np.linspace(0.05, 0.95, 19)
    return float(
        np.sqrt(
            np.mean(
                (
                    (np.quantile(p, levels, axis=0) - np.quantile(q, levels, axis=0))
                    / scale
                )
                ** 2
            )
        )
    )


def _analyze(model, t, x, report):
    t, x = np.asarray(t, float), np.asarray(x, float)
    d = len(model["names"])
    unit = float(model["time_unit"])
    loc = np.asarray(model["location"])
    scale = np.asarray(model["scale"])
    if (
        t.ndim != 1
        or x.shape != (len(t), d)
        or len(t) < 24
        or not np.isfinite(t).all()
        or not np.isfinite(x).all()
        or np.any(np.diff(t) <= 0)
        or not np.isfinite(unit)
        or unit <= 0
        or not np.all(scale > 0)
    ):
        raise ValueError("需至少 24 行有限、时间递增且与模型通道一致的观测")
    dt = float(np.median(np.diff(t)))
    h = min(dt / unit, float(model.get("sample_interval", 1.0)))
    if not np.isfinite(h) or h <= 0:
        raise ValueError("无效的积分步长")
    # 32 = 4 burn-in divisions, 6 equal batches and 4 steps per reset.
    limit = 2048 if d <= 4 and len(model["basis"]) <= 40 else 1024
    steps = min(limit, max(384, 8 * len(t))) // 32 * 32
    budget = report["budget"]
    budget.update(
        steps=steps,
        burn_in=steps // 4,
        substeps=[1, 2],
        physical_step=h * unit,
        model_evaluations=0,
    )
    vector_field = _compile(model)

    def rate(y):
        budget["model_evaluations"] += 1
        return vector_field(y)

    y = _start(rate, model, (x[-2:] - loc) / scale, float(t[-1] - t[-2]) / unit, h)
    base, first = _orbit(rate, y, d, h, unit, steps, 1)
    report["lyapunov"] = {"coarse": first}
    fine, second = _orbit(rate, y, d, h, unit, steps, 2)
    p = base * scale + loc
    q = fine * scale + loc
    sd = np.maximum(x.std(0), np.maximum(np.abs(x).max(0), 1.0) * 1e-10)
    gap = _gap(q, p, sd)
    reference = _gap(q, x, sd)
    half = _gap(*np.array_split(q, 2), sd)
    drift = abs(first["estimate"] - second["estimate"])
    span = second["elapsed"]
    stable = drift <= max(4 / span, 0.35 * abs(second["estimate"]))
    converged = stable and first["converged"] and second["converged"]
    active = bool(np.max(q.std(0) / sd) > 1e-4)
    bounded = bool(np.max(abs((q - x.mean(0)) / sd)) < 30)
    stationary = bounded and half < 0.75 and gap < 0.75
    if converged and first["positive"] and second["positive"] and stationary and active:
        status = "positive_evidence"
        conclusion = "有限时指数稳定为正，长时统计近似稳定，模型显示混沌迹象"
    elif (
        converged
        and max(first["estimate"], second["estimate"]) <= 4 / span
        and stationary
    ):
        status = "no_positive_evidence"
        conclusion = "该时段未见稳定正指数"
    else:
        status = "inconclusive"
        conclusion = "指数、步长或长时统计未同时通过检查，混沌性待定"
    report.update(
        status="complete",
        classification=status,
        lyapunov=dict(
            coarse=first,
            refined=second,
            converged=converged,
            method="双轨迹每四步重归一，按原始时间计最大指数。六段均值波动仅作诊断，非置信区间。",
            criterion="两半差≤max(4/T, 0.5|λ|)，步长差≤max(4/T, 0.35|λ|)，两种步长均须 λ>max(4/T, 两倍分块标准误)。",
        ),
        attractor=dict(
            observed=_stats(x),
            simulated=_stats(q),
            channels=list(model["names"]),
            active=active,
            bounded_in_window=bounded,
            approximately_stationary=stationary,
            halves_distance=half,
            observed_distance=reference,
            note="观测段可能含暂态。以观测标准差归一分位数距离，模拟两半及步长间距离均小于 0.75 且幅度在 30 个标准差内视为统计稳定。",
        ),
        sensitivity=dict(
            rate_difference=drift,
            step_consistent=stable,
            quantile_distance=gap,
            post_burn_trajectory_nrmse=float(np.sqrt(np.mean(((p - q) / sd) ** 2))),
        ),
        summary=f"模型有限时最大 Lyapunov 指数约 {second['estimate']:.4g}/时间单位，步长减半前后相差 {drift:.3g}，统计分位数距离 {gap:.3g}。{conclusion}。仅从原轨迹末端模拟，未提供未来真值或独立新初态，无法据此确认真实系统混沌。",
    )


def diagnose(model, t, x):
    """Analyze a learned flow. No true future or second trajectory is supplied."""
    start = perf_counter()
    report = dict(
        status="stopped",
        classification="inconclusive",
        evidence=dict(
            future_truth=False,
            independent_initial_condition=False,
            seed="原观测末端，二阶速度由末两点反演；微扰仅用于估计指数。",
        ),
        budget={},
        lyapunov={},
        attractor={},
        sensitivity={},
    )
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            _analyze(model, t, x, report)
    except (ValueError, TypeError, ArithmeticError, IndexError, KeyError) as exc:
        report.update(
            reason=str(exc),
            summary=f"模型长时诊断中止，{exc}。无未来真值或独立初态，混沌性待定。",
        )
    report["budget"]["wall_ms"] = round((perf_counter() - start) * 1000, 3)
    return report
