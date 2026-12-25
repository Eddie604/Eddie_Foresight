"""Horizon-specific selection from rolling prefixes. No labels after the forecast origin."""

from time import perf_counter
import numpy as np
from . import projection
from .records import fingerprint

FAILURES = (ValueError, ArithmeticError, np.linalg.LinAlgError)
KINDS = ("relative", "original", "persistence", "mean", "linear_ar2", "lag", "phase")


def _harmonics(t, f, k):
    # One clock shared across channels. Both quadratures permit independent phases.
    theta = 2 * np.pi * t[:, None] * f * np.arange(1, k + 1)
    return np.column_stack(
        (
            np.ones(len(t)),
            np.stack((np.cos(theta), np.sin(theta)), axis=-1).reshape(len(t), -1),
        )
    )


def _phase(t, x):
    u = t - t[0]
    n = len(t)
    dt = u[-1] / (n - 1)
    z = (x - x.mean(0)) / np.maximum(x.std(0), 1e-12)
    # Resampling seeds frequency proposals only. Fit on the original observation clock.
    grid = np.linspace(0, u[-1], n)
    y = np.column_stack([np.interp(grid, u, v) for v in z.T])
    size = 4 * n
    energy = (abs(np.fft.rfft(y, size, axis=0)) ** 2).sum(axis=1)
    peaks = np.where((energy[1:-1] > energy[:-2]) & (energy[1:-1] >= energy[2:]))[0] + 1
    if not len(peaks) or not energy.sum():
        raise ValueError("没有可辨识的频率")
    best = None
    for k in range(1, 4):
        guesses = set()
        for peak in sorted(peaks, key=lambda j: -energy[j])[:3]:
            for harmonic in range(1, k + 1):
                guess = peak / harmonic
                if 8 <= guess and k * guess < size / 2:
                    guesses.add(guess)
        for guess in sorted(guesses):
            f = guess / (dt * size)
            width = 1 / (dt * size)
            for _ in range(6):

                def loss(freq):
                    a = _harmonics(u, freq, k)
                    residual = z - a @ np.linalg.lstsq(a, z, rcond=1e-9)[0]
                    return float(np.mean(residual**2))

                candidates = [
                    (loss(v), v)
                    for v in np.linspace(f - width, f + width, 7)
                    if v * u[-1] >= 2 and v * k * dt < 0.5
                ]
                if not candidates:
                    break
                mse, f = min(candidates)
                width /= 3
            else:
                # Count the search over a frequency grid plus the fitted coefficients.
                params = 1 + (1 + 2 * k) * x.shape[1]
                bic = x.size * np.log(max(1.0e-16, mse)) + (params + 2) * np.log(n)
                if mse < 0.75 and (best is None or bic < best[0]):
                    best = (bic, k, float(f))
    if best is None:
        raise ValueError("共享相位解释不足或周期数不足")
    _, k, f = best
    weights = np.linalg.lstsq(_harmonics(u, f, k), x, rcond=1e-9)[0]
    return dict(
        t0=float(t[0]),
        frequency=f,
        harmonics=k,
        coefficients=weights.tolist(),
        parameters=int(1 + weights.size),
    )


def _relative(x):
    """Compress lagged relative increments, then learn their joint evolution."""
    n, d = x.shape
    depth = min(8, max(2, n // (4 * d)))
    delta = np.diff(x, axis=0)
    scale = np.maximum(delta.std(0), 1e-12)
    z = delta / scale
    delay = np.column_stack([z[i : len(z) - depth + 1 + i] for i in range(depth)])
    # The training prefix alone determines the number and direction of modes.
    _, singular, vt = np.linalg.svd(delay[:-1], full_matrices=False)
    total = singular @ singular
    if total <= 1e-15:
        raise ValueError("相对变化不可辨识")
    rank = int(np.searchsorted(np.cumsum(singular**2), 0.99 * total)) + 1
    if rank >= min(len(delay) - 2, delay.shape[1]):
        raise ValueError("相对坐标不足以降维")
    basis = vt[:rank]
    latent = delay @ basis.T
    transition = np.linalg.lstsq(latent[:-1], latent[1:], rcond=1e-9)[0]
    return dict(
        depth=depth,
        rank=rank,
        scale=scale.tolist(),
        basis=basis.tolist(),
        transition=transition.tolist(),
        parameters=int(scale.size + basis.size + transition.size),
    )


def _integrate_relative(model, x, h):
    history = x[-model["depth"] - 1 :]
    basis = np.array(model["basis"])
    state = (np.diff(history, axis=0) / model["scale"]).ravel() @ basis.T
    rows = []
    for _ in range(h):
        state = state @ model["transition"]
        rows.append((state @ basis[:, -x.shape[1] :]) * model["scale"])
    return x[-1] + np.cumsum(rows, axis=0)


def _fit(kind, t, x, names, library):
    if kind == "original":
        return dict(zip(names, projection.fit_discrete(t, x, names, library)))
    d = x.shape[1]
    m = dict(
        kind=kind,
        names=names,
        fitted_rows=len(t),
        trained_until=float(t[-1]),
        parameters=0,
    )
    if kind == "mean":
        m.update(level=x.mean(0).tolist(), parameters=d)
    elif kind == "phase":
        m.update(_phase(t, x))
    elif kind in ("lag", "linear_ar2", "relative"):
        m["dt"] = float(np.median(np.diff(t)))
        if not np.allclose(np.diff(t), m["dt"], rtol=1e-6, atol=0):
            raise ValueError("样本滞后要求等间隔")
        if kind == "relative":
            m.update(_relative(x))
        elif kind == "lag":
            z = (x - x.mean(0)) / np.maximum(x.std(0), 1e-12)
            # Equal-length comparisons. Lag 1 is already covered by persistence.
            span = len(t) // 2

            def distance(k):
                return float(np.mean((z[-span:] - z[-span - k : -k]) ** 2))

            lag = min(range(2, span + 1), key=distance)
            m.update(lag=lag, parameters=1)
        else:
            design = np.column_stack((np.ones(len(x) - 2), x[1:-1], x[:-2]))
            weights = np.linalg.lstsq(design, x[2:], rcond=1e-9)[0]
            m.update(coefficients=weights.tolist(), parameters=int(weights.size))
    return m


def replay(model, t, x, intervals):
    """Replay a frozen model on an updated history, without refitting."""
    t, x, dt = np.asarray(t, float), np.asarray(x, float), np.asarray(intervals, float)
    kind = model.get("kind")
    if not isinstance(kind, str):
        first = next(iter(model.values()))
        names = [s[:-3] for s in first["inputs"][: len(model)]]
        return projection.project(dict(names=names, programs=model), x[-2:], dt, t[-1])
    h = len(dt) - 1
    times = t[-1] + np.cumsum(dt[1:])
    if not np.isfinite(times).all() or np.any(dt <= 0):
        raise ValueError("时刻无效")
    if "dt" in model and not np.allclose(
        np.r_[np.diff(t), dt], model["dt"], rtol=1e-6, atol=0
    ):
        raise ValueError("此候选的训练和推演采样间隔不同")
    if kind == "phase":
        values = (
            _harmonics(times - model["t0"], model["frequency"], model["harmonics"])
            @ model["coefficients"]
        )
    elif kind == "lag":
        lag = model["lag"]
        if len(x) < lag:
            raise ValueError("历史不足一个滞后长度")
        values = x[np.arange(h) % lag - lag]
    elif kind == "relative":
        with np.errstate(over="raise", invalid="raise"):
            values = _integrate_relative(model, x, h)
    elif kind == "linear_ar2":
        a, b = x[-2:]
        rows = []
        for _ in times:
            a, b = b, np.r_[1.0, b, a] @ model["coefficients"]
            if not np.isfinite(b).all() or abs(b).max() > 1e12:
                raise ValueError("线性递推失稳")
            rows.append(b)
        values = np.asarray(rows)
    elif kind in ("mean", "persistence"):
        values = np.tile(model.get("level", x[-1]), (h, 1))
    else:
        raise ValueError("未知预测表示")
    if not np.isfinite(values).all():
        raise ValueError("非有限预测")
    return dict(
        rows=values.tolist(),
        times=times.tolist(),
        columns=model["names"],
        requested=h,
        source=kind,
        model_id=fingerprint(model),
        origin=float(t[-1]),
        initial=x[-2:].tolist(),
        initial_dt=float(dt[0]),
        dt=float(dt[1]) if min(dt[1:]) == max(dt[1:]) else None,
        intervals=dt[1:].tolist(),
        status="complete",
        diagnostics=dict(completed=h, reason=None),
    )


def evaluate(t, x, state, intervals, original=None):
    start = perf_counter()
    t, x = np.asarray(t, float), np.asarray(x, float)
    names = state["names"]
    n = len(t)
    h = len(intervals) - 1
    if original is None:
        original = projection.project(state, x[-2:], intervals, t[-1])
    out = dict(
        forecast=original,
        original=original,
        selected="original",
        model=state["programs"],
        trials={},
        scope="各起点仅从前缀重新选模，同轨迹验证段可重叠。保存的原式只用于未来推演。",
        summary="样本不足或超出比较预算，保留原离散预测。",
    )
    if n >= 32 and n <= 4096 and len(names) <= 12:
        width = min(h, n // 3, 256)
        cuts = np.linspace(n // 2, n - width, 3, dtype=int).tolist()
        out.update(origins=cuts, validated_steps=width)
        finalists = {}
        for kind in KINDS:
            tick = perf_counter()
            trial = out["trials"][kind] = dict(folds=[])
            errors = []
            try:
                with np.errstate(invalid="raise", over="raise", divide="raise"):
                    for cut in cuts:
                        model = _fit(
                            kind, t[:cut], x[:cut], names, state.get("library", ())
                        )
                        pred = replay(
                            model, t[:cut], x[:cut], np.diff(t[cut - 2 : cut + width])
                        )
                        score = projection.score(
                            pred["rows"],
                            x[cut : cut + width],
                            names,
                            np.maximum(x[:cut].std(0), 1e-10),
                        )
                        trial["folds"].append(dict(cut=cut, **score))
                        if score["status"] != "scored":
                            raise ValueError("回测失稳")
                        errors.append(score["normalized"])
                    if kind == "original":
                        m, p = state["programs"], original
                        complexity = sum(len(item["terms"]) + 1 for item in m.values())
                    else:
                        m = _fit(kind, t, x, names, state.get("library", ()))
                        p = replay(m, t, x, intervals)
                        complexity = m["parameters"]
                    if p["status"] != "complete":
                        raise ValueError("预测失稳")
                    rmse = float(np.sqrt(np.mean(np.square(errors))))
                    if not np.isfinite(rmse):
                        raise ValueError("非有限误差")
                    trial.update(
                        normalized=rmse,
                        worst=max(errors),
                        parameters=complexity,
                        criterion=rmse + 0.1 * max(errors),
                    )
                    if kind in ("phase", "lag", "relative"):
                        trial["model"] = m
                    finalists[kind] = (m, p)
            except FAILURES as exc:
                trial.update(failure=str(exc))
            trial["cost_ms"] = round((perf_counter() - tick) * 1000, 3)
        if finalists:
            trials = out["trials"]
            best = min(trials[k]["criterion"] for k in finalists)
            near = [
                k for k in finalists if trials[k]["criterion"] <= best * 1.02 + 1e-10
            ]
            choice = min(
                near, key=lambda k: (trials[k]["parameters"], trials[k]["criterion"])
            )
            m, p = finalists[choice]
            label = dict(
                relative="相对增量的低秩延迟坐标",
                original="原离散式",
                lag="重复末周期",
                phase="共享相位谐波",
                linear_ar2="二阶线性自回归",
                persistence="延用末值",
                mean="历史均值",
            )[choice]
            if choice == "relative":
                label += f"（{m['depth']} 段历史，{m['rank']} 维）"
            if choice == "phase":
                label += (
                    f"（周期约 {1 / m['frequency']:.6g} 时间单位，{m['harmonics']} 阶）"
                )
            if choice == "lag":
                label += f"（滞后 {m['lag']} 步）"
            summary = f"按 {width} 步、三个历史起点的自由推演选择{label}，归一化回测误差 {trials[choice]['normalized']:.5g}。"
            if "normalized" in trials["original"]:
                summary += (
                    f"原离散方法前缀重拟合误差 {trials['original']['normalized']:.5g}。"
                )
            if width < h:
                summary += f"第 {width + 1} 至 {h} 步超出历史验证时距。"
            if choice in ("phase", "lag"):
                summary += "周期外推假定波形延续，无法单凭波形确认物理机理。"
            if choice in ("mean", "persistence"):
                summary += "未检出优于简单基线的可靠预测优势。"
            out.update(selected=choice, model=m, forecast=p, summary=summary)
    out["cost_ms"] = round((perf_counter() - start) * 1000, 3)
    return out
