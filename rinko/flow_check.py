"""An independent continuous-time challenge. Never resets to measured test states."""

import numpy as np


def flow_check(t, x, names):
    n, d = x.shape
    if d > 6 or n < 24:
        return {
            "status": "skipped",
            "reason": "连续多步检验适用于至少 24 行且不超过 6 个状态变量。",
        }
    train = n - 2 * max(2, n // 5)
    end = n - max(2, n // 5)
    # Fit local integral identities instead of differentiating noisy observations.
    pairs = np.triu_indices(d)
    terms = ["1", *names] + [names[i] + "*" + names[j] for i, j in zip(*pairs)]

    def lift(v):
        return np.concatenate(
            (np.ones((*v.shape[:-1], 1)), v, v[..., pairs[0]] * v[..., pairs[1]]),
            axis=-1,
        )

    def fit(k, width):
        vals = lift(x[:k])[:, :width]
        design = (vals[1:] + vals[:-1]) * (0.5 * np.diff(t[:k]))[:, None]
        scales = np.maximum(np.linalg.norm(design, axis=0), 1.0e-14)
        return (
            np.linalg.lstsq(design / scales, np.diff(x[:k], axis=0), rcond=1e-7)[0]
            / scales[:, None]
        )

    scale = np.maximum(x[:train].std(0), 1e-10)

    def simulate(k, stop, weights):
        state = x[k - 1].copy()
        trajectory = []

        def rate(z):
            return lift(z)[: len(weights)] @ weights

        with np.errstate(all="ignore"):
            for h in np.diff(t[k - 1 : stop]):
                a = rate(state)
                b = rate(state + 0.5 * h * a)
                c = rate(state + 0.5 * h * b)
                f = rate(state + h * c)
                state = state + h * (a + 2 * b + 2 * c + f) / 6
                if (
                    not np.isfinite(state).all()
                    or np.max(abs(state - x[k - 1]) / scale) > 1.0e6
                ):
                    return None
                trajectory.append(state)
        return np.array(trajectory)

    def error(pred, k, stop):
        return float(np.sqrt(np.mean(((pred - x[k:stop]) / scale) ** 2)))

    scores = []
    for width in (d + 1, len(terms)):
        if width * 2 > train - 1:
            continue
        pred = simulate(train, end, fit(train, width))
        if pred is not None:
            scores.append((error(pred, train, end) + 1.0e-6 * width, width))
    if not scores:
        return dict(status="unstable", reason="候选连续模型在验证段失稳。")
    width = min(scores)[1]
    weights = fit(end, width)
    pred = simulate(end, n, weights)
    if pred is None:
        return dict(status="unstable", reason="连续模型在留出段自由演化时失稳。")
    rmse = error(pred, end, n)
    base = error(x[end - 1], end, n)
    equations = {}
    for i, name in enumerate(names):
        parts = [
            f"{v:+.7g}" + ("*" + terms[j] if j else "")
            for j, v in enumerate(weights[:, i])
            if v
        ]
        equations[name] = "".join(parts).lstrip("+") or "0"
    return dict(
        status="supported" if rmse < min(0.35, 0.95 * base) else "failed",
        normalized_rmse=rmse,
        baseline=base,
        steps=n - end,
        split=[train, end - train, n - end],
        equations=equations,
        method="区间积分拟合，四阶 Runge–Kutta 从同一初值连续推进",
        note="微分方程右侧候选。误差按各变量拟合段标准差归一。",
    )
