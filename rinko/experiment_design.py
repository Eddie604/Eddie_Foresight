"""Find an informative initial pair within previously observed coordinate ranges."""

import numpy as np
from .cost import measured
from .projection import project


@measured("experiment")
def discriminate(state, t, x, h):
    # Interpolations of observed initial pairs, retaining the measured scale.
    spread = np.maximum(x.std(axis=0), 1.0e-10)
    dt = float(np.median(np.diff(t)))
    n = min(8, h)
    steps = [dt] * (n + 1)
    candidates = []
    for i in np.unique(np.linspace(1, len(t) - 1, 7, dtype=int)):
        v = (x[i] - x[i - 1]) / (t[i] - t[i - 1])
        for shift in (-0.1, 0.0, 0.1):
            cur = x[i] + shift * spread
            seed = np.stack([cur - dt * v, cur])
            if np.any(seed < x.min(axis=0)) or np.any(seed > x.max(axis=0)):
                continue
            a = project(state, seed, steps, 0.0)
            b = project(state, seed, steps, 0.0, modified=True)
            if (
                a["status"] != "complete"
                or b["status"] != "complete"
                or a["diagnostics"]["near_singular"]
            ):
                continue
            u, w = np.asarray(a["rows"]), np.asarray(b["rows"])
            if any(np.any(np.abs((r - x.mean(0)) / spread) > 5) for r in (u, w)):
                continue
            gap = np.abs((u - w) / spread)
            row, col = np.unravel_index(gap.argmax(), gap.shape)
            candidates.append(
                dict(
                    initial=seed.tolist(),
                    interval=dt,
                    step=int(row + 1),
                    variable=state["names"][col],
                    original=float(u[row, col]),
                    modified=float(w[row, col]),
                    normalized_gap=float(gap[row, col]),
                    models=[a["model_id"], b["model_id"]],
                )
            )
    if not candidates:
        return dict(
            tested=0, summary="范围内没有稳定的对比起点。建议先加密原轨迹的重复观测。"
        )
    best = max(candidates, key=lambda c: c["normalized_gap"])
    if best["normalized_gap"] < 1e-5:
        return dict(
            tested=len(candidates),
            best=best,
            summary="候选在试算范围内几乎不可区分。建议改变初始速度或观测尺度。",
        )
    summary = (
        f"在 {len(candidates)} 组可计算条件中，建议按间隔 {dt:.5g} 复现实验，在第 {best['step']} 步测 {best['variable']}。"
        f"原式预期 {best['original']:.7g}，连续候选预期 {best['modified']:.7g}。起始两行见区分实验，需先确认条件可实现。"
    )
    return dict(tested=len(candidates), best=best, summary=summary)
