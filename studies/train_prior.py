"""Run from repository root with python -m studies.train_prior.

Meta-training uses independent samples of synthetic regressions. The network
does not see query coordinates, query targets or a problem family identifier.
"""

import json
from pathlib import Path
from time import perf_counter, process_time

from rinko import prior

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BATCH, N, M = 128, 12, 20
TRAIN, STEPS = 16384, 1800


def tasks(rng, d, challenge):
    x = rng.uniform(-1, 1, (BATCH, N + M, d))
    a = rng.normal(size=(BATCH, d, 1))
    u = (x @ (a / np.linalg.norm(a, axis=1, keepdims=True)))[..., 0]
    b = rng.uniform(-0.5, 0.5, (BATCH, 1))
    if challenge:
        # Kinks, discontinuities, variable frequencies and shifted queries.
        x[:, N:] *= 1.35
        u[:, N:] *= 1.35
        laws = [
            np.abs(u + b),
            np.sign(u + b),
            np.sin(7 * (u + b) ** 2),
            np.exp(2 * (u + b)),
        ]
        y = np.concatenate([law[i * 32 : (i + 1) * 32] for i, law in enumerate(laws)])
    else:
        # Eight GP teachers, random length scales, then four elementary laws.
        r = x / np.sqrt(d) * rng.uniform(0.5, 2, (BATCH, 1, 1))
        cov = prior._batch_kernels(r, r)[np.arange(BATCH), np.arange(BATCH) % 8]
        y = (
            np.linalg.cholesky(cov + 1e-10 * np.eye(N + M))
            @ rng.normal(size=(BATCH, N + M, 1))
        )[..., 0]
        laws = [
            u,
            (u + b) ** 2,
            np.sin(rng.uniform(0.5, 4, (BATCH, 1)) * u + b),
            1 / (1 + 5 * (u + b) ** 2),
        ]
        for i, law in enumerate(laws):
            y[64 + i * 16 : 80 + i * 16] = law[64 + i * 16 : 80 + i * 16]
        noise = rng.choice([0.0, 0.01, 0.08], size=(BATCH, 1), p=[0.6, 0.2, 0.2])
        y += y[:, :N].std(1, keepdims=True) * noise * rng.normal(size=y.shape)
    return x[:, :N], y[:, :N], x[:, N:], y[:, N:]


def observe(X, y, Z, t):
    x, yn, center, scale, ys = prior._normalize(X, y)
    f, k, s, alpha, loss = prior._evidence(x, yn)
    cross = prior._batch_kernels((Z - center) / scale, x) / s
    truth = (t - y.mean(1, keepdims=True)) / ys
    errors = (cross @ alpha[..., None])[..., 0] - truth[:, None]
    gram = errors @ errors.swapaxes(-1, -2) / M
    return f, gram, loss, k, cross, truth, yn


def optimize(f, gram, rng):
    width = 48
    p = dict(
        mean=f.mean(0),
        scale=np.maximum(f.std(0), 1e-6),
        w=rng.normal(size=(f.shape[1], width)) / np.sqrt(f.shape[1]),
        b=np.zeros(width),
        v=rng.normal(size=(width, 8)) / np.sqrt(width),
        d=np.zeros(8),
    )
    m, v = {}, {}
    for step in range(1, STEPS + 1):
        i = rng.integers(len(f), size=BATCH)
        a, h, w = prior._forward(p, f[i])
        # Backpropagate log normalized squared error of the prediction mixture.
        z = (gram[i] @ w[..., None])[..., 0]
        dw = 2 * z / (1e-6 + (z * w).sum(1, keepdims=True))
        dl = w * (dw - (dw * w).sum(-1, keepdims=True)) / BATCH
        dh = (dl @ p["v"].T) * (1 - h * h)
        grads = dict(w=a.T @ dh, b=dh.sum(0), v=h.T @ dl, d=dl.sum(0))
        for key, g in grads.items():
            m[key] = 0.9 * m.get(key, 0.0) + 0.1 * g
            v[key] = 0.999 * v.get(key, 0.0) + 0.001 * g * g
            rate = 0.005 * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            p[key] -= rate * m[key] / (np.sqrt(v[key]) + 1e-8)
    return p


def metric(mse):
    rmse = np.sqrt(np.maximum(mse, 0.0))
    return dict(
        mean=float(rmse.mean()),
        median=float(np.median(rmse)),
        p90=float(np.quantile(rmse, 0.9)),
        under_point_one=float((rmse < 0.1).mean()),
    )


def evaluate(p, seed, challenge):
    rng = np.random.default_rng(seed)
    chunks = []
    references = []
    nonconstant = []
    for i in range(32):
        f, g, loss, k, cross, truth, yn = observe(*tasks(rng, i % 4 + 1, challenge))
        w = prior._forward(p, f)[2]
        varying = np.ptp(yn, axis=1) > 0
        w[~varying] = 1 / 8
        nonconstant.append(varying)
        references.append((truth**2).mean(1))
        fixed = g.diagonal(axis1=1, axis2=2)
        inv = 1 / (loss + 1e-8)

        def blend(mix):
            return np.einsum("bi,bij,bj->b", mix, g, mix)

        # A mixture in kernel space has different predictions.
        alpha = np.linalg.solve(
            (k * w[:, :, None, None]).sum(1) + prior.RIDGE * np.eye(N), yn[..., None]
        )
        err = ((cross * w[:, :, None, None]).sum(1) @ alpha)[..., 0] - truth
        chunks.append(
            np.column_stack(
                [
                    fixed,
                    fixed.min(1),
                    fixed[np.arange(BATCH), loss.argmin(1)],
                    blend(inv / inv.sum(1, keepdims=True)),
                    g.mean((1, 2)),
                    (err**2).mean(1),
                    blend(w),
                ]
            )
        )
    result = np.concatenate(chunks)
    names = prior.NAMES + (
        "hindsight_per_task",
        "analytic_loo",
        "inverse_loo",
        "uniform",
        "kernel_mix",
        "learned",
    )
    valid = np.concatenate(nonconstant)
    # Constant supports have no meaningful support-normalized error. Preserve all
    # such tasks with the RMS error of the support-mean predictor as denominator.
    ref = np.concatenate(references)
    relative = result / np.where(ref > 0, ref, 1.0)[:, None]
    summary = {name: metric(value) for name, value in zip(names, result[valid].T)}
    all_cases = {name: metric(value) for name, value in zip(names, relative.T)}
    differences = np.sqrt(np.maximum(relative[:, -1:], 0.0)) - np.sqrt(
        np.maximum(relative, 0.0)
    )
    # Preserve the dimension and law schedule.
    block = differences.reshape(-1, 4 * BATCH, len(names))
    # Within each position resample only over repetitions with the same law and dimension.
    replicates = []
    for _ in range(1000):
        indices = rng.integers(len(block), size=block.shape[:2])
        replicates.append(block[indices, np.arange(4 * BATCH)].mean((0, 1)))
    ci = np.quantile(replicates, [0.025, 0.975], axis=0)
    intervals = {n: v.tolist() for n, v in zip(names, ci.T)}
    if challenge:
        all_cases["by_law"] = {}
        for i, name in enumerate(("absolute", "step", "chirp", "exponential")):
            cases = relative[np.arange(len(result)) % BATCH // 32 == i]
            all_cases["by_law"][name] = {
                n: metric(v)["mean"] for n, v in zip(names, cases.T)
            }
    return dict(
        seed=seed,
        tasks=len(result),
        support=N,
        queries=M,
        constant_support=int((~valid).sum()),
        constant_support_changing_query=int((~valid & (ref > 0)).sum()),
        report=summary,
        all_cases=all_cases,
        paired_relative_mean_diff_bootstrap95=intervals,
    )


def main():
    start, cpu = perf_counter(), process_time()
    rng = np.random.default_rng(93111)
    data = [observe(*tasks(rng, i % 4 + 1, False))[:2] for i in range(TRAIN // BATCH)]
    f, gram = (np.concatenate(part) for part in zip(*data))
    generated = perf_counter()
    p = optimize(f, gram, rng)
    path = ROOT / "rinko" / "prior.npz"
    np.savez_compressed(path, **p)
    stats = dict(
        seed=93111,
        tasks=TRAIN,
        regressors=8 * TRAIN,
        support=N,
        queries=M,
        steps=STEPS,
        batch_size=BATCH,
        teacher_and_data_wall_s=generated - start,
        optimization_and_save_wall_s=perf_counter() - generated,
        cpu_s=process_time() - cpu,
        bytes=path.stat().st_size,
        numpy=np.__version__,
    )
    prior._params.cache_clear()
    p = prior._params()
    x, y, *_ = tasks(rng, 3, False)
    before = perf_counter()
    for a, b in zip(x, y):
        prior.weights(a, b)
    stats["warm_weights_mean_ms"] = (perf_counter() - before) * 1000 / BATCH
    report = dict(
        training=stats,
        metric="report: RMSE / support response std on nonconstant supports; all_cases: RMSE relative to support-mean prediction on all tasks (0 for exact constant tasks). Intervals compare learned minus baseline on all cases.",
        held_out=evaluate(p, 18408, False),
        shifted=evaluate(p, 61819, True),
    )
    report["total_wall_s"] = perf_counter() - start
    report["total_cpu_s"] = process_time() - cpu
    Path(__file__).with_name("prior_training.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(stats)
    for split in ["held_out", "shifted"]:
        print(
            report[split]["constant_support"],
            report[split]["constant_support_changing_query"],
        )
        print(
            split,
            {
                k: round(v["mean"], 4)
                for k, v in report[split]["report"].items()
                if k != "by_law"
            },
        )
        print(
            "all",
            {
                k: round(v["mean"], 4)
                for k, v in report[split]["all_cases"].items()
                if k != "by_law"
            },
        )


if __name__ == "__main__":
    main()
