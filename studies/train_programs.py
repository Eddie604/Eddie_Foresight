"""Reproducible CPU training: python -m studies.train_programs."""

import os
import json
import time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np  # noqa: E402
from rinko.programs import VOCAB, DEPTH, codes, execute, features, forward, label  # noqa: E402


def train(steps=3600):
    start = time.perf_counter()
    cpu = time.process_time()
    rng = np.random.default_rng(904)

    def mat(n, m):
        return (rng.normal(size=(n, m)) / np.sqrt(n)).astype("f")

    def zero(m):
        return np.zeros(m, "f")

    p = dict(
        W=mat(4, 32),
        b=zero(32),
        Q=mat(32, 6) * 3,
        V=mat(192, 96),
        c=zero(96),
        O=mat(96, VOCAB * DEPTH),
        d=zero(VOCAB * DEPTH),
        U=mat(97, 48),
        e=zero(48),
        R=mat(48, 1),
    )
    m = {k: 0 for k in p}
    v = m.copy()
    # Disjoint syntactic programs. Algebraically equivalent programs can still exist.
    grid = np.linspace(0.07, 1.95, 51)
    table = {}
    for seq in codes():
        z = execute(seq, grid)
        if np.isfinite(z).all() and np.max(np.abs(z)) < 1e5 and z.std() > 1e-5:
            key = tuple(np.round((z - z.mean()) / z.std(), 6))
            table.setdefault(key, seq)
    all_codes = list(table.values())
    pools = []
    for i in range(DEPTH + 1):
        pool = [s for s in all_codes if len(s) == i]
        rng.shuffle(pool)
        pools.append(pool)
    split = [int(0.8 * len(a)) if len(a) > 20 else len(a) for a in pools]

    def dataset(test):
        xx = []
        yy = []
        labels = []
        for a, n in zip(pools, split):
            for s in a[n:] if test else a[:n]:
                x = np.sort(
                    rng.uniform(0.08, 1.9, (max(10, 1400 // len(a)), 9)), axis=1
                )
                y = execute(s, x)
                xx.append(x)
                yy.append(y)
                labels.extend([label(s)] * len(x))
        return np.concatenate(xx), np.concatenate(yy), np.array(labels)

    X, Y, L = dataset(False)
    Xt, Yt, Lt = dataset(True)
    tr = np.arange(len(X))
    stats = []
    for t in range(1, steps + 1):
        indices = rng.choice(tr, 96)
        col = rng.permutation(9)
        x = X[indices][:, col]
        y = Y[indices][:, col]
        f = features(x[:, :-1], y[:, :-1])
        h, a, pool, s, prob = forward(p, f)
        gold = L[indices]
        mask = np.column_stack([np.ones(len(indices)), gold[:, :-1] > 0]).astype("f")
        loss = (
            -np.sum(
                mask
                * np.log(
                    np.take_along_axis(prob, gold[:, :, None], 2).squeeze(-1) + 1e-20
                )
            )
            / mask.sum()
        )
        dl = prob.copy()
        dl[np.arange(len(indices))[:, None], np.arange(DEPTH), gold] -= 1
        dl = (dl * (mask / mask.sum())[:, :, None]).reshape(len(indices), -1)
        g = dict(O=s.T @ dl, d=dl.sum(0))
        # Auxiliary held-out measurement, without program labels.
        target = (
            (y[:, -1] - y[:, :-1].mean(1)) / np.maximum(y[:, :-1].std(1), 1e-8)
        ).clip(-5, 5)
        u = np.column_stack([s, np.arcsinh(x[:, -1])]).astype("f")
        q = np.tanh(u @ p["U"] + p["e"])
        err = (q @ p["R"]).ravel() - target
        dr = (0.18 * np.clip(err, -1, 1) / len(indices)).astype("f")[:, None]
        g["R"] = q.T @ dr
        dq = (dr @ p["R"].T) * (1 - q * q)
        g["U"] = u.T @ dq
        g["e"] = dq.sum(0)
        ds = (dl @ p["O"].T + (dq @ p["U"].T)[:, :-1]) * (1 - s * s)
        g["V"] = pool.T @ ds
        g["c"] = ds.sum(0)
        dp = (ds @ p["V"].T).reshape(len(indices), 6, 32)
        da = h @ dp.transpose(0, 2, 1)
        dz = a * (da - (da * a).sum(1, keepdims=True))
        g["Q"] = h.reshape(-1, 32).T @ dz.reshape(-1, 6)
        dh = (a @ dp + dz @ p["Q"].T) * (1 - h * h)
        g["W"] = f.reshape(-1, 4).T @ dh.reshape(-1, 32)
        g["b"] = dh.sum((0, 1))
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k] * g[k]
            p[k] -= (
                (0.004 if t < 3000 else 0.001)
                * (m[k] / (1 - 0.9**t))
                / (np.sqrt(v[k] / (1 - 0.999**t)) + 1e-7)
            )
        if t in (1, 500, 1800, steps):
            stats.append([t, float(loss), float(abs(err).mean())])
    out = Path("rinko/programs.npz")
    np.savez(out, **p)
    pred = forward(p, features(Xt, Yt))[-1]
    report = dict(
        cpu_s=time.process_time() - cpu,
        wall_s=time.perf_counter() - start,
        parameters=sum(z.size for z in p.values()),
        bytes=out.stat().st_size,
        train_programs=sum(split),
        held_programs=len(all_codes) - sum(split),
        train_rows=len(X),
        steps=steps,
        batch=96,
        trace_step_nll_forecast_mae=stats,
        held_first_token_accuracy=float(np.mean(pred[:, 0].argmax(1) == Lt[:, 0])),
        held_exact_slots=float(np.mean((pred.argmax(2) == Lt).all(1))),
    )
    Path("studies/program_training.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    train()
