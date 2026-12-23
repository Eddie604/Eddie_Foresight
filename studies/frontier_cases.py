"""Second independent prospective challenge. Synthetic numerical observations.

The evaluator alone calls streams. Start every zone from the same learner.
Pass only X, y, Xtest to the predictor, in chronological order. No query
labels, random seeds, zone identifiers or phase indices for adaptation.
In each zone the mechanism shifts once, after eight consecutive tasks.
"""

import numpy as np

Task = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _sample(rng, n, d):
    # Each split fills the same box with independent coordinate permutations.
    cols = [rng.permutation(n) for _ in range(d)]
    return 2 * (np.column_stack(cols) + rng.random((n, d))) / n - 1


def _measurement(points, phase, rng):
    d = points.shape[1]
    # Small variation within a family preserves the value of prior observations.
    a, b = rng.uniform(-0.055, 0.055, 2)
    if d == 1:
        # Line shape changes from isolated to interfering resonance.
        u = (points[:, 0] - 0.24 - a) / (0.32 + b)
        if phase == 0:
            return 1 / (1 + u**2)
        return (u + 0.78)**2 / (1 + u**2)

    if d == 2:
        # Range measurements. Receiver changes to differential ranging.
        x, y = points.T
        near = np.hypot(x - 0.32 - a, y + 0.27 - b)
        far = np.hypot(x + 0.55 + b, y - 0.64 + a)
        return near if phase == 0 else near - far

    if d == 3:
        # Competitive then uncompetitive inhibition with a varying catalyst.
        s, c, inhibitor = 1.3 + points.T
        k = 0.46 + a
        penalty = 1 + inhibitor / (0.72 + b)
        return c * s / (k * penalty + s if phase == 0 else k + s * penalty)

    # Two directed planar segments. Signed transverse and axial projections.
    x, y, u, v = points.T
    x, v = x + 1.25 + a, v + 1.35 + b
    scale = np.hypot(x, y) * np.hypot(u, v)
    return (x * v - y * u if phase == 0 else x * u + y * v) / scale


def streams(seed: int) -> dict[str, list[Task]]:
    result = {}
    for i in range(4):
        tasks = []
        for j in range(16):
            rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(9931, i, j)))
            train = _sample(rng, 12, i + 1)
            test = _sample(rng, 48, i + 1)
            values = _measurement(np.vstack((train, test)), j // 8, rng)
            y = rng.uniform(0.9, 1.1) * values + rng.uniform(-0.06, 0.06)
            tasks.append((train, y[:12].copy(), test, y[12:].copy()))
        result[f"zone{i}"] = tasks
    return result
