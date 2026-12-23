"""Sequestered synthetic task streams. See sealed_manifest.json for the protocol.

Only the evaluator calls streams(). Predictors receive support X/y and query X.
They must not read this module, the manifest, the seed or any query labels.
No files, networks, project modules or trained models are accessed here.
"""

import numpy as np

Task = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
ORDINARY = tuple(f"field_{i}" for i in range(5))
STRESS = ("stress_0", "stress_1")
_DIMS = (1, 2, 2, 3, 4, 2, 1)


def _stratified(rng, n, d):
    # Latin hypercube over the interior. Columns are independently permuted.
    ranks = np.column_stack([rng.permutation(n) for _ in range(d)])
    return 2.0 * ((ranks + rng.random((n, d))) / n) - 1.0


def _design(rng, d, gap):
    support = _stratified(rng, 12, d)
    inside = _stratified(rng, 28 if gap else 36, d)
    if gap:
        # No support measurement can contain the latent sign.
        for block in (support, inside):
            block[:] = np.copysign(0.26 + 0.74 * np.abs(block), block)
        inside = np.vstack([inside, _stratified(rng, 8, 1) * 0.18])

    # Each shell point extrapolates on exactly one coordinate.
    shell = _stratified(rng, 12, d)
    axes = rng.permutation(12) % d
    shell[np.arange(12), axes] = rng.choice([-1, 1], 12) * rng.uniform(1.02, 1.16, 12)
    query = np.vstack([inside, shell])
    rng.shuffle(query, axis=0)
    return np.vstack([support, query])


def _response(key, phase, Z, rng, hidden_rng):
    a, b = rng.uniform(0.25, 0.75, 2)
    x = Z[:, 0]
    if key == "field_0":
        # Relaxation trace. A competing oscillatory mode appears late.
        t = 1.2 + x
        tau = 0.42 + a
        if phase == 0:
            return np.exp(-t / tau)
        if phase == 1:
            return np.exp(-t / tau) + 0.3 * np.exp(-t / (2.0 + b))
        return np.exp(-t / tau) * np.cos((1.4 + b) * t)

    if key == "field_1":
        # Smooth polynomial maps, then rotation of a quadratic form.
        y = Z[:, 1]
        if phase == 0:
            return x - a * y + b * x * y
        if phase == 1:
            return (x + b * y) * (x - a * y) + 0.4 * x
        u = x * np.cos(a) + y * np.sin(a)
        v = y * np.cos(a) - x * np.sin(a)
        return u**2 - b * v**2 + 0.25 * u * v**2

    if key == "field_2":
        # Two-channel resource valuation. Substitutes become complements.
        p, q = 1.6 + x, 1.6 + Z[:, 1]
        if phase == 0:
            return a * p + (1.0 - a) * q
        if phase == 1:
            return np.log(a * np.exp(b * p) + (1 - a) * np.exp(b * q)) / b
        return p**a * q ** (1.0 - a)

    if key == "field_3":
        # Equilibrium of two thermal reservoirs. Finite contact at the end.
        cold, hot = x, 3.0 + Z[:, 1]
        mass = 2.2 + Z[:, 2]
        ratio = mass / (mass + 1.0 + a)
        if phase == 0:
            return cold + ratio * (hot - cold)
        if phase == 1:
            return cold + ratio * (hot - cold) + rng.normal(0, 0.012, len(x))
        return cold + ratio * (hot - cold) * (1.0 - np.exp(-b * mass))

    if key == "field_4":
        # A two-sided matching score, with an interaction then a curved response.
        left = a * x + (1.0 - a) * Z[:, 1]
        right = b * Z[:, 2] - (1.0 - b) * Z[:, 3]
        if phase == 0:
            return left + right
        if phase == 1:
            return left + right - 0.6 * left * right
        return np.tanh(1.2 * left - right) + 0.15 * (left + right) ** 2

    if key == "stress_0":
        # Switching bottleneck and abrupt regime change, with measurement error.
        y = Z[:, 1]
        threshold = a - 0.5
        if phase == 0:
            z = np.maximum(x - threshold, b * y)
        elif phase == 1:
            z = np.minimum(x - threshold, b * y)
        else:
            z = np.where(x - y > threshold, x - b, y + b)
        return z + rng.normal(0, 0.035, len(x))

    if key == "stress_1":
        # Conditional on every visible input, only an independent coin selects
        # the sign of this compactly supported, previously unseen perturbation.
        sign = hidden_rng.choice([-1.0, 1.0])
        bump = np.maximum(0.0, 1.0 - (x / 0.25) ** 2) ** 2
        return (1.0 + a) * x + 0.2 * phase * x**2 + sign * 2.0 * bump

    raise KeyError(key)


def streams(seed: int) -> dict[str, list[Task]]:
    """24 chronological tasks per domain. No shuffling across phases."""
    result = {}
    for i, key in enumerate(ORDINARY + STRESS):
        result[key] = []
        for j in range(24):
            design, params, latent = (
                np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(i, j, k)))
                for k in range(3)
            )
            Z = _design(design, _DIMS[i], key == "stress_1")
            y = _response(key, j // 8, Z, params, latent)
            y = params.uniform(0.65, 1.65) * y + params.uniform(-0.5, 0.5)
            # Split copies prevent accidental access to the other partition via .base.
            result[key].append((Z[:12].copy(), y[:12].copy(), Z[12:].copy(), y[12:].copy()))
    return result
