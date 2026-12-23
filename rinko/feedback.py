"""Delayed validation. Prediction and feedback are separate immutable operations."""

from dataclasses import dataclass
import math
import numpy as np
from .evolution import fit, _soft
from .online import learn

EXPERTS = ("cv", "constant", "online")
ETA = 0.8


@dataclass(frozen=True)
class Trial:
    models: tuple
    weights: np.ndarray
    tick: int

    def members(self, Z):
        return np.stack([m.predict(Z) for m in self.models])

    def predict(self, Z):
        return self.weights @ self.members(Z)

    def observe(self, Z, actual):
        """Call once on fresh outcomes after commitment. Never refits this trial."""
        pred = self.members(Z)
        y = np.asarray(actual, dtype=float)
        if (
            y.shape != (pred.shape[1],)
            or not np.isfinite(y).all()
            or abs(y).max() > 1e12
        ):
            raise ValueError("Expected one finite response per query")
        err = np.sqrt(np.mean((pred - y) ** 2, axis=1))
        unit = max(1e-12, float(err.max()))
        mix = float(np.sqrt(np.mean((self.weights @ pred - y) ** 2)))
        losses = err / unit
        tick = self.tick + 1
        # Fixed share makes a dormant expert recoverable after a shift.
        share = 1 / (tick + 1)
        weights = (1 - share) * _soft(
            np.log(self.weights) - ETA * losses
        ) + share / len(EXPERTS)
        state = dict(
            tick=tick, weights=weights.tolist(), experts=[m.state for m in self.models]
        )
        score = dict(
            losses=losses.tolist(),
            mixture=mix / unit,
            rmse=mix,
            member_rmse=err.tolist(),
            scale=unit,
        )
        return state, score


def trial(X, y, state=None, *, seed=None):
    """No offline checkpoint. Carry each trajectory even when it has low weight."""
    old = state or {}
    tick = old.get("tick", 0)
    seed = tick + 17 if seed is None else seed
    snapshots = old.get("experts", [None] * len(EXPERTS))
    weights = np.array(old.get("weights", [1 / len(EXPERTS)] * len(EXPERTS)), float)
    if (
        weights.shape != (len(EXPERTS),)
        or not np.all(weights > 0)
        or not math.isclose(float(weights.sum()), 1.0)
    ):
        raise ValueError("Invalid expert weights")
    models = tuple(
        fit(X, y, snapshots[i], mode="cv", seed=seed)
        if policy == "cv"
        else learn(X, y, snapshots[i], seed=seed, policy=policy)
        for i, policy in enumerate(EXPERTS)
    )
    return Trial(models, weights, tick)
