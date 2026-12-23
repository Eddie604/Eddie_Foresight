import numpy as np
from .feedback import trial, Trial


def refit(X, y, Z, actual, state=None, *, seed=None):
    """Score held-out predictions first. Refit with revealed labels for NEW queries.

    Transfer one trajectory step per task. The second fit starts from the same
    incoming state, so an observation never becomes two tasks in memory.
    """
    panel = trial(X, y, state, seed=seed)
    next_state, check = panel.observe(Z, actual)
    x, z = np.asarray(X), np.asarray(Z)
    if x.ndim != z.ndim:
        raise ValueError("Use matching feature dimensions")
    full = trial(np.concatenate((x, z)), np.r_[y, actual], state, seed=seed)
    deployed = Trial(full.models, np.asarray(next_state["weights"]), panel.tick)
    return deployed, next_state, check
