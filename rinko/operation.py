"""Semantic control of model versions, estimator changes and retrospective checks."""

from functools import lru_cache
from importlib.resources import files
from io import BytesIO
import re
import numpy as np
from .dialogue_model import features, vector

LABELS = (
    "original",
    "modified",
    "recommended",
    "repaired",
    "refit",
    "paired",
    "stress",
    "other",
)


@lru_cache(maxsize=1)
def _load():
    with np.load(
        BytesIO(files("rinko").joinpath("operation.npz").read_bytes()),
        allow_pickle=False,
    ) as f:
        return {k: i for i, k in enumerate(f["vocab"].tolist())}, f["weights"]


def interpret(message):
    vocab, w = _load()
    fragments = [
        s
        for s in re.split(r"[,，、。;\n!?？；]|(?:然后|并且|同时|再把|接着)", message)
        if len(s.strip()) >= 2
    ]
    fragments = fragments[:32] or [message]
    x = np.stack([vector(features(s, ""), vocab) for s in fragments])
    logit = x @ w
    logit -= logit.max(axis=1, keepdims=True)
    p = np.exp(logit)
    p /= p.sum(axis=1, keepdims=True)
    scores = dict(zip(LABELS, np.round(p.max(axis=0), 5).tolist()))
    version = max(LABELS[:4], key=scores.get)
    return dict(
        scores=scores,
        version=version if scores[version] > 0.70 else None,
        refit=scores["refit"] > 0.76,
        paired=scores["paired"] > 0.65,
        stress=scores["stress"] > 0.65,
    )
