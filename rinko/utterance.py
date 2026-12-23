"""Local bilingual speech-act encoder for the research console.

Scores are model confidences on a small synthetic corpus, not truth estimates.
Numbers are masked only for routing. Pass the original question to the solver.
"""

from collections import Counter
from functools import lru_cache
from importlib.resources import files
from io import BytesIO
import re
import unicodedata

import numpy as np


LABELS = ("series", "samples", "pendulum", "spring", "fall", "predict",
          "memory", "explain", "hello", "unknown")
THRESHOLD = 0.65
_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+|/\d+)?")
_ATOM = re.compile(r"[a-z]+|[\u3400-\u9fff]|[#=(),:;?]|[^\s]", re.IGNORECASE)


def tokens(message: str, previous: str = "") -> Counter:
    text = unicodedata.normalize("NFKC", message[:4096]).lower()
    text = _NUMBER.sub("#", text.replace("−", "-")).replace("、", ",")
    atoms = _ATOM.findall(text)
    result = Counter(atoms)
    for n in (2, 3):
        result.update("_".join(g) for g in zip(*(atoms[j:] for j in range(n))))
    for a in atoms:
        if a.isascii() and a.isalpha() and len(a) >= 4:
            result.update("~" + a[i:i + 4] for i in range(len(a) - 3))
    if previous in LABELS[:-1]:
        result["@context"] = 1
        result["@" + previous] = 1
    return result


def vectorize(features, vocab):
    x = np.zeros(len(vocab), dtype=np.float32)
    for key, count in features.items():
        if key in vocab:
            x[vocab[key]] = min(count, 3) ** 0.5
    return x / max(1.0, float(np.linalg.norm(x)))


@lru_cache(maxsize=1)
def _weights():
    blob = files("rinko").joinpath("utterance.npz").read_bytes()
    with np.load(BytesIO(blob), allow_pickle=False) as model:
        if tuple(model["labels"]) != LABELS:
            raise ValueError("Incompatible utterance checkpoint")
        vocab = {k: i for i, k in enumerate(model["vocab"].tolist())}
        return (vocab, *(model[key] for key in ("W", "b", "V", "c")))


def _forward(message: str, previous: str):
    # Dialog context resolves bare numeric follow-ups. Ignore it for unrelated text.
    if not _NUMBER.search(unicodedata.normalize("NFKC", message[:4096])):
        previous = ""
    if previous and previous not in LABELS:
        previous = infer(previous)[0]
    vocab, W, b, V, c = _weights()
    features = tokens(message, previous)
    x = vectorize(features, vocab)
    hidden = np.tanh(x @ W + b)
    logits = hidden @ V + c
    prob = np.exp(logits - logits.max())
    prob /= prob.sum()
    i = int(prob.argmax())
    # A context vector alone must never trigger an experiment.
    if not any(k in vocab and not k.startswith("@") for k in features):
        return hidden, "unknown", 0.0
    score = float(prob[i])
    return hidden, LABELS[i] if score >= THRESHOLD else "unknown", score


def encode(message: str, previous: str = "") -> np.ndarray:
    """Return the 32-dimensional learned representation before classification."""
    return _forward(message, previous)[0]


def infer(message: str, previous: str = "") -> tuple[str, float]:
    """Route a question using a previous intent or the previous user question."""
    _, label, confidence = _forward(message, previous)
    return label, confidence
