"""A small conditional action/program language model for the local research desk.

The dialogue vocabulary and hidden projection are learned jointly with a
teacher-forced recurrent decoder. Predictions are proposals, never evidence.
"""

from collections import Counter
from functools import lru_cache
from importlib.resources import files
from io import BytesIO
import re
import unicodedata

import numpy as np

ACTIONS = ("research", "observe", "predict", "explain", "recall", "greet", "other")
OPS = ("sq", "inc", "dec", "sqrt", "sin", "cos", "inv", "plus", "minus", "mul", "div")
STOP = len(OPS)
WIDTH = 48


def _atoms(text):
    text = unicodedata.normalize("NFKC", text[:4096]).lower()
    text = re.sub(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[-+]?\d+)?", "#", text)
    return re.findall(r"[a-z]+|[\u3400-\u9fff]|[=#(),?]", text)


def features(message, context):
    result = Counter()
    for role, string in [("m", message), ("c", context)]:
        atoms = _atoms(string)
        for n in (1, 2, 3):
            result.update(
                role + ":" + "_".join(seq)
                for seq in zip(*(atoms[i:] for i in range(n)))
            )
    return result


def vector(f, vocab):
    a = np.zeros(len(vocab), dtype=np.float32)
    for key, count in f.items():
        if key in vocab:
            a[vocab[key]] = min(2, count) ** 0.5
    return a / max(1, np.linalg.norm(a))


def softmax(z):
    q = np.exp(z - z.max(axis=-1, keepdims=True))
    return q / q.sum(axis=-1, keepdims=True)


def _encode(x, p):
    h = np.tanh(x @ p["W"] + p["b"])
    return h, softmax(h @ p["A"] + p["a"])


def _decode(h, prev, previous_token, p):
    state = np.tanh(h + prev @ p["R"] + p["E"][previous_token])
    return state, softmax(state @ p["V"] + p["v"])


@lru_cache(maxsize=1)
def _load():
    with np.load(
        BytesIO(files("rinko").joinpath("dialogue_model.npz").read_bytes()),
        allow_pickle=False,
    ) as data:
        p = dict(data)
    if p.pop("actions").tolist() != list(ACTIONS) or p.pop("ops").tolist() != list(OPS):
        raise ValueError("Dialogue checkpoint vocabulary mismatch")
    return {k: i for i, k in enumerate(p.pop("vocab").tolist())}, p


def _infer(message, context, vocab, p):
    x = vector(features(message, context), vocab)
    h, prob = _encode(x, p)
    i = int(np.argmax(prob))
    if not x.any():
        return dict(
            action="other", confidence=0.0, proposals=[], embedding=[0.0] * WIDTH
        )
    # STOP is also the initial boundary token. Every branch is scored with
    # the hidden state of its own prefix. All end tokens cost probability.
    paths = [((), 0.0, np.zeros_like(h), STOP)]
    finished = []
    for _ in range(5):
        states = np.stack([path[2] for path in paths])
        tokens = np.array([path[3] for path in paths])
        next_h, q = _decode(h, states, tokens, p)
        q = np.log(np.maximum(q, 1.0e-20))
        frontier = []
        for j, (seq, score, _, _) in enumerate(paths):
            if seq:
                finished.append((" ".join(seq), score + float(q[j, STOP])))
            if len(seq) < 4:
                frontier.extend(
                    (seq + (op,), score + float(q[j, k]), next_h[j], k)
                    for k, op in enumerate(OPS)
                )
        paths = sorted(frontier, key=lambda item: -item[1])[:12]
    finished.sort(key=lambda item: -item[1])
    return dict(
        action=ACTIONS[i],
        confidence=float(prob[i]),
        proposals=[s for s, _ in finished[:8]],
        embedding=h.tolist(),
    )


def infer(message: str, context: str = "") -> dict:
    """Return action, confidence, program strings and the shared 48-D state."""
    return _infer(message, context, *_load())
