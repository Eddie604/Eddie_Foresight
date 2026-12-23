"""Local attention encoder and parallel program decoder. No Python evaluation of strings."""

from functools import lru_cache
from importlib.resources import files
import io
import itertools
import numpy as np

OPS = ("sq", "sqrt", "inv", "sin", "cos", "inc", "dec", "plus", "mul", "div", "minus")
DEPTH = 4
VOCAB = len(OPS) + 1


def execute(code, x):
    x = np.asarray(x, dtype=float)
    z = x
    with np.errstate(all="ignore"):
        for op in code:
            if op == "sq":
                z = z * z
            elif op == "sqrt":
                z = np.sqrt(z)
            elif op == "inv":
                z = 1 / z
            elif op == "sin":
                z = np.sin(z)
            elif op == "cos":
                z = np.cos(z)
            elif op == "inc":
                z = z + 1
            elif op == "dec":
                z = z - 1
            elif op == "plus":
                z = z + x
            elif op == "minus":
                z = z - x
            elif op == "mul":
                z = z * x
            elif op == "div":
                z = z / x
            else:
                raise ValueError("unknown instruction")
    return z


def features(x, y):
    scale = np.maximum(y.std(1, keepdims=True), 1e-12)
    y = (y - y.mean(1, keepdims=True)) / scale
    return np.stack(
        [np.arcsinh(x), y, x / (1 + np.abs(x)), np.tanh(y)], axis=-1
    ).astype("f")


def softmax(z, axis=-1):
    p = np.exp(z - z.max(axis, keepdims=True))
    return p / p.sum(axis, keepdims=True)


def forward(p, f):
    # Six learned queries attend over an unordered set of measurements.
    h = np.tanh(f @ p["W"] + p["b"])
    a = softmax(h @ p["Q"], 1)
    pool = (a.transpose(0, 2, 1) @ h).reshape(len(f), -1)
    state = np.tanh(pool @ p["V"] + p["c"])
    logits = (state @ p["O"] + p["d"]).reshape(-1, DEPTH, VOCAB)
    return (h, a, pool, state, softmax(logits))


@lru_cache(maxsize=1)
def weights():
    with np.load(
        io.BytesIO(files("rinko").joinpath("programs.npz").read_bytes()),
        allow_pickle=False,
    ) as obj:
        return dict(obj)


def codes(n=DEPTH):
    for size in range(n + 1):
        for seq in itertools.product(OPS, repeat=size):
            if seq and seq[0] in ("div", "minus", "plus", "mul"):
                continue
            if any(
                (a, b)
                in (
                    ("inv", "inv"),
                    ("inc", "dec"),
                    ("dec", "inc"),
                    ("sqrt", "sq"),
                    ("div", "mul"),
                    ("mul", "div"),
                    ("plus", "minus"),
                    ("minus", "plus"),
                )
                for a, b in zip(seq, seq[1:])
            ):
                continue
            yield seq


def label(code):
    return [OPS.index(t) + 1 for t in code] + [0] * (DEPTH - len(code))


@lru_cache(maxsize=1)
def space():
    c = tuple(codes())
    return c, np.array([label(seq) for seq in c])


def decode(x, y):
    _, _, _, state, p = forward(weights(), features(x[None], y[None]))
    choices, ix = space()
    # Parallel slot likelihood including the first stop, without padding.
    ll = np.log(p[0] + 1e-20)[np.arange(DEPTH), ix]
    mask = np.column_stack([np.ones(len(ix)), ix[:, :-1] > 0])
    score = (mask * ll).sum(1)
    order = np.argsort(-score, kind="stable")
    return state[0].astype(float), [choices[i] for i in order]


def forecast(x, y, grid):
    p = weights()
    state = forward(p, features(x[None], y[None]))[3]
    inputs = np.column_stack([np.repeat(state, len(grid), axis=0), np.arcsinh(grid)])
    return (np.tanh(inputs @ p["U"] + p["e"]) @ p["R"]).ravel() * y.std() + y.mean()
