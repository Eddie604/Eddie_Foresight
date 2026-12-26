"""Context-local ablations. No global mutable research settings."""

from contextlib import contextmanager
from contextvars import ContextVar

_flags = ContextVar(
    "math_switches",
    default={
        "evolution": True,
        "ablation": True,
        "representation": True,
        "constraints": True,
        "transfer": True,
    },
)


def enabled(name):
    return _flags.get()[name]


@contextmanager
def switches(**changes):
    if changes.keys() - _flags.get().keys() or not all(
        type(v) is bool for v in changes.values()
    ):
        raise ValueError("unknown ablation")
    token = _flags.set({**_flags.get(), **changes})
    try:
        yield
    finally:
        _flags.reset(token)
