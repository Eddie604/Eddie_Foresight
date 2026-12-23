"""Per request exclusive wall-clock attribution, including nested operations."""

from contextvars import ContextVar
from contextlib import contextmanager
from time import perf_counter, process_time
from functools import wraps

_active = ContextVar("research_phases", default=None)


@contextmanager
def meter():
    phases = {}
    token = _active.set([phases, "other", perf_counter()])
    start = process_time()
    result = {}
    try:
        yield result
    finally:
        _switch("done")
        _active.reset(token)
        result.update(
            phases_ms={k: round(1000 * v, 4) for k, v in phases.items()},
            cpu_ms=round(1000 * (process_time() - start), 3),
        )


def _switch(key):
    record = _active.get()
    if record is None:
        return None
    totals, old, start = record
    now = perf_counter()
    totals[old] = totals.get(old, 0.0) + now - start
    record[1:] = [key, now]
    return old


def timed(phase, call, *args, **kwargs):
    old = _switch(phase)
    try:
        return call(*args, **kwargs)
    finally:
        if old is not None:
            _switch(old)


def measured(phase):
    def wrap(call):
        @wraps(call)
        def run(*args, **kwargs):
            return timed(phase, call, *args, **kwargs)

        return run

    return wrap
