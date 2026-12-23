"""Paired validation on the same frozen equations. No identification or refitting."""

import numpy as np
from . import rollout
from .records import fingerprint
from .projection import score, coordinates
from .cost import measured


@measured("validation")
def paired(state, t, x, start, stop, *, frozen=None):
    """Score one-step (observed inputs) and free roll (only two initial rows)."""
    names = state["names"]
    programs = state["programs"]
    model_id = fingerprint(programs)
    if model_id != state["model_id"] or not 2 <= start < stop <= len(t):
        raise ValueError("缺少独立验证区间或公式版本不一致。")
    dt = np.diff(t[start - 2 : stop])
    funcs = [programs[k] for k in names]
    if frozen is None:
        free = rollout.predict(funcs, x[start - 2 : start], dt)
    else:
        if frozen["model_id"] != model_id or not np.array_equal(
            frozen["initial"], x[start - 2 : start]
        ):
            raise ValueError("预测与记录的公式或起点不一致。")
        free = frozen
    observations = x[start:stop]
    length = stop - start
    rows = []
    failure = None
    for i in range(length):
        result = rollout.predict(funcs, x[start - 2 + i : start + i], dt[i : i + 2])
        if not result["rows"]:
            failure = dict(step=i + 1, reason=result["diagnostics"]["reason"])
            break
        rows.append(result["rows"][0])
    scale = np.maximum(x[:start].std(axis=0), 1.0e-10)

    def trial(pred):
        return dict(rows=pred, **score(pred, observations, names, scale))

    return dict(
        model_id=model_id,
        columns=names,
        steps=length,
        times=t[start:stop].tolist(),
        initial=x[start - 2 : start].tolist(),
        actual=observations.tolist(),
        single=trial(rows),
        single_failure=failure,
        free=trial(free["rows"][:length]),
        diagnostics=free["diagnostics"],
        persistence=score(
            np.tile(x[start - 1], (length, 1)), observations, names, scale
        ),
    )


def history(table, state, requested=None):
    cut = state.get("holdout_start")
    if not cut:
        return None
    t, x = coordinates(table, state)
    stop = state["fit_rows"]
    start = max(cut, stop - min(128, requested or 128))
    if start < 2 or start >= stop:
        return None
    out = paired(state, t, x, start, stop)
    out.update(scope="拟合时未使用的原始末段", holdout_rows=stop - cut)
    return out
