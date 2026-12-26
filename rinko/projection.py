"""Forecasting and validation kernels. No text generation or access to dialogue history."""

import numpy as np
from .cost import measured, timed
from . import rollout, shared_dynamics
from .discovery_table import compete
from .records import fingerprint
from .kernel import identity


def coordinates(table, state):
    i = state["time"]
    names = state["names"]
    t = (
        np.arange(len(table.data), dtype=float)
        if i is None
        else table.data[:, table.names.index(i)]
    )
    x = table.data[:, [table.names.index(key) for key in names]]
    return t, x


@measured("search")
def fit_discrete(t, x, names, library):
    """Backtest only: rerun the original selection pipeline on a strict prefix."""
    dt = np.diff(t)
    features = np.column_stack((x[1:-1], np.diff(x[:-1], axis=0) / dt[:-1, None]))
    keys = [f"{s}[i]" for s in names] + [f"上一步变化率({s})" for s in names]
    return [
        compete(
            features,
            keys,
            x[2:, j],
            x[1:-1, j],
            step=dt[1:],
            offset=x[1:-1, j],
            programs=library,
        )["program"]
        for j in range(x.shape[1])
    ]


@measured("rollout")
def project(state, initial, intervals, t0, *, modified=False, repaired=False):
    names = state["names"]
    if modified:
        model = state["continuous"]
        out = shared_dynamics.simulate(model, initial, intervals)
    else:
        model = state["repaired"] if repaired else state["programs"]
        missing = [k for k in names if k not in model]
        if missing:
            raise ValueError(f"缺少 {', '.join(missing)} 的更新方程，无法联合递推。")
        out = rollout.predict([model[k] for k in names], initial, intervals)
    times = t0 + np.cumsum(intervals[1 : len(out["rows"]) + 1])
    if not np.isfinite(times).all() or np.any(np.diff(np.r_[t0, times]) <= 0):
        raise ValueError("未来时刻无法按指定精度递增。")
    out.update(
        times=times.tolist(),
        columns=names,
        requested=len(intervals) - 1,
        source="continuous" if modified else "repaired" if repaired else "discrete",
        model_id=identity(model) if modified else fingerprint(model),
        origin=float(t0),
        initial=initial.tolist(),
        initial_dt=float(intervals[0]),
        dt=float(intervals[1]) if min(intervals[1:]) == max(intervals[1:]) else None,
        intervals=list(intervals[1:]),
    )
    return out


def ar2(x, h):
    u = np.column_stack((np.ones(len(x) - 2), x[1:-1], x[:-2]))
    w = np.linalg.lstsq(u, x[2:], rcond=1e-9)[0]
    a, b = x[-2:]
    rows = []
    for _ in range(h):
        a, b = b, np.r_[1.0, b, a] @ w
        if not np.isfinite(b).all() or abs(b).max() > 1e12:
            break
        rows.append(b.tolist())
    return rows


def score(rows, truth, names, scale):
    if len(rows) != len(truth):
        return dict(status="incomplete", completed=len(rows))
    delta = np.asarray(rows) - truth
    rmse = np.sqrt(np.mean(delta**2, axis=0))
    return dict(
        status="scored",
        rmse=dict(zip(names, rmse.tolist())),
        normalized=float(np.sqrt(np.mean((delta / scale) ** 2))),
    )


@measured("validation")
def compare(table, state, h):
    """All strategies see the same prefix, two seed positions and timestamp grid."""
    t, x = coordinates(table, state)
    n = len(t)
    names = state["names"]
    h = min(h, n - 12)
    if h < 2:
        raise ValueError("历史样本不足以独立比较。")
    cut = n - h
    seed = x[cut - 2 : cut]
    intervals = np.diff(t[cut - 2 :])
    model = fit_discrete(t[:cut], x[:cut], names, state["library"])
    before = rollout.predict(model, seed, intervals)
    derived = timed(
        "construction",
        shared_dynamics.discover,
        t[:cut],
        x[:cut],
        names,
        hints=state.get("search_prior", {}).get("hints", []),
    )
    after = shared_dynamics.simulate(derived, seed, intervals)
    scale = np.maximum(x[:cut].std(0), 1.0e-10)
    trials = {
        "original": before["rows"],
        "modified": after["rows"],
        "linear_ar2": ar2(x[:cut], h),
        "persistence": np.tile(seed[-1], (h, 1)),
    }
    scores = {k: score(v, x[cut:], names, scale) for k, v in trials.items()}
    old = scores["original"].get("normalized")
    new = scores["modified"].get("normalized")
    preferred = (
        "modified" if new is not None and (old is None or new < old) else "original"
    )
    if new is None and old is None:
        preferred = "neither"
    return dict(
        prefix_rows=cut,
        steps=h,
        scope="历史前缀重新选模，末段自由推演；不等于未知未来误差",
        scores=scores,
        preferred=preferred,
        original_id=fingerprint(dict(zip(names, model))),
        modified_id=identity(derived),
        start_time=float(t[cut]),
        end_time=float(t[-1]),
        original_status=before["status"],
        modified_status=after["status"],
    )


@measured("validation")
def feedback(table, state, old_table):
    """Score strictly aligned, newly arrived labels against frozen predictions."""
    forecasts = state.get("pending", {})
    if not forecasts or not table.explicit_names:
        return
    clock = state.get("time")
    if (
        not clock
        or clock not in table.names
        or not set(state["names"]).issubset(table.names)
    ):
        return
    t, x = coordinates(table, state)
    if not np.all(np.diff(t) > 0):
        return
    _, seen = coordinates(old_table, state)
    scores = {}
    for k, f in forecasts.items():
        if len(t) > len(f["times"]) and f["status"] != "complete":
            scores[k] = dict(status="incomplete", completed=len(f["times"]))
            continue
        if len(t) > len(f["times"]) or not np.allclose(
            t, f["times"][: len(t)], atol=1e-8, rtol=0
        ):
            return
        scores[k] = score(
            f["rows"][: len(t)], x, state["names"], np.maximum(seen.std(0), 1e-10)
        )
    complete = [k for k, v in scores.items() if v["status"] == "scored"]
    if not complete:
        return
    best = min(complete, key=lambda k: scores[k]["normalized"])
    report = dict(n=len(t), scores=scores, best=best)
    if "original" in forecasts:
        from .validation import paired

        old_t, _ = coordinates(old_table, state)
        report["paired"] = paired(
            state,
            np.r_[old_t, t],
            np.vstack((seen, x)),
            len(old_t),
            len(old_t) + len(t),
            frozen=forecasts["original"],
        )
    return report
