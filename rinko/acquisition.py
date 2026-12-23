"""Fixed 40-measurement study. Separate information for fitting and veto."""

from time import perf_counter, process_time

import numpy as np

from .response_rules import _draw, evolve, predict, _rmse


def pooled(
    x,
    y,
    *,
    oracle,
    bounds,
    epsilon,
    acquisition,
    query_cost=0.0005,
    fit_cost=0.00001,
    budget=384,
    memory=(),
    policy="adaptive",
):
    """Use 24 labels for development and 16 only for checking a frozen rule.

    'coverage' samples the allowed rectangle by Latin hypercube. 'uniform'
    uses independent random points with the same development and veto split.
    Neither arm turns passive data into an intervention.
    """
    start, cpu = perf_counter(), process_time()
    x, y = np.asarray(x, float), np.asarray(y, float)
    box = np.asarray(bounds, float).T
    if (
        acquisition not in ("coverage", "uniform")
        or not callable(oracle)
        or box.shape != (2, 2)
        or not np.isfinite(box).all()
        or (box[1] <= box[0]).any()
        or policy != "adaptive"
        or epsilon is None
        or not np.isfinite(epsilon)
        or epsilon < 0
    ):
        raise ValueError("分组测量需要两组有效干预范围、显式仪器和非负有限误差界。")
    # Run validation before spending any measurement budget.
    evolve(
        x,
        y,
        policy="base",
        budget=budget,
        epsilon=epsilon,
        query_cost=query_cost,
        fit_cost=fit_cost,
    )
    rng = np.random.default_rng(819831)
    p, q = rng.uniform(*box, size=(2, 2))
    corners = np.array([p, [p[0], q[1]], [q[0], p[1]], q])
    if acquisition == "coverage":
        u = np.column_stack([rng.permutation(20) for _ in range(2)])
        points = box[0] + (box[1] - box[0]) * (u + rng.random((20, 2))) / 20
    else:
        points = rng.uniform(*box, size=(20, 2))
    points = np.vstack((corners, points))
    response = _draw(oracle, points, y.shape[1])
    delta = response[0] - response[1] - response[2] + response[3]
    margin = float(32 * np.finfo(float).eps * max(1.0, np.max(abs(response[:4]))))
    witness = bool(np.max(abs(delta)) > 4 * epsilon + margin)
    # The original last sixth remains entirely outside structure selection.
    # Prepend the extra samples; mix only the pre-reserved development block.
    n = len(x) + len(points)
    cut = n - n // 6
    rng = np.random.default_rng(33229)
    idx = np.r_[rng.permutation(cut), np.arange(cut, n)]
    model = evolve(
        np.vstack((points, x))[idx],
        np.vstack((response, y))[idx],
        memory=memory,
        budget=budget,
        epsilon=epsilon,
        query_cost=query_cost,
        fit_cost=fit_cost,
    )
    model.update(
        acquisition=acquisition,
        queries=40,
        diagnosis="additive_refuted" if witness else "inconclusive",
        probes=[
            dict(
                corners=corners.tolist(),
                observed=response[:4].tolist(),
                difference=delta.tolist(),
                margin=margin,
                witness=witness,
            )
        ],
    )
    model["domain"]["intervention_bounds"] = np.asarray(bounds).tolist()
    pool = rng.uniform(*box, size=(136, 2))
    base = model["baseline"]
    gap = np.linalg.norm(predict(model, pool[8:]) - predict(base, pool[8:]), axis=1)
    test = np.vstack((pool[:8], pool[8:][np.argsort(-gap)[:8]]))
    labels = _draw(oracle, test, y.shape[1])
    model["experiments"] = [
        dict(role="pooled_development", x=points.tolist(), y=response.tolist()),
        dict(role="external_veto", x=test.tolist(), y=labels.tolist()),
    ]
    veto = []
    for tag, segment in (("fresh", slice(8)), ("disagreement", slice(8, None))):
        prior = _rmse(predict(base, test[segment]), labels[segment])
        loss = _rmse(predict(model, test[segment]), labels[segment])
        model["validation"][tag] = dict(baseline=prior, candidate=loss)
        if model["rule"] and (
            not np.isfinite(loss) or loss >= prior * (0.95 - query_cost * 40)
        ):
            veto.append(tag)
    if veto:
        model.update(base, decision="rolled_back", vetoes=veto)
        model.pop("generator", None)
    model["cost"].update(
        queries=40,
        elapsed_ms=(perf_counter() - start) * 1000,
        cpu_ms=(process_time() - cpu) * 1000,
        decision_weight=query_cost * 40 + fit_cost * model["attempts"],
    )
    return model
