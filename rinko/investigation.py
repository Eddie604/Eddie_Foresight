"""Sequential experiments on a bounded, directly measurable two-input response.

A plan contains only predictions made before the next measurements. No test
coordinates are supplied to the design. A query is graded, then recycled.
"""

from copy import deepcopy
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_solve

from . import productions, response_space as rs
from .records import fingerprint

METHODS = ("adaptive", "random", "coverage", "fixed", "no_rules")
BATCH = 8


def _data(x, y, minimum):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (
        x.ndim != 2
        or x.shape[1] != 2
        or y.ndim != 2
        or len(x) != len(y)
        or not minimum <= len(x) <= 384
        or not 1 <= y.shape[1] <= 32
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.max(abs(y)) > 1e30
    ):
        raise ValueError("需要两列输入和逐行对应的有限响应，最多 32 个输出。")
    return x, y


def start(
    x,
    y,
    *,
    bounds,
    epsilon=0.0,
    acquisition="adaptive",
    seed=0,
    queries=40,
    memory=None,
):
    x, y = _data(x, y, 20)
    b = np.asarray(bounds, float)
    if (
        b.shape != (2, 2)
        or not np.isfinite(b).all()
        or np.max(abs(b)) > 1e30
        or np.any(b[:, 0] >= b[:, 1])
        or (x < b[:, 0]).any()
        or (x > b[:, 1]).any()
    ):
        raise ValueError("请给出两轴各自的有限实验范围，并包含已有观测。")
    if (
        not isinstance(epsilon, (int, float, np.floating))
        or not np.isfinite(epsilon)
        or not 0 <= epsilon <= 1e30
        or acquisition not in METHODS
        or type(queries) is not int
        or not 0 <= queries <= 128
        or len(x) + queries > 384
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError(
            "误差界、策略、种子或预算无效。总样本最多384行，最多补测128次。"
        )
    return dict(
        engine="sequential",
        x=x.tolist(),
        y=y.tolist(),
        bounds=b.tolist(),
        epsilon=float(epsilon),
        acquisition=acquisition,
        seed=seed,
        initial=len(x),
        queries=0,
        budget=queries,
        history=[],
        memory=deepcopy(memory or {}),
        parents=[],
        losses=[],
    )


def _normalize(bounds, x):
    b = np.asarray(bounds)
    return 2 * (x - b[:, 0]) / (b[:, 1] - b[:, 0]) - 1


def predict(model, x):
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("需要两列有限输入。")
    m = model["model"]
    z = _normalize(model["bounds"], x)
    fallback = rs.run_kernel(m["smooth"], z)
    if any(m["use_expression"]):
        symbolic = rs.run_symbolic(m["symbolic"], z)
        # For extrapolation, guard against cancellation between large terms
        # that appeared equivalent throughout the observed rectangle.
        outside = (abs(z) > 1).any(1)[:, None]
        explosive = abs(symbolic - fallback) > 3 * (
            np.asarray(m["amplitude"]) + abs(fallback)
        )
        fallback = np.where(
            np.asarray(m["use_expression"]) & ~(outside & explosive), symbolic, fallback
        )
    result = m["center"] + fallback * np.asarray(m["scale"])
    if not np.isfinite(result).all():
        raise ValueError("外推不稳定。")
    return result


def _round_rng(state, stream):
    return np.random.default_rng([state["seed"], len(state["history"]), stream])


def _diagnose(state, z, noise, trial, w, sym_loss, sy):
    residual = sum(t[3] * weight for t, weight in zip(trial, w))
    err = np.mean(residual**2, axis=0)
    s = np.linalg.svd(z - z.mean(0), compute_uv=False)
    ratio = float(s[-1] / max(s[0], 1e-12))
    rank = int(np.linalg.matrix_rank(np.column_stack((np.ones(len(z)), z))))
    last = state["history"][-1] if state["history"] else {}
    surprise = float(last.get("innovation", 0))
    uncertainty = float(np.mean(1 - np.max(w, axis=0)))
    if ratio < 0.25 or rank < 3:
        need = "输入方向缺少独立变化"
    elif np.all(err <= noise * 2):
        need = "当前误差接近数值或测量下限，检查未覆盖区域"
    elif surprise > 2:
        need = "新测量偏离原预测，复查高残差区域"
    elif np.any(sym_loss > 4 * err):
        need = "符号表示的交叉验证误差较高，区分候选结构"
    elif uncertainty > 0.45:
        need = "多个平滑尺度仍难区分"
    else:
        need = "降低允许范围内的整体预测不确定性"
    return dict(
        need=need,
        rank=rank,
        axis_ratio=ratio,
        previous_surprise=surprise,
        ambiguity=uncertainty,
        kernel_loo_mse=err.tolist(),
        expression_cv_mse=sym_loss.tolist(),
        noise_floor=noise.tolist(),
        operators=len(sy["expr"]) - 2,
    )


def _choose(state, z, trial, w, noise, diag, count):
    """Optimize posterior variance reduction over a sampled design domain.

    Mix uncertainty in length scale with the conditional variance within each
    model. Update the covariance after every pick to avoid near-duplicate tests.
    """
    method = state["acquisition"]
    rng = _round_rng(state, 42)
    if method == "random":
        return rng.uniform(-1, 1, (count, 2)), dict(method="uniform")
    if method == "coverage":
        n = state["budget"]
        r = np.random.default_rng([state["seed"], 829])
        grid = (
            np.column_stack([r.permutation(n) for _ in range(2)]) + r.random((n, 2))
        ) / n
        return 2 * grid[state["queries"] : state["queries"] + count] - 1, dict(
            method="latin_hypercube"
        )
    # Only the permitted intervention rectangle is used. Boundary prototypes
    # represent support extremes, without any access to evaluation coordinates.
    axis = np.linspace(-1, 1, 17)
    pool = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    pool = np.clip(
        pool + rng.uniform(-0.045, 0.045, pool.shape) * (abs(pool) < 1), -1, 1
    )
    d = cdist(pool, z)
    ids = np.argsort(-w.mean(1))[:3]
    weight = w.mean(1)[ids]
    weight /= weight.sum()
    cov = np.zeros((len(pool), len(pool)))
    paths = []
    for i, v in zip(ids, weight):
        scale, alpha, _, _, factor = trial[i]
        cross = rs.kernel(pool, z, scale)
        post = rs.kernel(pool, pool, scale) - cross @ cho_solve(
            factor, cross.T, check_finite=False
        )
        cov += v * (post + post.T) * 0.5
        paths.append(cross @ alpha)
    paths = np.array(paths)
    delta = paths - np.average(paths, axis=0, weights=weight)
    disagreement = np.average(np.mean(delta**2, axis=2), axis=0, weights=weight)
    # A competitive new expression can direct its own falsification. Bound
    # its leverage when a single extrapolating term becomes very large.
    symbolic = rs.run_symbolic(state["model"]["symbolic"], pool)
    reliability = np.minimum(
        1,
        (np.asarray(diag["kernel_loo_mse"]) + noise)
        / (np.asarray(diag["expression_cv_mse"]) + noise),
    )
    conflict = np.average(paths, axis=0, weights=weight) - symbolic
    disagreement += np.mean(np.minimum(conflict**2, 1) * reliability, axis=1)
    # Previously surprising measurements can attract follow-up experiments.
    hotspot = np.zeros(len(pool))
    if state["history"]:
        last = state["history"][-1]
        errors = np.array(last["row_error"])
        if errors.max() > 0:
            hotspot = np.exp(-(d[:, -len(errors) :] ** 2) / 0.08) @ (
                errors / errors.sum()
            )

    def relative(a):
        return a / max(float(np.max(a)), 1e-15)

    target = (
        1
        + 0.35 * relative(disagreement)
        + min(2, diag["previous_surprise"] * 0.3) * hotspot
    )
    target /= target.sum()
    distance = d.min(1)
    # Retain a rough prior so that an overconfident smooth surrogate cannot
    # erase the value of geometric coverage in a data gap.
    nugget = float(np.median(noise))
    variance = np.maximum(0, np.diag(cov))
    rough = np.exp(-cdist(pool, pool, "sqeuclidean") / 0.12)
    cov += (
        rough
        * np.outer(distance, distance)
        * max(0.001, float(np.max(variance)) * 0.01)
    )
    chosen = []
    evidence = []
    for _ in range(count):
        denom = np.maximum(np.diag(cov), 0) + nugget
        gain = (target @ (cov * cov)) / denom
        missing = relative(distance) ** 2
        # Extra coverage under rank deficiency. Measure only distinct points.
        priority = (
            relative(gain) + (0.18 + 0.45 * max(0, 0.5 - diag["axis_ratio"])) * missing
        )
        priority[distance < 1e-8] = -np.inf
        i = int(priority.argmax())
        if not np.isfinite(priority[i]):
            raise ValueError("试验范围内没有足够的不同测点。")
        chosen.append(i)
        evidence.append(
            dict(
                variance_reduction=float(gain[i]),
                distance=float(distance[i]),
                disagreement=float(disagreement[i]),
                local_error=float(hotspot[i]),
            )
        )
        c = cov[:, i].copy()
        cov -= np.outer(c, c) / denom[i]
        distance = np.minimum(distance, np.linalg.norm(pool - pool[i], axis=1))
    return pool[chosen], dict(method="integrated_variance", picks=evidence)


def plan(previous):
    """Plan or finalize without querying. All inputs to the next operator are JSON."""
    if previous.get("pending"):
        raise ValueError("上一批实验仍需先评分。")
    state = deepcopy(previous)
    x, y = _data(state["x"], state["y"], 20)
    z = _normalize(state["bounds"], x)
    center = y.mean(0)
    scale = np.maximum(y.std(0), max(state["epsilon"], 1e-9))
    normalized = (y - center) / scale
    noise = np.clip((state["epsilon"] / scale) ** 2 / 3 + 1e-9, 1e-9, 0.5)
    trial, w = rs.kernel_fit(z, normalized, float(np.median(noise)))
    parents = state["parents"]
    method = state["acquisition"]
    rules = (
        productions.proposals(state["memory"], parents + [0, 1], limit=24)
        if method not in ("fixed", "no_rules")
        else []
    )
    space = (
        rs.build_space(z, normalized, parents, rules)
        if method != "fixed"
        else [dict(expr=rs.tree(e), parent=None, id=None) for e in rs.seed_trees()]
    )
    fold = _round_rng(state, 11).permutation(len(x)) % 4
    sy, sym_loss, active = rs.symbolic(z, normalized, space, fold, noise)
    diag = _diagnose(state, z, noise, trial, w, sym_loss, sy)
    k_loss = np.asarray(diag["kernel_loo_mse"])
    # Future scores may block an attractive in-sample expression. Both models
    # can be revised using every scored observation in subsequent rounds.
    use = sym_loss + noise * 0.1 < 0.92 * k_loss
    if state["losses"]:
        prior = np.mean(state["losses"][-2:], axis=0)
        use &= (prior[1] <= 1.5 * prior[0] + 4 * noise) | (sym_loss < noise * 1.5)
    state["model"] = dict(
        amplitude=np.max(abs(normalized), axis=0).tolist(),
        center=center.tolist(),
        scale=scale.tolist(),
        smooth=rs.compact_kernel(z, trial, w),
        symbolic=sy,
        use_expression=use.tolist(),
    )
    diag.update(
        scored_candidates=len(space),
        generated=len(rules),
        applied=sum(p.get("id") is not None for p in active),
        deployed_rule_features=sum(
            e.get("id") is not None
            and bool(np.any(abs(np.asarray(sy["coef"][i + 3])[use]) > 1e-10))
            for i, e in enumerate(active)
        ),
        use_expression=use.tolist(),
        fitted_rows=len(x),
    )
    state["diagnosis"] = diag
    count = min(BATCH, state["budget"] - state["queries"])
    if count <= 0:
        state["stats"] = dict(
            queries=state["queries"],
            fitted=len(x),
            rounds=len(state["history"]),
            symbolic_channels=sum(use.tolist()),
            vetoes=state["memory"].get("vetoes", 0),
            hits=state["memory"].get("hits", 0),
            final_rule_features=diag["applied"],
            deployed_rule_features=diag["deployed_rule_features"],
            generated=sum(r["diagnosis"]["generated"] for r in state["history"])
            + len(rules),
            applied=sum(r["diagnosis"]["applied"] for r in state["history"])
            + diag["applied"],
            templates=productions.summary(state["memory"]).get("active", 0),
            retired=productions.summary(state["memory"]).get("retired", 0),
        )
        return state
    pool, design = _choose(state, z, trial, w, noise, diag, count)
    box = np.asarray(state["bounds"])
    points = np.clip(
        box[:, 0] + (pool + 1) * 0.5 * (box[:, 1] - box[:, 0]), box[:, 0], box[:, 1]
    )
    if len(np.unique(points, axis=0)) != count or np.any(cdist(points, x).min(1) == 0):
        raise ValueError("实验点重复或输入精度不足。")
    pool = _normalize(state["bounds"], points)
    forecast = predict(state, points)
    pending = dict(
        x=points.tolist(),
        forecast=forecast.tolist(),
        design=design,
        smooth=(
            center + scale * rs.run_kernel(state["model"]["smooth"], pool)
        ).tolist(),
        symbolic=(center + scale * rs.run_symbolic(sy, pool)).tolist(),
        probes=rs.probes(z, normalized, active, rules[:12]),
        selected=active,
    )
    state["pending"] = pending
    return state


def observe(previous, y):
    """Frozen prediction first, then evidence update, then sample admission."""
    if not previous.get("pending"):
        raise ValueError("没有待评估的实验。")
    state = deepcopy(previous)
    p = state.pop("pending")
    x, y = _data(p["x"], y, 1)
    if y.shape != np.shape(p["forecast"]):
        raise ValueError("实测响应与本轮预测不对应。")
    scale = np.asarray(state["model"]["scale"])
    err = (p["forecast"] - y) / scale
    losses = [
        np.mean(((p[k] - y) / scale) ** 2, axis=0).tolist()
        for k in ("smooth", "symbolic")
    ]
    diag = state["diagnosis"]
    expected = np.maximum(diag["kernel_loo_mse"], diag["noise_floor"])
    innovation = float(np.sqrt(np.mean(err**2 / expected)))
    observations = rs.evaluate_probes(
        p["probes"],
        _normalize(state["bounds"], x),
        (y - state["model"]["center"]) / scale,
        float(np.mean(diag["noise_floor"])),
    )
    state["losses"].append(losses)
    before = productions.summary(state["memory"])
    if state["acquisition"] not in ("fixed", "no_rules"):
        state["memory"] = productions.update(state["memory"], observations)
    after = productions.summary(state["memory"])
    # Reject failing edits from the immediate parent set; archive their scores.
    wins = [o for o in observations if o["reward"] > 0]
    state["parents"] = [o["expr"] for o in sorted(wins, key=lambda o: -o["reward"])[:8]]
    state["history"].append(
        dict(
            diagnosis=diag,
            design=p["design"],
            x=p["x"],
            forecast=p["forecast"],
            y=y.tolist(),
            rmse=np.sqrt(np.mean((p["forecast"] - y) ** 2, axis=0)).tolist(),
            innovation=innovation,
            row_error=np.linalg.norm(err, axis=1).tolist(),
            changes=observations,
            new_rules=[
                r
                for r in after["rules"]
                if r["active"]
                and r["id"] not in {q["id"] for q in before["rules"] if q["active"]}
            ],
            vetoed=[
                r["id"]
                for r in after["rules"]
                if r["last_veto"] == after["rounds"] and r["last_veto"] > 0
            ],
            active_before=before.get("active", 0),
            active_after=after.get("active", 0),
            forecast_id=fingerprint([p["x"], p["forecast"]]),
        )
    )
    state["queries"] += len(x)
    state["x"].extend(p["x"])
    state["y"].extend(y.tolist())
    return state


def investigate(x, y, *, oracle=None, **options):
    """No callable means an unexecuted proposal. No file/network/tool access."""
    begin = perf_counter()
    state = plan(start(x, y, **options))
    while oracle is not None and state.get("pending"):
        values = [
            np.asarray(oracle(float(a), float(b)), float).copy()
            for a, b in state["pending"]["x"]
        ]
        state = plan(observe(state, values))
    state["elapsed_ms"] = round((perf_counter() - begin) * 1000, 3)
    return state
