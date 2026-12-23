"""Schema-aware research decisions, separate from the short dialogue classifier."""

import re
import numpy as np

from .discovery_table import compete, invariant
from .observations import CLOCK, TEMPORAL
from .flow_check import flow_check


def _target(names, task):
    for i in sorted(range(len(names)), key=lambda j: -len(names[j])):
        key = re.escape(names[i])
        if re.search(
            r"(?:预测|解释|估计|目标|因变量|拟合|predict|target)\s*(?:为|是|=|:)?\s*"
            + key
            + r"(?![a-zA-Z0-9_])",
            task,
            re.I,
        ):
            return i
    return None


def _plan(table, request):
    x = table.data
    goal = request + " " + table.goal
    clock = next((i for i, name in enumerate(table.names) if CLOCK.match(name)), None)
    target = _target(table.names, request)
    if target is None:
        target = _target(table.names, table.goal)
    reasoning = []
    temporal = bool(TEMPORAL.search(goal)) or clock is not None or x.shape[1] == 1
    if x.shape[1] >= 2 and re.search("静态|同一时刻|横截面|忽略时间|当作自变量", goal):
        return (
            False,
            None,
            target if target is not None else x.shape[1] - 1,
            ["按要求分析同一行变量之间的关系"],
        )
    if clock is not None:
        reasoning.append(f"表头将 {table.names[clock]} 标为时间")
    elif (
        x.shape[1] >= 3
        and not table.explicit_names
        and np.all(np.diff(x[:, 0]) > 0)
        and target is None
    ):
        temporal = True
        clock = 0
        reasoning.append("无表头，暂把严格递增的首列当时间")
    elif (
        x.shape[1] == 2
        and temporal
        and not table.explicit_names
        and np.all(np.diff(x[:, 0]) > 0)
        and not re.search("双变量|两个变量|两路|两通道", goal)
    ):
        clock = 0
        reasoning.append("根据问题和递增顺序暂把首列当时间")
    if temporal and clock is None:
        reasoning.append("没有明确时间列，使用采样序号，实际时间尺度未知")
    if not temporal:
        if target is None:
            target = x.shape[1] - 1
            reasoning.append("未指定因变量，暂将末列当作预测目标")
        else:
            reasoning.append("按研究问题选择目标变量")
    return temporal, clock, target, reasoning


def study(table, request="", memory=()):
    from .dialogue_model import infer

    hint = infer(request or table.goal, "多变量观测，研究数据")
    programs = list(dict.fromkeys(list(memory) + hint["proposals"][:4]))[:8]
    data = table.data
    n, d = data.shape
    names = table.names
    temporal, clock, target, steps = _plan(table, request)
    indices = [i for i in range(d) if i != clock]
    if not indices:
        raise ValueError("只有时间列，没有观测变量。")
    t = data[:, clock] if clock is not None else np.arange(n, dtype=float)
    values = data[:, indices]
    fields = [names[i] for i in indices]
    evidence = dict(
        columns=names,
        layout=table.layout,
        goal=request or table.goal,
        mode="dynamics" if temporal else "regression",
        time=names[clock] if clock is not None else None,
        summary={
            key: dict(min=float(v.min()), max=float(v.max()), mean=float(v.mean()))
            for key, v in zip(names, data.T)
        },
    )
    evidence["generated_programs"] = programs
    metrics = dict(rows=n, columns=d)
    opening = f"读到 {n} 行、{d} 列观测。" + "。".join(steps) + "。"

    def answer(s):
        return dict(
            kind="observations",
            answer=opening + s,
            evidence=evidence,
            steps=steps,
            metrics=metrics,
        )

    if temporal and np.any(np.diff(t) <= 0):
        k = int(np.flatnonzero(np.diff(t) <= 0)[0])
        evidence["invalid_time_rows"] = [k + 1, k + 2]
        return answer(
            f"第 {k + 1}、{k + 2} 条时间重复或逆序。我保留了原始顺序。它们是重复测量还是两段独立实验？"
        )
    if n < 10:
        if n >= 3 and d == 2 and not temporal and len(set(data[:, 1 - target])) == n:
            from .hypotheses import investigate

            case = investigate(data[:, [1 - target, target]].tolist(), [], [])
            evidence["exploration"] = case
            return answer(
                f"用 x 代表 {names[1 - target]}，初步候选是 {names[target]} = {case['candidates'][0]['formula']}。尚未独立验证。建议在 x={case['query']:.9g} 补测。"
            )
        return answer(
            "样本还不够分别用于构造、选模和独立检验。已列出各列统计，请补充同一实验的后续观测。"
        )
    models = {}
    evidence["models"] = models
    lines = []
    if temporal:
        step = np.diff(t)
        if not np.isfinite(step).all() or step.min() < 1e-20:
            return answer("时间间隔太小，差分计算不稳定。请检查时间单位。")
        evidence["interval"] = dict(min=float(min(step)), max=float(max(step)))
        features = values[1:-1]
        velocity = (values[1:-1] - values[:-2]) / step[:-1, None]
        # Lagged differences make hidden velocities accessible without future inputs.
        x = np.column_stack((features, velocity))
        keys = [f"{s}[i]" for s in fields] + [f"上一步变化率({s})" for s in fields]
        chosen = (
            [indices.index(target)] if target in indices else list(range(len(fields)))
        )
        steps.append("用当前状态和上一段变化率构造新项，预测下一段的平均变化率")
        for j in chosen:
            key = fields[j]
            r = compete(
                x,
                keys,
                values[2:, j],
                features[:, j],
                step=step[1:],
                offset=features[:, j],
                programs=programs,
            )
            r["worst"]["row"] = r["worst"].pop("index") + 3
            r["equation"] = f"{key}[i+1] ≈ {key}[i] + Δt × ({r['rhs']})"
            models[key] = r
        flow = flow_check(t, values, fields)
        evidence["flow"] = flow
        if flow["status"] in ("supported", "failed"):
            verdict = "通过" if flow["status"] == "supported" else "未通过"
            lines.append(
                f"另一个连续模型从单一初值向前推演 {flow['steps']} 步，归一化误差 {flow['normalized_rmse']:.5g}，保持初值的误差 {flow['baseline']:.5g}，{verdict}检验。"
            )
            if flow["status"] == "supported" and len(fields) <= 3:
                lines.append(
                    "连续方程候选为 "
                    + "，".join(
                        f"d{name}/d{names[clock] if clock is not None else '采样序号'} ≈ {rhs}"
                        for name, rhs in flow["equations"].items()
                    )
                    + "。"
                )
        else:
            lines.append(flow["reason"])
        inv = invariant(values, fields)
        if inv:
            evidence["invariant"] = inv
        base = "沿用当前值"
        steps.append("同时检查低漂移关系，维度或样本不合适时跳过")
        if evidence.get("invariant", {}).get("low_drift"):
            lines.append(
                f"发现低漂移候选 {inv['relation']} ≈ 0。改变初始条件后需重测。"
            )
        lines.append(
            "按时间逐步预测，检验段每一步只用此前实测和已知采样间隔。这项单步评分不能证明长期预测有效。"
        )
    else:
        cols = [i for i in range(d) if i != target]
        y = data[:, target]
        cut = n - max(2, n // 5)
        r = compete(
            data[:, cols],
            [names[i] for i in cols],
            y,
            np.full(n, y[:cut].mean()),
            programs=programs,
        )
        r["worst"]["row"] = r["worst"].pop("index") + 1
        key = names[target]
        r["equation"] = f"{key} ≈ {r['rhs']}"
        models[key] = r
        base = "训练段均值"
        steps.append("按拟合段上的残差相关性递归构造交互项，比较常数、线性与稀疏组合")
    steps.append("在中间区间选择模型，重拟合后只对末段评分一次")
    metrics.update(
        candidates=sum(r["candidates"] for r in models.values()), tested=r["split"][-1]
    )
    evidence.update(baseline=base, verification="时间顺序留出，均方根误差，非因果证明")
    lines.insert(0, f"末段留出 {metrics['tested']} 个样本，与{base}比较均方根误差。")
    for key, r in list(models.items())[:4]:
        msg = r["equation"] if r["supported"] else f"{key} 的候选未通过预测检验"
        lines.insert(1, f"{msg}。误差 {r['rmse']:.5g}，基线 {r['baseline_rmse']:.5g}。")
    if len(models) > 4:
        lines.append("其他变量的逐项结果见过程与证据。")
    worst = max(
        models,
        key=lambda name: models[name]["rmse"]
        / max(models[name]["baseline_rmse"], 1e-15),
    )
    point = models[worst]["worst"]
    if models[worst]["rmse"] > 1.0e-6 * max(np.std(data[:, names.index(worst)]), 1e-12):
        lines.append(
            f"建议复测 {worst} 在第 {point['row']} 行附近的变化，实测 {point['actual']:.7g}，预测 {point['predicted']:.7g}。"
        )
    else:
        lines.append("本段预测误差很小，下一步应换一组初始条件或扩大采样范围复验。")
    if (
        temporal
        and flow["status"] in ("failed", "unstable")
        and any(model["supported"] for model in models.values())
    ):
        lines.append("单步预测与连续推演的证据不一致，暂不采纳为稳定的动力学规律。")
    lines.append("单组观测不足以确定唯一物理定律或因果方向。")
    return answer("\n" + "\n".join(lines))


def route_data(desk, message, history):
    from .observations import parse, legacy_pairs, INTEGER_TASK
    from .inquiry import _id

    try:
        table = parse(message)
    except ValueError as exc:
        return dict(
            answer=str(exc),
            kind="observations",
            evidence={"verification": "解析未通过"},
            steps=["检查观测记录的列数和值域"],
            metrics={},
        )
    if table is not None and legacy_pairs(table) and len(message) < 5000:
        return None
    request = ""
    if table is None:
        recent = next(
            (h["text"] for h in reversed(history) if h.get("role") == "assistant"), ""
        )
        if _id(recent) in desk.datasets and re.search(
            r"这些|这些数据|刚才|数据|哪些|为何|解释|改变|模型|误差|验证|预测|拟合|守恒|规律|动力学|关系|分析|改用|上一|previous|predict|fit",
            message,
            re.I,
        ):
            table = desk.datasets[_id(recent)]
            request = message[:800]
        elif len(message) > 5000 or len(re.findall(r"\d+(?:\.\d+)?", message)) > 32:
            return dict(
                answer="我看到了大量输入，但未能可靠确定观测记录的边界。请说明哪些量属于同一次测量，我会据此判断适用的研究方法。",
                evidence={"verification": "无法确认观测结构"},
                kind="observations",
                steps=[],
                metrics={},
            )
        elif (
            not INTEGER_TASK.search(message)
            and re.search(r"研究|规律|物理|实验|探索|建模", message)
            and not re.search(
                r"\d|单摆|自由落体|弹簧|记忆|学会|工具|证明|解释|如何|为什么|模拟",
                message,
            )
            and not history
            and not desk.planner
        ):
            return dict(
                answer="可以先从能观测的量开始。你想解释哪个现象？有记录的话直接粘贴或添加文件，我会比较变量关系和随时间的变化，保留一部分观测检验猜想。",
                kind="research",
                metrics={},
                steps=[],
                evidence={"verification": "等待观测"},
            )
        else:
            return None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = study(
                table,
                request,
                [
                    row["code"]
                    for row in desk.bank.get("concepts", [])[-4:]
                    if row["hits"] > row["misses"]
                ],
            )
    except (np.linalg.LinAlgError, FloatingPointError, OverflowError):
        result = dict(
            kind="observations",
            metrics=dict(rows=len(table.data)),
            answer="已读取数据，但当前数值尺度使拟合不稳定。请检查极端值或更换单位。没有确认任何规律。",
            evidence=dict(columns=table.names),
            steps=[],
        )
    desk.datasets[_id(result["answer"])] = table
    if len(desk.datasets) > 6:
        desk.datasets.pop(next(iter(desk.datasets)))
    return result
