"""Schema-aware research decisions, separate from the short dialogue classifier."""

import re
from .cost import timed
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


STATIC = re.compile("静态|同一时刻|横截面|忽略时间|当作自变量")


def _plan(table, request):
    x = table.data
    goal = request + " " + table.goal
    clock = next((i for i, name in enumerate(table.names) if CLOCK.match(name)), None)
    target = _target(table.names, request)
    if target is None:
        target = _target(table.names, table.goal)
    reasoning = []
    temporal = bool(TEMPORAL.search(goal)) or clock is not None or x.shape[1] == 1
    if x.shape[1] >= 2 and STATIC.search(request or table.goal):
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

    hint = timed("planning", infer, request or table.goal, "多变量观测，研究数据")
    programs = list(dict.fromkeys(list(memory) + hint["proposals"][:4]))[:8]
    data = table.data
    n, d = data.shape
    names = table.names
    temporal, clock, target, steps = timed("planning", _plan, table, request)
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
            r = timed(
                "search",
                compete,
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
        flow = timed("initial_flow", flow_check, t, values, fields)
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
        inv = timed("search", invariant, values, fields)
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
        r = timed(
            "search",
            compete,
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
        key=lambda name: (
            models[name]["rmse"] / max(models[name]["baseline_rmse"], 1e-15)
        ),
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
        lines.append("连续候选未通过检验。离散公式的多步能力单独评分。")
    lines.append("单组观测不足以确定唯一物理定律或因果方向。")
    return answer("\n" + "\n".join(lines))


def _joint_study(desk, table, goal, result):
    """Passive shared-response analysis. Never infer an intervention oracle."""
    from .goal_model import requirements

    ev = result["evidence"]
    names = table.names
    if (
        ev.get("mode") != "regression"
        or len(names) < 4
        or len(table.data) < 20
        or any(CLOCK.match(n) for n in names)
    ):
        return
    if requirements(goal)["scores"]["construct"] < 0.55 and not re.search(
        r"多输出|共同|共享|多个响应|多个输出|multi.output|shared", goal, re.I
    ):
        return
    # Prefer explicit input labels. Only use the first two columns as a stated
    # convention if column roles are missing.
    marked = re.search(
        r"(?:输入|自变量|inputs?)\s*(?:为|是|=|:)?\s*(.+?)(?:作为|输出|响应|因变量|outputs?|[。；;]|$)",
        goal,
        re.I,
    )
    cols = []
    if marked:
        cols = [
            i
            for i, n in enumerate(names)
            if re.search(r"(?<![\w])" + re.escape(n) + r"(?![\w])", marked[1], re.I)
        ]
    if not cols:
        cols = [0, 1]
    if len(cols) != 2:
        result["answer"] += "\n共享构造器需要两个明确的输入变量，本次保留普通回归。"
        return
    heads = [i for i in range(len(names)) if i not in cols]
    # Bound the working matrix independently of the full-speed table fit.
    data = table.data[:: max(1, (len(table.data) + 511) // 512)]
    model = desk._induce(data[:, cols], data[:, heads])
    x = [names[i] for i in cols]
    y = [names[i] for i in heads]
    ev["induction"] = dict(inputs=x, outputs=y, samples=len(data), model=model)
    result["steps"].append("按多个响应的共同误差生成并核验候选")
    lines = [
        f"另按 {', '.join(x)} 为输入、{', '.join(y)} 为响应，使用 {len(data)} 行观测做联合拟合。没有可调用的干预实验，不能据此否定整个可加函数族。"
    ]
    if model["rule"]:
        r = model["rule"]
        pieces = [
            f"{a:+.6g}·" + "·".join(x[j] for j in t)
            for a, t in zip(r["weights"], r["terms"])
        ]
        lines.append(
            "保留共享量 z = "
            + r["op"]
            + "("
            + "".join(pieces).lstrip("+")
            + ")。各输出独立估计系数。"
        )
        score = model["validation"]["reserved"]
        lines.append(
            f"保留段均方根误差从 {score['baseline']:.6g} 变为 {score['candidate']:.6g}。"
        )
    else:
        lines.append("候选未达到增益门槛，保留基础表示。")
    if model["rule"] and model.get("challenge"):
        probe = model["challenge"]
        lines.append(
            "若仪器允许，建议测量 "
            + "，".join(f"{name}={value:.10g}" for name, value in zip(x, probe["x"]))
            + "。回复「补测共享对象」并附上同表头的新数据，可以直接复核和撤回。"
        )
    result["answer"] += "\n" + "\n".join(lines)


def route_data(desk, message, history):
    from .observations import parse, legacy_pairs, INTEGER_TASK
    from . import workflow, goal_model, projection

    previous = desk.notebook.previous(history)
    from . import static_query, kernel

    # Bind values to a frozen model before the generic numeric table lexer.
    if previous and "investigation" not in previous[1]:
        if previous[1].get("research"):
            try:
                kernel.resolve(previous[1])
            except (ValueError, KeyError):
                return dict(
                    kind="research",
                    answer="当前会话的模型版本无法核实，停止复用。",
                    evidence={"checks": {"version": False}},
                    metrics={},
                    steps=[],
                )
        kernel.setup(desk, previous[1])
        answer = static_query.follow(desk, previous, message)
        if answer is not None:
            return answer
    from .active_dialogue import route

    active = route(desk, previous, message)
    if active is not None:
        return active
    if previous and "investigation" in previous[1]:
        previous = None
    review = bool(
        previous
        and previous[1].get("joint")
        and re.match(
            r"^(?:请)?(?:补测|实测|复核|验证)(?:上次的|刚才的)?共享(?:对象|量|结构)",
            message.strip(),
        )
    )
    try:
        raw = message
        if history and "\n" not in raw:
            raw = goal_model.without_grid(raw)
        table = timed("parse", parse, raw, **({"minimum_rows": 1} if review else {}))
    except ValueError as exc:
        return dict(
            answer=str(exc),
            kind="observations",
            evidence={"verification": "解析未通过"},
            steps=["检查观测记录的列数和值域"],
            metrics={},
        )
    if not review and table is not None and legacy_pairs(table) and len(message) < 5000:
        return None
    request = ""
    if review and table is None:
        return workflow.commit(
            desk,
            previous[0],
            previous[1],
            dict(
                kind="research",
                answer="请在「补测共享对象」下一行提供原表头，再提供至少一行新观测。",
                evidence=dict(plan=["align"], checks={"columns": False}),
                steps=["核对补测表格"],
                metrics={},
            ),
            previous[2],
        )
    if review and table is not None:
        from .research_cycle import review_table

        return review_table(desk, previous, table)
    fresh = table is not None
    if table is None:
        if previous:
            intent = goal_model.requirements(message, previous[1].get("horizon"))
            change = bool(STATIC.search(message)) or intent["refit"]
            followup = (
                None if change else workflow.follow(desk, previous, message, intent)
            )
            if followup is not None:
                return followup
            if (
                change
                or intent["scores"]["refit"] > 0.28
                or re.search(
                    r"观测|数据|变量|目标|关系|分析|改用|研究|fit|target", message, re.I
                )
            ):
                table = previous[0]
                request = message[:800]
            elif intent["scores"]["inspect"] > 0.45:
                state = previous[1]
                result = dict(
                    kind="research",
                    evidence=dict(
                        programs=state["programs"],
                        plan=["inspect"],
                        checks={"loaded": True},
                    ),
                    metrics=dict(rows=len(previous[0].data)),
                    steps=["读取保存的研究轨迹"],
                    answer=f"已保存 {len(state['trace'])} 次研究操作，当前有 {len(state['programs'])} 条可执行公式。详情见过程与证据。",
                )
                return workflow.commit(desk, previous[0], state, result, previous[2])
            else:
                return None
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
    if fresh and previous and previous[1].get("pending"):
        old, state, parent = previous
        validation = projection.feedback(table, state, old)
        if validation:
            # Grade before any refitting. Retain parameter versions and move the
            # observation boundary forward only on matching timestamps.
            import copy
            from .observations import Observations

            if set(old.names) == set(table.names):
                from .research_cycle import update

                update(desk, state, validation)
                if desk.adaptive:
                    kernel.feedback(desk, state, validation, old)
                base = copy.deepcopy(state)
                ordered = table.data[:, [table.names.index(k) for k in old.names]]
                joined = Observations(
                    old.goal,
                    old.names,
                    np.vstack((old.data, ordered)),
                    old.layout,
                    True,
                )
                base.pop("dataset", None)
                base.pop("pending", None)
                base["preferred"] = validation["best"]
                base["last_validation"] = validation
                report = workflow.validation_reply(validation, base, len(joined.data))
                return workflow.commit(desk, joined, base, report, parent)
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
    ev = result["evidence"]
    if not ev.get("models"):
        return result
    _joint_study(desk, table, request or table.goal, result)
    state = workflow.capture(
        table, result, previous[1] if previous and not fresh else None
    )
    kernel.setup(desk, state)
    static_query.attach(table, state, result, desk)
    if "induction" in ev:
        state["joint"] = ev["induction"]
    parent = previous[2] if previous and not fresh else None
    if fresh or request:
        if state["temporal"]:
            intent = goal_model.requirements(request or table.goal)
            if intent["quantities"] and "forecast" in intent["actions"]:
                if {"construct", "compare"}.intersection(intent["actions"]):
                    from .research_cycle import priors

                    goal_model.extend(
                        intent, desk.planner, request or table.goal, state
                    )
                    intent["search_prior"] = priors(desk.bank, intent)
                projected = workflow.execute(
                    table, state, intent, request or table.goal
                )
                if request:
                    projected["steps"].insert(0, "按新要求重新拟合公式")
                    projected["evidence"]["plan"].insert(0, "refit")
                projected["evidence"]["fit"] = ev
                result = projected
    return workflow.commit(desk, table, state, result, parent)
