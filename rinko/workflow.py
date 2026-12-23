"""Plan from the current goal and execute against the exact objects of a prior turn."""

import re
import numpy as np
from . import goal_model, projection, shared_dynamics
from .records import fingerprint

FAILURES = (ValueError, ArithmeticError, np.linalg.LinAlgError)
TASKS = {
    "load": "读取已保存模型和初值",
    "forecast": "同步递推原公式",
    "stability": "检查分母、定义域和数值上限",
    "construct": "学习共享坐标和连续方程",
    "alternative": "从相同初值推演修正模型",
    "compare": "隔离历史末段做对照",
    "check": "逐项核对结果",
}


def _output(evidence, lines, steps, table):
    return dict(
        answer="\n".join(lines),
        kind="projection",
        evidence=evidence,
        metrics=dict(
            rows=len(table.data),
            columns=len(table.names),
            predicted=len(evidence.get("forecast", {}).get("rows", [])),
        ),
        steps=steps,
    )


def _verified(f, h, names, ref):
    return bool(
        f
        and f["status"] == "complete"
        and f["model_id"] == ref
        and len(f["times"]) == h
        and np.shape(f["rows"]) == (h, len(names))
        and np.isfinite(f["rows"]).all()
    )


def _render(f):
    header = "t  " + "  ".join(f["columns"])
    body = [
        f"{t:.10g}  " + "  ".join(f"{n:.10g}" for n in row)
        for t, row in zip(f["times"], f["rows"])
    ]
    if len(body) > 48 or len(f["columns"]) > 6:
        body = body[:3] + ["… 完整数值见预测表 …"] + body[-3:]
    return "\n".join([header, *body])


def _errors(score):
    if "rmse" not in score:
        return "推演未完成"
    return "，".join(f"{k} {v:.6g}" for k, v in score["rmse"].items())


def execute(table, state, intent, message):
    tools = goal_model.schedule(intent)
    h = intent["horizon"]
    if not h and "compare" in tools:
        h = max(2, len(table.data) // 5)
    ev = dict(plan=tools, interpretation=intent, checks={}, model_id=state["model_id"])
    errors = {}
    checks = ev["checks"]
    lines = []
    steps = []
    t, x = projection.coordinates(table, state)
    names = state["names"]
    intervals = None
    revised = intent.get("version") == "modified"
    if intent.get("issue"):
        ev["checks"]["request"] = False
        return _output(ev, [intent["issue"]], [], table)
    missing = [s for s in names if s not in state["programs"]]
    if missing and "forecast" in tools and not revised:
        checks["load"] = False
        return _output(
            ev,
            [
                "原研究缺少 "
                + ", ".join(missing)
                + " 的更新方程。要联合外推，需先为缺失的变量拟合方程。"
            ],
            [],
            table,
        )
    if "forecast" in tools and not h:
        checks["horizon"] = False
        return _output(
            ev, ["已找到保存的公式。你希望从末端向前推算多少个采样间隔？"], [], table
        )
    for name in tools:
        try:
            if name == "load":
                if not state["temporal"]:
                    raise ValueError("当前对象是静态拟合，没有状态更新方程。")
                if state["model_id"] != fingerprint(state["programs"]):
                    raise ValueError("原始公式版本校验失败。")
                dt = float(intent["interval"] or (t[-1] - t[-2]))
                if h:
                    intervals = [float(t[-1] - t[-2])] + [dt] * h
                    ev["interval_source"] = (
                        "用户指定" if intent["interval"] else "末两行的时间差"
                    )
                checks[name] = True
            elif name == "forecast":
                if intervals is None:
                    raise ValueError("未确定采样间隔。")
                f = projection.project(
                    state, x[-2:], intervals, t[-1], modified=revised
                )
                ev["forecast"] = f
                checks[name] = _verified(
                    f,
                    h,
                    names,
                    fingerprint(state["continuous"]) if revised else state["model_id"],
                )
                checks["initial"] = bool(np.array_equal(f["initial"], x[-2:]))
                checks["times"] = len(f["times"]) == h and bool(
                    np.allclose(
                        f["times"],
                        t[-1] + np.arange(1, h + 1) * dt,
                        rtol=1.0e-10,
                        atol=1.0e-12,
                    )
                )
                checks["dimensions"] = f["columns"] == names and all(
                    len(row) == len(names) for row in f["rows"]
                )
                state["horizon"] = h
                state["pending"] = {"modified" if revised else "original": f}
                source = "修正模型" if revised else "原公式"
                lines.append(
                    f"{source}只读取末两行状态，按 {dt:.9g} 的间隔（{ev['interval_source']}）联合推进，完成 {len(f['rows'])}/{h} 步。以下数值是预测，未来实测尚未提供。"
                )
                if not checks[name]:
                    lines.append("推演中止。" + str(f["diagnostics"].get("reason")))
            elif name == "stability":
                diag = ev["forecast"]["diagnostics"]
                if revised:
                    checks[name] = bool(diag)
                    lines.append(
                        "检查了连续积分的数值状态。"
                        + str(
                            diag.get("reason")
                            or f"已推进 {len(ev['forecast']['rows'])} 步。"
                        )
                    )
                    ev["diagnostics"] = diag
                    steps.append(TASKS[name])
                    continue
                den = diag["min_abs_denominator"]
                lines.append(
                    (
                        "公式没有显式除法项。"
                        if den is None
                        else f"最小分母绝对值 {den:.6g}。"
                    )
                    + (
                        "检测到接近奇点或中止条件。"
                        if diag["near_singular"] or diag["reason"]
                        else "本次路径未触发数值异常，不能据此证明全局稳定。"
                    )
                )
                ev["diagnostics"] = diag
                checks[name] = bool(
                    diag and diag["completed"] == len(ev["forecast"]["rows"])
                )
            elif name == "construct":
                if "continuous" not in state:
                    state["continuous"] = shared_dynamics.discover(t, x, names)
                c = state["continuous"]
                ev["continuous"] = c
                obj = c["object"]
                lines.append(obj["expression"] + "。" + obj["interpretation"])
                lines.append(
                    "，".join(f"{k} = {v}" for k, v in obj["coordinates"].items())
                    + "。"
                    + obj["clock"]
                )
                lines.extend(f"{key} = {v}" for key, v in c["equations"].items())
                checks["intermediate"] = len(obj["coefficients"]) > 0
                checks[name] = len(c["equations"]) == len(names)
            elif name == "alternative":
                if not checks.get("construct"):
                    raise ValueError("没有可执行的修正模型。")
                alt = projection.project(state, x[-2:], intervals, t[-1], modified=True)
                ev["alternative"] = alt
                state["pending"]["modified"] = alt
                checks[name] = _verified(
                    alt, h, names, fingerprint(state["continuous"])
                )
                lines.append(f"连续候选从同样的两行初值推演了 {len(alt['rows'])} 步。")
            elif name == "compare":
                report = projection.compare(table, state, h)
                ev["comparison"] = report
                scores = report["scores"]
                lines.append(
                    f"历史回测单独用前 {report['prefix_rows']} 行建立各模型，向后推 {report['steps']} 步。以下是各变量的均方根误差。"
                )
                for k, label in [
                    ("original", "原方法"),
                    ("modified", "修正方法"),
                    ("linear_ar2", "线性自回归"),
                    ("persistence", "保持末值"),
                ]:
                    lines.append(label + "  " + _errors(scores[k]))
                checks[name] = all(
                    scores[k]["status"] == "scored" for k in ("original", "modified")
                )
                if report["steps"] < h:
                    checks["comparison_length"] = False
                    lines.append("可回测的历史长度短于要求，已把实际回测长度单独标出。")
                state["preferred"] = report["preferred"]
                lines.append(
                    {
                        "modified": "修正方法的归一化误差较低，保留为优先候选。",
                        "original": "修正没有带来可靠改善，保留原方法。",
                        "neither": "两条推演都未完成，不选优。",
                    }[report["preferred"]]
                    if checks[name]
                    else "未完整完成两组推演，不宣称改善。"
                )
            elif name == "check":
                checks["coverage"] = all(checks.values()) and all(
                    checks.get(k, False) for k in tools if k != "check"
                )
            steps.append(
                "同步推演修正模型" if revised and name == "forecast" else TASKS[name]
            )
        except FAILURES as exc:
            errors[name] = str(exc)
            checks[name] = False
            if name in ("load", "forecast"):
                checks["coverage"] = False
                break
    if errors:
        ev["failures"] = errors
        lines.extend(TASKS[k] + "未完成。" + v for k, v in errors.items())
    if not all(checks.values()):
        lines.append("部分目标未通过核验，详情见过程与证据。")
    if ev.get("forecast"):
        lines.append(_render(ev["forecast"]))
    return _output(ev, lines, steps, table)


def capture(table, result, previous=None):
    ev = result["evidence"]
    temporal = ev["mode"] == "dynamics"
    names = [k for k in table.names if k != ev["time"]]
    programs = {k: v["program"] for k, v in ev["models"].items()}
    if previous and temporal and previous["temporal"] and previous["names"] == names:
        programs = {**previous["programs"], **programs}
    return dict(
        names=names,
        time=ev["time"],
        temporal=temporal,
        programs=programs,
        model_id=fingerprint(programs),
        library=ev["generated_programs"],
        **(
            {"dynamics": previous if previous["temporal"] else previous.get("dynamics")}
            if previous
            and not temporal
            and (previous["temporal"] or previous.get("dynamics"))
            else {}
        ),
        trace=(previous or {}).get("trace", []),
        **({"dataset": previous["dataset"]} if previous else {}),
    )


def commit(desk, table, state, result, parent=None):
    state["trace"] = (
        state.get("trace", [])
        + [
            dict(
                parent=parent,
                model_id=state["model_id"],
                operations=result["evidence"].get("plan", ["fit"]),
                checks=result["evidence"].get("checks", {}),
            )
        ]
    )[-32:]
    result["evidence"]["trace"] = state["trace"]
    return desk.notebook.save(table, state, result, parent)


def follow(desk, previous, message, intent):
    table, state, parent = previous
    if not intent["actions"]:
        return None
    if not state["temporal"]:
        if "dynamics" in state and intent.get("horizon"):
            state = {**state["dynamics"], "trace": state["trace"]}
        else:
            return None
    goal_model.extend(intent, desk.planner, message, state)
    # A new forecast can reuse the accepted revision without rerunning discovery.
    selected = re.search(
        r"(?:使用|用|沿用|采用|选|调用|use)\s*(改进|修改|重构|修正|连续|新模型|推荐|较好|更好|优胜|revised|modified|better)",
        message,
        re.I,
    )
    if (
        selected
        and intent["horizon"]
        and "continuous" in state
        and intent["scores"]["compare"] < 0.95
    ):
        preferred = (
            state.get("preferred", "original")
            if re.search("推荐|较好|更好|优胜|better", selected[1], re.I)
            else "modified"
        )
        intent.update(version=preferred, actions=["forecast", "stability"])
    result = execute(table, state, intent, message)
    return commit(desk, table, state, result, parent)


def validation_reply(validation, state, n):
    labels = {"original": "原公式", "modified": "修正模型"}
    lines = [
        f"新实测与上一轮的 {validation['n']} 个未来时刻对齐。按当时冻结的数值核对，均方根误差如下。"
    ]
    for k, score in validation["scores"].items():
        lines.append(labels[k] + "  " + _errors(score))
    if len(validation["scores"]) > 1:
        lines.append(
            "本段实测归一化误差较低的是"
            + labels[validation["best"]]
            + "，下一轮可指定使用推荐模型。"
        )
    lines.append("已把实测追加到观测末端，保留原有参数。")
    return dict(
        answer="\n".join(lines),
        kind="research",
        evidence={
            "prospective_validation": validation,
            "plan": ["align", "score", "retain"],
            "checks": {"timestamps": True, "scored": True},
            "preferred": state["preferred"],
        },
        metrics=dict(rows=n, tested=validation["n"]),
        steps=["对齐列名、时间戳和此前承诺的预测", "先核验，再更新初始状态"],
    )
