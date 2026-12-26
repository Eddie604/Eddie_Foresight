"""Plan from the current goal and execute against the exact objects of a prior turn."""

import re
from .cost import timed
from . import validation, stress, research_cycle
import numpy as np
from . import goal_model, projection, shared_dynamics
from .records import fingerprint
from . import kernel

FAILURES = (ValueError, ArithmeticError, np.linalg.LinAlgError)
TASKS = {
    "paired": "核对同一离散程序的单步与自由递推",
    "stress": "改变初值和分母，检验删项或替换后的稳定性",
    "load": "读取已保存模型和初值",
    "forecast": "同步递推原公式",
    "stability": "检查分母、定义域和数值上限",
    "construct": "学习共享坐标和连续方程",
    "alternative": "从相同初值推演修正模型",
    "experiment": "试算可区分候选的补测条件",
    "compare": "隔离历史末段做对照",
    "check": "逐项核对结果",
    "horizon": "复核预测表示",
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


def _field_report(c, detail):
    audit = c["audit"]
    out = [c["summary"], audit["decision"], audit["scope"]]
    if isinstance(audit["dimensions"], str):
        out.append(audit["dimensions"])
    stages = [("当前方程", audit["after"])]
    if detail and "selected" in audit:
        stages.insert(0, ("重拟合前", audit["before"]))
        row = audit["trials"][audit["selected"]]
        for title, values in (
            ("原分支前缀", audit["reference_errors"]),
            ("简化后", row["errors"]),
        ):
            out.append(
                title + "三起点归一化误差 " + " / ".join(f"{v:.5g}" for v in values)
            )
    for title, field in stages:
        out.append(
            f"{title}（原坐标和时间单位）共 {field['terms']} 项，{field['parameters']} 个自由参数，描述成本 {field['cost']}。"
        )
        out.extend(f"{k} = {v}" for k, v in field.get("definitions", {}).items())
        out.extend(f"{k} = {v}" for k, v in field["equations"].items())
    if detail:
        out.append(
            f"审查耗时 {audit['milliseconds']:.2f} ms。描述成本按共享后运算量、项数和参数计分。"
        )
        trials = c.get("basis_model", {}).get("ablation", audit["trials"])
        failed = sum(not r["eligible"] for r in trials)
        out.append(f"共检验 {len(trials)} 个重拟合方案，{failed} 个未通过。")
        out.append(
            "执行器与原坐标向量场数值核对"
            + ("通过。" if audit["equivalence"]["passed"] else "失败，请保留原程序。")
        )
    return out


def _representation(intent, message, state):
    """Resolve explicit model references before allowing a new competition."""
    version = intent.get("version")
    if version == "representation":
        return "reuse"
    if version or intent.get("autonomous"):
        return "locked"
    if re.search(
        r"(?:沿用|复用|继续用|使用|调用).{0,12}(?:选中|选出|选定|上次的表示|刚才的表示)|reuse .{0,20}(?:winner|selected|representation)",
        message,
        re.I,
    ):
        return "reuse"
    if re.search(r"比较|对比|选择|compare|select", message, re.I) and re.search(
        r"表示|相位|滞后|候选|representation|periodic", message, re.I
    ):
        return "select"
    if intent.get("operation", {}).get("version") or re.search(
        r"原(?:始|有)?(?:的|离散)?(?:模型|公式|式|方程)|(?:上次|刚才|上述|已有|之前|这两|这几).{0,6}(?:公式|方程|离散式)|(?:末|最后)(?:两|2)行|(?:不|禁止|无需)(?:重新)?(?:拟合|选模|换模型)|original (?:model|equation)|last two (?:rows|points)|without refit",
        message,
        re.I,
    ):
        return "locked"
    if (intent.get("interval") is not None or intent.get("intervals")) and state.get(
        "pending"
    ):
        return "reuse" if "representation" in state["pending"] else "locked"
    if intent.get("refit") or intent.get("rebuild"):
        return "locked"
    return "select"


def _choose_forecast(intent, message, ev, state, t, x, intervals, lines, steps):
    from . import horizon

    mode = _representation(intent, message, state)
    if mode == "locked":
        return
    original = ev["forecast"]
    ev["original_forecast"] = original
    if mode == "reuse":
        saved = state.get("representation")
        if not saved or fingerprint(saved["model"]) != saved["id"]:
            raise ValueError(
                "没有可复用的已选表示或保存版本不一致。请先按目标时距比较候选。"
            )
        program = (
            kernel.resolve(state, saved["id"])
            if state.get("research")
            else saved["model"]
        )
        forecast = horizon.replay(program, t, x, intervals)
        report = dict(
            selected=saved["selected"],
            model=saved["model"],
            reused=True,
            summary="复用已冻结的预测表示，未重新选模。",
        )
    else:
        report = timed("horizon", horizon.evaluate, t, x, state, intervals, original)
        forecast = report.pop("forecast")
        report.pop("original")
    h = len(intervals) - 1
    model_id = fingerprint(report["model"])
    if not (
        _verified(forecast, h, state["names"], model_id)
        and np.allclose(
            forecast["times"],
            t[-1] + np.cumsum(intervals[1:]),
            rtol=1e-10,
            atol=1.0e-12,
        )
    ):
        raise ValueError("候选未完整覆盖请求的时刻。")
    state["representation"] = dict(
        id=model_id, selected=report["selected"], model=report["model"]
    )
    ev["horizon"] = report
    ev["forecast"] = forecast
    if report["selected"] != "original":
        state["pending"]["representation"] = forecast
    ev["checks"]["horizon"] = True
    lines.append(report["summary"])
    if report.get("experiment"):
        lines.append(report["experiment"]["question"])
    if report.get("rollback"):
        lines.append("上次同版本在新观测上输给原式，已撤回本次自动复用。")
    lines.append(f"下表为选定表示的 {h} 步预测。原离散式的独立推演保存在证据中。")
    steps.append("复用冻结的预测表示" if mode == "reuse" else "按预测时距复核候选表示")


def execute(table, state, intent, message):
    tools = goal_model.schedule(intent)
    h = intent["horizon"]
    if not h and "compare" in tools:
        h = min(128, max(2, len(table.data) // 5))
    ev = dict(plan=tools, interpretation=intent, checks={}, model_id=state["model_id"])
    errors = {}
    checks = ev["checks"]
    lines = []
    if intent.get("autonomous"):
        lines.append(
            f"根据已有记录，先做压力测试和历史对照，再冻结未来 {h} 步预测并设计补测。"
        )
    steps = []
    t, x = projection.coordinates(table, state)
    names = state["names"]
    intervals = None
    source_key = intent.get("version", "original")
    revised = source_key == "modified"
    repaired = source_key == "repaired"
    if (
        (revised and "continuous" not in state)
        or (repaired and "repaired" not in state)
        or source_key == "neither"
    ):
        checks["load"] = False
        return _output(
            ev,
            [
                "没有通过复核或已保存的指定版本，未替换为其他公式。可先对原式做稳定性或连续模型检验。"
            ],
            [],
            table,
        )
    if intent.get("issue"):
        ev["checks"]["request"] = False
        return _output(ev, [intent["issue"]], [], table)
    missing = [s for s in names if s not in state["programs"]]
    if (
        missing
        and set(tools).intersection(("forecast", "stress", "paired"))
        and not revised
    ):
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
    # Keep the direct discrete path for explicit formula replay. The
    # representation competition consumes the completed baseline rollout.
    if (
        "forecast" in tools
        and _representation(intent, message, state) != "locked"
        and (
            "alternative" not in tools
            or re.search(r"表示|相位|滞后|候选|representation|periodic", message, re.I)
        )
    ):
        tools.insert(tools.index("check"), "horizon")
    for name in tools:
        try:
            if name == "load":
                if not state["temporal"]:
                    raise ValueError("当前对象是静态拟合，没有状态更新方程。")
                if state["model_id"] != fingerprint(state["programs"]):
                    raise ValueError("原始公式版本校验失败。")
                dt = float(intent["interval"] or (t[-1] - t[-2]))
                if h:
                    intervals = [float(t[-1] - t[-2])] + (
                        intent.get("intervals") or [dt] * h
                    )
                    ev["interval_source"] = (
                        "用户指定" if intent["interval"] else "末两行的时间差"
                    )
                if intent.get("intervals"):
                    ev["interval_source"] = "指定的非均匀间隔"
                checks[name] = True
            elif name == "forecast":
                if intervals is None:
                    raise ValueError("未确定采样间隔。")
                f = projection.project(
                    state, x[-2:], intervals, t[-1], modified=revised, repaired=repaired
                )
                ev["forecast"] = f
                checks[name] = _verified(
                    f,
                    h,
                    names,
                    kernel.identity(state["continuous"])
                    if revised
                    else fingerprint(state["repaired"])
                    if repaired
                    else state["model_id"],
                )
                checks["initial"] = bool(np.array_equal(f["initial"], x[-2:]))
                checks["times"] = len(f["times"]) == h and bool(
                    np.allclose(
                        f["times"],
                        t[-1] + np.cumsum(intervals[1:]),
                        rtol=1.0e-10,
                        atol=1.0e-12,
                    )
                )
                checks["dimensions"] = f["columns"] == names and all(
                    len(row) == len(names) for row in f["rows"]
                )
                state["horizon"] = h
                state["pending"] = {
                    "original" if source_key == "representation" else source_key: f
                }
                state.pop("experiment", None)
                source = (
                    "连续模型" if revised else "修复离散式" if repaired else "原公式"
                )
                grid = (
                    "给定的各段间隔" if intent.get("intervals") else f"{dt:.9g} 的间隔"
                )
                lines.append(
                    f"{source}只读取末两行状态，按 {grid}（{ev['interval_source']}）联合推进，完成 {len(f['rows'])}/{h} 步。以下数值是预测，未来实测尚未提供。"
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
            elif name == "paired":
                pair = validation.history(table, state, h)
                if pair is None:
                    raise ValueError(
                        "没有保存原模型的独立留出边界，不能把已见数据当作验证集。"
                    )
                ev["paired"] = pair
                checks[name] = pair["model_id"] == state["model_id"] and all(
                    pair[k]["status"] == "scored" for k in ("single", "free")
                )
                lines.append(_paired_text(pair, "原留出段"))
            elif name == "stress":
                audit = timed("stress", stress.audit, state["programs"], t, x, names, h)
                ev["stress"] = audit
                checks[name] = bool(audit["tests"])
                lines.append(audit["summary"])
                if audit["candidate"] is None:
                    state.pop("repaired", None)
                    if state.get("preferred") == "repaired":
                        state["preferred"] = "neither"
                if audit["candidate"] is not None:
                    state["repaired"] = audit["candidate"]
                    if "forecast" in ev:
                        repaired_f = projection.project(
                            state, x[-2:], intervals, t[-1], repaired=True
                        )
                        ev["repair_projection"] = repaired_f
                        state["pending"]["repaired"] = repaired_f
                        checks["repair_projection"] = _verified(
                            repaired_f, h, names, fingerprint(state["repaired"])
                        )
            elif name == "construct":
                if "continuous" not in state:
                    state["search_prior"] = intent.get("search_prior", {})
                    state["continuous"] = timed(
                        "construction",
                        shared_dynamics.discover,
                        t,
                        x,
                        names,
                        hints=state["search_prior"].get("hints", []),
                        policy=state.get("policy"),
                        units=state.get("policy", {}).get("units"),
                    )
                c = state["continuous"]
                ev["continuous"] = c
                obj = c["object"]
                audit = c.get("audit")
                if audit:
                    checks["equivalence"] = audit["equivalence"]["passed"]
                    lines.extend(_field_report(c, intent.get("inspect_equations")))
                else:
                    lines.append(
                        obj["expression"]
                        + "。"
                        + c.get("summary", obj["interpretation"])
                    )
                    lines.append(
                        "，".join(f"{k} = {v}" for k, v in obj["coordinates"].items())
                        + "。"
                        + obj["clock"]
                    )
                    lines.extend(f"{key} = {v}" for key, v in c["equations"].items())
                    if intent.get("inspect_equations"):
                        lines.append(
                            "旧记录缺少简化对照，沿用原模型，需重新构造才能检验删项。"
                        )
                        checks["equivalence"] = False
                if intent.get("trajectory"):
                    from .trajectory_evidence import diagnose

                    ev["trajectory"] = timed("trajectory", diagnose, c, t, x)
                    checks["trajectory"] = ev["trajectory"]["status"] == "complete"
                    lines.append(ev["trajectory"]["summary"])
                    steps.append("检验初值、积分步长与长期统计")
                checks["intermediate"] = len(obj["coefficients"]) > 0
                checks[name] = len(c["equations"]) == len(names)
            elif name == "alternative":
                if not checks.get("construct"):
                    raise ValueError("没有可执行的修正模型。")
                alt = projection.project(state, x[-2:], intervals, t[-1], modified=True)
                ev["alternative"] = alt
                state["pending"]["modified"] = alt
                checks[name] = _verified(
                    alt, h, names, kernel.identity(state["continuous"])
                )
                lines.append(f"连续候选从同样的两行初值推演了 {len(alt['rows'])} 步。")
            elif name == "experiment":
                from .experiment_design import discriminate

                if "alternative" not in ev:
                    raise ValueError("缺少对照模型。")
                ev["experiment"] = discriminate(state, t, x, h)
                state["experiment"] = ev["experiment"]
                lines.append(ev["experiment"]["summary"])
                checks[name] = True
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
            elif name == "horizon":
                if "forecast" not in ev:
                    raise ValueError("缺少原离散预测，无法进行时距比较。")
                _choose_forecast(
                    intent, message, ev, state, t, x, intervals, lines, steps
                )
                continue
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
        if "horizon" in errors and _representation(intent, message, state) == "reuse":
            ev["original_forecast"] = ev.pop("forecast")
            state.pop("pending", None)
        else:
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
        holdout_start=len(table.data)
        - min(v["split"][-1] for v in ev["models"].values())
        if temporal
        else None,
        fit_rows=len(table.data),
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
    ref = (
        kernel.register(state, result, table)
        if "programs" in state
        else state.get("model_id")
    )
    state["trace"] = (
        state.get("trace", [])
        + [
            dict(
                parent=parent,
                model_id=ref,
                operations=result["evidence"]
                .get("research", {})
                .get("plan", result["evidence"].get("plan", ["fit"])),
                checks=result["evidence"].get("checks", {}),
            )
        ]
    )[-32:]
    result["evidence"]["trace"] = state["trace"]
    return desk.notebook.save(table, state, result, parent)


def follow(desk, previous, message, intent):
    table, state, parent = previous
    kernel.setup(desk, state)
    if (
        state["temporal"]
        and (intent.get("trajectory") or intent.get("inspect_equations"))
        and not intent.get("rebuild")
    ):
        intent["search_prior"] = state.get("search_prior") or research_cycle.priors(
            desk.bank, intent
        )
        return commit(
            desk, table, state, execute(table, state, intent, message), parent
        )
    if state["temporal"] and research_cycle.CONTINUE.fullmatch(message.strip()):
        pause = research_cycle.next_step(state, intent, len(table.data))
        if pause:
            return commit(desk, table, state, pause, parent)
    old_id = None
    if intent.get("rebuild"):
        from .research_table import study

        old_id = state["model_id"]
        refit = study(table, "根据新实测为每个变量重新建立动力学方程")
        if not refit["evidence"].get("models"):
            return commit(desk, table, state, refit, parent)
        candidate = capture(table, refit)
        if (
            candidate["temporal"]
            and candidate["names"] == state["names"]
            and all(name in candidate["programs"] for name in candidate["names"])
        ):
            candidate.update(
                trace=state["trace"],
                dataset=state["dataset"],
                last_validation=state["last_validation"],
            )
            state = candidate
            kernel.setup(desk, state)
        else:
            old_id = None
            intent["rebuild"] = False
    if not intent["actions"]:
        return None
    if not state["temporal"]:
        if "dynamics" in state and intent.get("horizon"):
            state = {**state["dynamics"], "trace": state["trace"]}
        else:
            return None
    if _representation(intent, message, state) == "reuse" and intent.get("horizon"):
        intent.update(version="representation", actions=["forecast"])
        return commit(
            desk, table, state, execute(table, state, intent, message), parent
        )
    operation = intent["operation"]
    # The clause model resolves object references. Do not expand a pure reuse
    # or a retrospective check into an expensive model search.
    selected = operation["version"]
    if (
        selected in {"modified", "recommended", "repaired"}
        and intent["horizon"]
        and intent["scores"]["compare"] < 0.95
    ):
        preferred = (
            state.get("preferred", "neither") if selected == "recommended" else selected
        )
        intent.update(version=preferred, actions=["forecast"])
    elif set(intent["actions"]) not in ({"forecast"}, {"paired"}, {"stress"}):
        goal_model.extend(intent, desk.planner, message, state)
    if "construct" in intent["actions"] or "compare" in intent["actions"]:
        intent["search_prior"] = state.get("search_prior") or research_cycle.priors(
            desk.bank, intent
        )
    result = execute(table, state, intent, message)
    if old_id:
        result["answer"] = (
            "上一批实测中所有已评分方案的归一化误差都超过 0.2。已加入新观测重新拟合，旧版仍可复查。\n"
            + result["answer"]
        )
        result["evidence"]["plan"].insert(0, "rebuild")
        result["evidence"]["previous_model_id"] = old_id
        result["steps"].insert(0, "依据新反例重新拟合")
    return commit(desk, table, state, result, parent)


def _paired_text(pair, scope):
    return f"同一版离散公式在{scope}的 {pair['steps']} 步均方根误差，单步输入实测为 {_errors(pair['single'])}，只从起点自由递推为 {_errors(pair['free'])}。"


def validation_reply(validation, state, n):
    labels = {
        "representation": "所选预测表示",
        "original": "原公式",
        "modified": "修正模型",
        "repaired": "修复离散式",
    }
    lines = [
        f"新实测与上一轮的 {validation['n']} 个未来时刻对齐。按当时冻结的数值核对，均方根误差如下。"
    ]
    for k, score in validation["scores"].items():
        lines.append(labels[k] + "  " + _errors(score))
    if "paired" in validation:
        lines.append(_paired_text(validation["paired"], "新实测段"))
    if len(validation["scores"]) > 1 and all(
        s["status"] == "scored" for s in validation["scores"].values()
    ):
        lines.append(
            "本段实测归一化误差较低的是"
            + labels[validation["best"]]
            + "，下一轮可指定使用推荐模型。"
        )
    if validation.get("revision", {}).get("lost"):
        lines.append(
            "此版预测在新观测上输给原式。后续自动选模撤回此版本，仍可显式复查。"
        )
    credit = validation.get("operator_feedback")
    if credit:
        lines.append(
            f"根据这段实测，为 {credit['op']} 记录搜索优先级反馈 {credit['reward']:+.3g}。未来仍需独立选模。"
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
