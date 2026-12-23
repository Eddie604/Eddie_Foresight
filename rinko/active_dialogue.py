"""Bounded manual experiments through the existing local notebook."""

import re

import numpy as np

from . import admission, productions, revision
from .observations import CLOCK, NUM, parse
from .records import fingerprint


def _options(title, x):
    def read(label, default, convert):
        if label not in title:
            return default
        match = re.search(label + rf"\s*[:=]?\s*({NUM})", title)
        if not match:
            raise ValueError(f"请在{label}后填写数字。")
        return convert(match[1])

    boxes = re.findall(rf"\[\s*({NUM})\s*,\s*({NUM})\s*\]", title)
    if not boxes and "范围" not in title and "[" not in title:
        bounds = np.stack([x.min(0), x.max(0)], axis=1).tolist()
    elif len(boxes) in (1, 2) and title.count("[") == len(boxes):
        bounds = [[float(a), float(b)] for a, b in boxes]
        if len(bounds) == 1:
            bounds *= 2
    else:
        raise ValueError("请用一个或两个 [下限,上限] 指明允许测量的范围。")
    return dict(
        bounds=bounds, queries=read("预算", 40, int), epsilon=read("误差界", 0.0, float)
    )


def _table(body):
    t = parse(body, minimum_rows=1)
    if t is None or not t.explicit_names:
        raise ValueError("请在指令下一行粘贴有表头的 CSV。")
    return t


def _align(t, names, points):
    if t.names != names or len(t.data) != len(points):
        raise ValueError("请按原表头回填本批全部测点。")
    # Display round-trippable coordinates, so even very close points stay distinct.
    pairs = {tuple(row[:2]): row[2:] for row in t.data}
    if len(pairs) != len(points) or any(tuple(x) not in pairs for x in points):
        raise ValueError("测点重复或坐标不匹配。请保留给出的输入精度。")
    return [pairs[tuple(x)].tolist() for x in points]


def _csv(names, values):
    return "\n".join([",".join(names), *[",".join(map(str, row)) for row in values]])


def _term(tree):
    if isinstance(tree, list):
        return tree[0] + "(" + ", ".join(_term(t) for t in tree[1:]) + ")"
    return ("x", "y")[tree] if type(tree) is int else str(tree)


def _report(state, note="", forecast=None):
    s = state["investigation"]
    d = s["diagnosis"]
    g = s["admission"]
    names = state["names"]
    book = productions.summary(s["memory"])
    pending = s.get("pending", {})
    last = s["history"][-1] if s["history"] else {}
    checks = dict(preserved=bool(note), completed=not pending)
    ev = dict(
        plan=["diagnose", "design"] if pending else ["diagnose", "evaluate"],
        checks=checks,
        diagnosis=d,
        points=pending.get("x", []),
        frozen=g.get("frozen_output", []),
        design=pending.get("design"),
        reasons=g["reasons"],
        admitted=g["admitted"],
        rules=book,
        new_rules=last.get("new_rules", []),
        vetoed=last.get("vetoed", []),
    )
    lines = [note] if note else []
    lines += [
        f"已补测 {s['queries']}/{s['budget']} 次，拟合共用 {len(s['x'])} 行。两轴范围 {s['bounds']}，误差界 {s['epsilon']}。",
        f"判断依据为输入方向、预测分歧和验证误差。当前判断为{d['need']}。",
    ]
    if last:
        scores = g["batches"][-1]["rmse"]
        ev.update(rmse=scores, gain=g["batches"][-1]["gain"])
        lines += [
            "上一批先按冻结预测评分，再加入拟合。RMSE 为 "
            + "、".join(f"{n} {v:.5g}" for n, v in zip(names[2:], scores))
            + "。",
            f"本批启用 {len(last['new_rules'])} 条构造规则，否决 {len(last['vetoed'])} 条，当前可用 {book['active']} 条。",
        ]
        if last["new_rules"]:
            r = last["new_rules"][0]
            lines.append(
                "新规则示例 " + _term(r["lhs"]) + " → " + _term(r["rhs"]) + "。"
            )
    if s.get("revisions"):
        edits = s["revisions"]
        fields = ["rule", "round", "condition", "status", "gain", "control_gain"]
        ev["revisions"] = [{k: r[k] for k in fields} for r in edits]
        r = edits[-1]
        condition = r["condition"]
        if condition:
            op = "≤" if condition["at_most"] else ">"
            status = dict(
                pending="等待新测量",
                supported="本批优于对照",
                inconclusive="证据不足",
                rejected="未通过检验",
            )[r["status"]]
            lines.append(
                f"为撤回的构造提出限制 {condition['feature']} {op} {condition['threshold']}。{status}，该限制仅供比较，未用于正式预测。"
            )
        else:
            lines.append("未能从反例中找到能区分成败的结构条件，原规则维持撤回。")
    if forecast is not None:
        ev["predicted_rows"] = forecast
        lines.append("模型预测，未计入实测。\n" + _csv(names, forecast))
    if pending:
        picks = pending["design"]["picks"]
        lines.append(
            f"按预计能降低的整体不确定性、测点间距与模型分歧选点。首点预计降低的加权方差为 {picks[0]['variance_reduction']:.4g}。"
        )
        lines.append(
            "以下是待测输入。请发送「实验结果」，下一行用原表头 "
            + ",".join(names)
            + " 回填实测值。\n"
            + _csv(names[:2], pending["x"])
        )
    else:
        lines.append(
            "本轮预算已用完。"
            + "。".join(
                f"{name} {reason}" for name, reason in zip(names[2:], g["reasons"])
            )
            + "。"
        )
        if s.get("memory_saved") is False:
            lines.append("研究期间其他任务已更新规则，本轮记录单独保留。")
    lines.append("发送「预测实验」并附前两列可查询模型。超出测量范围的结果仅供探索。")
    return dict(
        kind="research",
        answer="\n".join(lines),
        evidence=ev,
        steps=["核对测量范围", "冻结预测后检验", "重新估计响应"],
        metrics=dict(queries=s["queries"], rows=len(s["x"])),
    )


def route(desk, previous, message):
    title, _, body = message.strip().partition("\n")
    new = bool(re.match(r"^(?:请)?(?:设计|开始|规划)?主动实验", title))
    submit = bool(re.match(r"^(?:提交|补交|回填)?实验结果", title))
    predict = title.startswith("预测实验")
    old = previous and "investigation" in previous[1]
    revisit = (
        old
        and not body
        and re.search("继续|下一批|为什么|缺少|测点|下一步|复查", title)
    )
    if not (new or submit or predict or revisit):
        return
    extra = None
    note = ""
    try:
        if new:
            table = (
                _table(body)
                if body.strip()
                else (previous[0] if previous and not old else _table(""))
            )
            if (
                len(table.names) < 3
                or len(table.data) < 20
                or not table.explicit_names
                or any(CLOCK.search(n) for n in table.names)
            ):
                raise ValueError(
                    "请提供至少20行带表头的静态响应，前两列为可控输入，其余列为响应。时间轨迹不能直接作为干预。"
                )
            x = table.data[:, :2]
            memory = desk.bank.get("productions", {})
            s = revision.start(
                x, table.data[:, 2:], memory=memory, **_options(title, x)
            )
            state = dict(
                investigation=s, names=table.names, memory_base=fingerprint(memory)
            )
            parent = None
        elif old:
            table, state, parent = previous
            s = state["investigation"]
            if submit:
                if "pending" not in s:
                    raise ValueError("本轮已经完成，无待测点。")
                y = _align(_table(body), state["names"], s["pending"]["x"])
                updated = revision.feedback(s, y)
                if "pending" not in updated:
                    updated["memory_saved"] = desk._save_productions(
                        updated, state["memory_base"]
                    )
                state["investigation"] = updated
            elif predict:
                t = _table(body)
                if t.names != state["names"][:2] or len(t.data) > 128:
                    raise ValueError("请仅提供原表前两列，最多128行。")
                extra = np.column_stack([t.data, admission.predict(s, t.data)]).tolist()
            else:
                note = "尚未收到新测量，当前结果保持不变。"
        else:
            raise ValueError(
                "未找到关联的实验。请先发送「设计主动实验」并附带表头的数据。"
            )
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        if not old:
            return dict(
                kind="research",
                answer=str(exc),
                evidence=dict(checks=dict(accepted=False)),
                steps=[],
                metrics={},
            )
        table, state, parent = previous
        note = f"未接收。{exc}"
    s = state["investigation"]
    state["model_id"] = fingerprint(
        [s["model"], s["admission"]["fixed"], s["admission"]["admitted"]]
    )
    reply = _report(state, note, extra)
    reply["evidence"]["checks"]["accepted"] = not note.startswith("未接收")
    return desk.notebook.save(table, state, reply, parent)
