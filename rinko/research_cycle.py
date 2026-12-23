"""Decide the next experiment from stored evidence. No access to future labels."""

import re
from .records import fingerprint

OPERATORS = ("sin", "cos", "gaussian", "tanh")
CONTINUE = re.compile(
    r"^(?:请|凛子[,，]?)?(?:继续|接着|进一步|往下)(?:自主|深入|往下)?"
    r"(?:研究|分析|探索|验证|实验|检验)?(?:一下|下去|刚才的规律|刚才的公式)?[。.！! ]*$",
    re.I,
)


def priors(bank, intent):
    """Only transfer search effort, never a fitted coefficient or verdict."""
    ledger = bank.get("operator_feedback", [])
    credits = {op: 0.0 for op in OPERATORS}
    for age, item in enumerate(reversed(ledger[-48:])):
        credits[item["op"]] += item["reward"] * 0.9**age
    memory = [
        k for k in sorted(credits, key=credits.get, reverse=True) if credits[k] > 0.2
    ]
    language = intent.get("language_tools", {}).get("operators", [])
    hints = list(dict.fromkeys(language + memory))[:2]
    return dict(language=language, memory=memory, credits=credits, hints=hints)


def update(desk, state, validation):
    """Use a new paired window once, irrespective of replays of the same turn."""
    model = state.get("continuous", {})
    if model.get("kind") != "modal" or validation["n"] < 3:
        return
    op = model["ridge"]["op"]
    scores = validation["scores"]
    if op not in OPERATORS or not {"original", "modified"} <= scores.keys():
        return
    old = scores["original"].get("normalized")
    new = scores["modified"].get("normalized")
    if old is None or new is None:
        return
    ref = fingerprint(
        [
            state["pending"]["original"]["model_id"],
            state["pending"]["modified"]["model_id"],
            state["pending"]["original"]["origin"],
        ]
    )
    ledger = desk.bank.get("operator_feedback", [])
    if any(item["id"] == ref for item in ledger):
        return
    entry = dict(
        id=ref,
        op=op,
        reward=(old - new) / max(old + new, 1e-10),
        rows=validation["n"],
        original=old,
        modified=new,
    )
    desk._commit(dict(desk.bank, operator_feedback=(ledger + [entry])[-48:]))
    validation["operator_feedback"] = entry


def next_step(state, intent, rows):
    """Do not silently overwrite outstanding predictions on an open-ended turn."""
    if state.get("pending"):
        pending = state["pending"]
        target = next(iter(pending.values()))
        if target["times"]:
            text = (
                f"已有 {len(target['times'])} 步冻结预测。请按原列名补充从 "
                f"{target['times'][0]:.10g} 开始的连续实测，先检验预测再更新。"
            )
        else:
            text = "上次推演在第一步停止。请检查初值和分母，或指定重新拟合。"
        probe = state.get("experiment")
        if probe:
            text += "\n" + probe["summary"]
        return dict(
            kind="research",
            answer=text,
            steps=["核对尚未检验的预测与研究记录"],
            evidence=dict(
                plan=["inspect"],
                checks={"preserved": True},
                experiment=probe or {},
                frozen=list(pending),
            ),
            metrics={"rows": rows},
        )
    last = state.get("last_validation", {})
    if last.get("n", 0) >= 3 and rows > state.get("fit_rows", rows):
        losses = [s.get("normalized", float("inf")) for s in last["scores"].values()]
        if losses and min(losses) > 0.2:
            intent["rebuild"] = True
    horizon = min(state.get("horizon") or max(2, rows // 5), max(2, rows - 12), 128)
    intent.update(
        actions=["forecast", "construct", "compare", "stress"],
        horizon=horizon,
        issue=None,
        autonomous=True,
        version="original",
    )


def review_table(desk, previous, table):
    """Grade a named response experiment, with no implicit clock or retraining."""
    import numpy as np
    from . import workflow

    original, state, parent = previous
    study = state["joint"]
    model = study["model"]
    columns = study["inputs"] + study["outputs"]
    if not table.explicit_names or set(columns) != set(table.names):
        return workflow.commit(
            desk,
            original,
            state,
            dict(
                kind="research",
                metrics={},
                steps=["核对实验列名"],
                answer="请使用原来的表头 " + ",".join(columns) + "。未更新共享对象。",
                evidence=dict(plan=["align"], checks={"columns": False}),
            ),
            parent,
        )
    data = table.data[:, [table.names.index(k) for k in columns]]
    inputs = original.data[:, [original.names.index(k) for k in study["inputs"]]]
    seen = set(map(tuple, inputs))
    seen.update(map(tuple, study.get("checked_inputs", [])))
    unique = set(map(tuple, data[:, :2]))
    if seen & unique or len(unique) != len(data) or not model.get("rule"):
        return workflow.commit(
            desk,
            original,
            state,
            dict(
                kind="research",
                metrics={},
                steps=["检查冻结版本和新输入"],
                answer="复核需要已采纳的共享对象和未使用过的独立输入。未更新记忆。",
                evidence=dict(plan=["align"], checks={"fresh": False}),
            ),
            parent,
        )
    selected = desk._review_induced(model, data[:, :2], data[:, 2:])
    study["model"] = selected
    study.setdefault("checked_inputs", []).extend(data[:, :2].tolist())
    audit = selected["review"]
    outcome = (
        "撤回共享对象，恢复基础表示。"
        if audit["decision"] == "withdrawn"
        else "本批保留共享对象，仍需在其他条件下验证。"
    )
    return workflow.commit(
        desk,
        original,
        state,
        dict(
            kind="research",
            metrics={"tested": len(data)},
            steps=["核对新输入", "冻结两版系数，逐行复核", "更新共享对象记忆"],
            answer=f"用 {len(data)} 行新实测检验已冻结的公式。基础表示 RMSE 为 {audit['baseline_rmse']:.6g}，共享表示为 {audit['candidate_rmse']:.6g}。"
            + outcome,
            evidence=dict(
                plan=["align", "score", "review"],
                checks={"fresh": True},
                review=audit,
                measurements=dict(columns=columns, rows=data.tolist()),
            ),
        ),
        parent,
    )
