"""An observation is scored against the last committed question before refitting."""

import copy
from hashlib import sha256
import math
import re

import numpy as np

from . import dialogue_model, local_language
from .hypotheses import evaluate, investigate


def _id(text):
    return sha256(text[:1600].encode()).hexdigest()[:24]


def _find(bank, history):
    cases = bank.get("inquiries", {})
    for h in reversed(history):
        if h.get("role") == "assistant":
            return cases.get(_id(h["text"]))
    return None


def _curve(points):
    if len(points) < 3:
        return ""
    x, y = np.array(sorted(points)).T
    slopes = np.diff(y) / np.diff(x)
    if np.all(slopes > 0):
        return "递增，" + (
            "加速"
            if np.all(np.diff(slopes) > 0)
            else "趋缓"
            if np.all(np.diff(slopes) < 0)
            else "近线性"
        )
    if np.all(slopes < 0):
        return "递减"
    return "先降后升" if slopes[0] < 0 and slopes[-1] > 0 else "非单调"


def _check(points):
    if len(points) > 96 or len({x for x, y in points}) != len(points):
        raise ValueError("请提供至多 96 个横坐标互异的观测。")
    if any(not (abs(x) <= 1e8 and abs(y) <= 1e12) for x, y in points):
        raise ValueError("请给出有限且量级合适的观测。")


def _close(y, v):
    return v is not None and math.isclose(y, v, rel_tol=1e-5, abs_tol=1e-7)


def _predict(candidate, x):
    try:
        v = float(evaluate(candidate, x))
        return v if math.isfinite(v) else None
    except (ValueError, ArithmeticError, TypeError):
        return None


def _commit(desk, answer, case, knowledge):
    bank = dict(desk.bank)
    cases = dict(bank.get("inquiries", {}))
    cases[_id(answer)] = case
    bank["inquiries"] = dict(list(cases.items())[-24:])
    bank["concepts"] = knowledge[-32:]
    desk._commit(bank)


def _memory(knowledge, embedding):
    # The same hidden vector which conditions decoding retrieves related programs.
    def score(row):
        a, b = np.asarray(embedding), np.asarray(row["embedding"])
        return (
            float(a @ b) / (1e-9 + np.linalg.norm(a) * np.linalg.norm(b))
            + 0.03 * min(5, row["hits"])
            - 0.12 * row["misses"]
        )

    ranked = sorted(knowledge, key=score, reverse=True)
    return [r["code"] for r in ranked if r["misses"] < r["hits"] + 2][:5]


def _brief(case):
    if not case:
        return ""
    best = case["candidates"][0]
    state = "已验证" if case["status"] == "empirical" else "等待测量，当前假设"
    return f"{state} {best['code']}，公式 {best['formula']}，等待测量 x={case['query']:.12g}，已通过 {case['checks']} 次"


def _forecast(case, point):
    x, y = point
    rows = case["candidates"]
    guesses = [_predict(c, x) for c in rows]
    return dict(
        x=x,
        actual=y,
        predicted=guesses[0],
        code=rows[0]["code"],
        formula=rows[0]["formula"],
        requested=math.isclose(x, case["query"], rel_tol=1e-9, abs_tol=1e-12),
        alternatives=[
            dict(code=c["code"], prediction=v) for c, v in zip(rows, guesses)
        ],
        passed=_close(y, guesses[0]),
    )


def _search(points, semantic, local, knowledge, denied=None):
    memory = _memory(knowledge, semantic["embedding"])
    proposals = list(dict.fromkeys(local.get("proposals", []) + semantic["proposals"]))
    # A failed prediction removes the previous program's learned preference.
    # Search may still re-estimate its coefficients on all observations.
    memory = [p for p in memory if p != denied]
    proposals = [p for p in proposals if p != denied]
    exp = investigate(points, proposals, memory)
    best = exp["candidates"][0]
    exp.update(
        memory=memory,
        proposals=proposals,
        reused=best["source"] == "memory",
        points=points,
        checks=0,
        tests=[],
        counterexamples=[],
        status="hypothesis",
    )
    if best["relative"] > 1e-5:
        exp["status"] = "unsupported"
    return exp


def _update(case, new, semantic, local, knowledge):
    points = case["points"] + new
    _check(points)
    results = [_forecast(case, p) for p in new]
    misses = [r for r in results if not r["passed"]]
    first = case["candidates"][0]
    if misses:
        semantic = dialogue_model.infer(
            _curve(points), f"反例，否定 {first['code']}，等待测量"
        )
        for row in knowledge:
            if row["code"] == first["code"]:
                row["misses"] += 1
    nxt = _search(points, semantic, local, knowledge, first["code"] if misses else None)
    nxt["reused"] = case["reused"] and first["code"] == nxt["candidates"][0]["code"]
    nxt["counterexamples"] = (case["counterexamples"] + misses)[-8:]
    if case.get("simulation"):
        nxt["simulation"] = case["simulation"]
    nxt["tests"] = (case["tests"] + results)[-12:]
    nxt["previous"] = dict(code=first["code"], formula=first["formula"], tested=results)
    best = nxt["candidates"][0]
    if nxt["status"] == "unsupported" or nxt["candidates"][0]["source"] == "contrast":
        nxt["status"] = "unsupported"
        return nxt
    if misses or first["code"] != best["code"] or first["relative"] > 1e-5:
        nxt["status"] = "revised"
    elif best["source"] != "contrast":
        nxt["checks"] = case["checks"] + len(results)
        nxt["status"] = "empirical"
        # Retain the actual tested coefficients when a refit moves the function.
        if not all(_close(y, _predict(first, x)) for x, y in points):
            nxt["checks"] = 0
            nxt["status"] = "revised"
        else:
            nxt["candidates"][0] = first
            nxt["predictions"][0] = _predict(first, nxt["query"])
            if nxt["predictions"][0] is None:
                nxt["status"] = "revised"
                nxt["checks"] = 0
                nxt["candidates"][0] = best
                nxt["predictions"][0] = _predict(best, nxt["query"])
    return nxt


def _save_concept(case, knowledge, semantic):
    if case["status"] != "empirical":
        return
    best = case["candidates"][0]
    key = best["code"]
    row = next((r for r in knowledge if r["code"] == key), None)
    if row is None:
        row = dict(code=key, hits=0, misses=0)
        knowledge.append(row)
    row.update(
        embedding=semantic["embedding"], hits=row["hits"] + 1, example=best["formula"]
    )


def _summary(case):
    best = case["candidates"][0]
    parts = []
    failures = [
        r for r in case.get("previous", {}).get("tested", []) if not r["passed"]
    ]
    if failures:
        r = failures[0]
        pred = "无定义" if r["predicted"] is None else f"{r['predicted']:.9g}"
        parts.append(
            f"原假设 {r['formula']} 在 x={r['x']:.9g} 时预测 {pred}，实测为 {r['actual']:.9g}。这个反例推翻了原预测。"
        )
    if case["reused"]:
        parts.append("我复用了以前检验过的结构，重新估计了系数。")
    if case["status"] == "unsupported":
        parts.append(
            f"目前最接近的是 y = {best['formula']}，拟合误差为 {best['error']:.5g}，数据仍不足以支持这个公式。"
        )
    elif case["status"] == "empirical":
        parts.append(
            f"y = {best['formula']} 通过了 {case['checks']} 个保留或新增点的检验。这是数值证据，尚无全域证明。"
        )
    else:
        parts.append(
            f"我的{'修正' if case['status'] == 'revised' else '初步'}猜想是 y = {best['formula']}，还要用新观测检验。"
        )
    q = case["query"]
    guesses = case["predictions"]
    if len(guesses) > 1 and guesses[0] is not None:
        j = max(range(1, len(guesses)), key=lambda i: abs(guesses[i] - guesses[0]))
        parts.append(
            f"当 x={q:.12g} 时，它预测 {guesses[0]:.8g}，另一种解释 {case['candidates'][j]['formula']} 预测 {guesses[j]:.8g}。"
        )
    if case.get("simulation"):
        parts.append("这是已知物理规律的模拟。可回复「继续模拟」检验这个分歧。")
        return "".join(parts)
    parts.append(f"能测一下 x={q:.12g} 时的 y 吗？可以回复「实测为 …」。")
    return "".join(parts)


def respond(desk, m, history):
    from .cognition import NUMBER, PAIRS, SIM, infer

    from .research_table import route_data

    report = route_data(desk, m, history)
    if report is not None:
        return report
    points = [[float(x), float(y)] for x, y in PAIRS.findall(m)]
    prior = _find(desk.bank, history)
    old_kind, _ = infer(
        m, next((h["text"] for h in reversed(history) if h.get("role") == "user"), "")
    )
    if re.match(r"^(证明|验证恒等式|prove)\s*", m, re.I):
        return desk._legacy(m, history)
    if not points:
        # Accept aligned tabular x / y columns without inferring labels from generated text.
        columns = re.search(
            r"\bx\s*[:=]\s*([\d\s.,+\-eE、]+)[;，,\s]*y\s*[:=]\s*([\d\s.,+\-eE、]+)",
            m,
            re.I,
        )
        if columns:
            a, b = ([float(v) for v in re.findall(NUMBER, s)] for s in columns.groups())
            if len(a) != len(b):
                raise ValueError("两列观测的长度不同。")
            points = [list(p) for p in zip(a, b)]
    if (
        old_kind == "series"
        and not points
        and not prior
        and re.search(r"数列|递推|整数序列|下一项|sequence", m, re.I)
    ):
        return desk._legacy(m, history)
    _check(points)
    start = len(points) >= 3
    if start:
        prior = None
    support = points[:-2] if len(points) >= 5 else points
    message = m
    if len(points) >= 5:
        message = PAIRS.sub("", m) if PAIRS.findall(m) else "寻找观测规律"
        message += " " + str(support)
    context = _brief(prior) if prior else _curve(support)
    inferred = dialogue_model.infer(message, context)
    local = {}
    if desk.planner and (start or old_kind not in (*SIM, "memory", "series") or prior):
        local = local_language.plan(
            desk.planner, message, context, [] if start else history
        )
    action = local.get("action", inferred["action"])

    def decorate(result):
        result["evidence"]["language"] = dict(
            action=inferred["action"],
            confidence=inferred["confidence"],
            proposals=inferred["proposals"],
            planner={k: v for k, v in local.items() if k != "reply"},
        )
        return result

    def reply(text, kind="research", case=None):
        result = dict(kind=kind, answer=text, evidence={}, metrics={}, steps=[])
        if case:
            result["evidence"].update(
                experiment=case, formula=case["candidates"][0]["formula"]
            )
        return decorate(result)

    knowledge = copy.deepcopy(desk.bank.get("concepts", []))
    if (
        not points
        and old_kind in SIM
        and (not prior or re.search("研究|自由落体|单摆|弹簧", m))
    ):
        result = desk._legacy(m, history)
        if "observations" in result["evidence"]:
            measured = result["evidence"]["observations"]
            case = _search(measured, inferred, local, knowledge)
            holdout = result["evidence"].get("holdout", [])
            if holdout:
                case = _update(case, holdout, inferred, local, knowledge)
            case["simulation"] = old_kind
            result["answer"] += (
                f" 我还想测 x={case['query']:.8g}，这里候选预测分歧较大。回复「继续模拟」就能检验。"
            )
            _commit(desk, result["answer"], case, knowledge)
            result["evidence"]["experiment"] = case
            result["evidence"]["origin"] = "已知物理规律的模拟重发现"
            result["steps"].append("从模拟观测比较多种解释，给出可追加的区分实验")
        return decorate(result)

    if not points and (
        old_kind == "memory"
        or re.search("记得什么|记住了什么|学会了什么|学到了什么|回忆|知识库", m)
    ):
        result = desk._legacy("你学会了哪些工具？", history)
        result["evidence"]["concepts"] = [
            dict(
                code=r["code"], example=r["example"], hits=r["hits"], misses=r["misses"]
            )
            for r in knowledge
        ]
        if knowledge:
            result["answer"] += (
                f"另外有 {len(knowledge)} 种通过新点检验的结构，例如 {knowledge[-1]['example']}。"
            )
        return decorate(result)

    simulated = False
    if (
        prior
        and not points
        and prior.get("simulation")
        and re.search("继续模拟|再试一次|继续实验|再测", m)
    ):
        key = prior["simulation"]
        q = prior["query"]
        if q <= 0:
            return reply("分歧点不在该模拟器的正输入域，需改变实验区间。", case=prior)
        points = [[q, float(SIM[key][3](q))]]
        simulated = True
    if prior and not points:
        ns = [float(v) for v in re.findall(NUMBER, m)]
        observe = re.search(
            "实测|测得|测到|测量结果|观测到|结果为|实际|实际值|读数|measured|observed|^y\\s*=",
            m,
            re.I,
        )
        if (
            ns
            and not re.search("如果|假设|是否|[?？]", m)
            and (
                observe
                or re.fullmatch(NUMBER, m.strip())
                or (
                    action == "observe"
                    and not re.search(r"x\s*=|预测|估计|多少|呢|[?？]", m, re.I)
                )
            )
        ):
            if len(ns) > 2:
                return reply("请把测量结果写成一对 (x,y)，或仅回复刚才请求的 y 值。")
            points = [[ns[-2] if len(ns) > 1 else prior["query"], ns[-1]]]
        elif ns and (
            action == "predict" or re.search(r"x\s*=|预测|估计|多少|呢", m, re.I)
        ):
            x = ns[-1]
            c = prior["candidates"][0]
            value = _predict(c, x)
            if value is None:
                return reply("这个横坐标超出当前公式的可计算范围。", case=prior)
            result = reply(
                f"按当前候选 y = {c['formula']}，x={x:g} 时估计为 {value:.10g}。这是推算值。",
                "predict",
                prior,
            )
            result["evidence"]["prediction"] = value
            _commit(desk, result["answer"], prior, knowledge)
            return result
        elif (
            re.search(
                "为什么|依据|解释|适用|证明|确定|区别|下一步|怎么验证|实验|如何|why|explain",
                m,
                re.I,
            )
            or action == "explain"
        ):
            a, b = (
                min(p[0] for p in prior["points"]),
                max(p[0] for p in prior["points"]),
            )
            note = ""
            if prior["counterexamples"]:
                fail = prior["counterexamples"][-1]
                before = (
                    "无定义"
                    if fail["predicted"] is None
                    else f"{fail['predicted']:.8g}"
                )
                note = f"我改变判断的原因是，{fail['formula']} 在 x={fail['x']:.8g} 时预测 {before}，实测 {fail['actual']:.8g}。"
            text = (
                note
                + f"我用了 {len(prior['points'])} 个观测，范围是 [{a:g}, {b:g}]。我优先比较拟合误差与结构长度，并选取候选预测分歧大的位置。区间外的预测需要另行验证。"
                + _summary(prior)
            )
            _commit(desk, text, prior, knowledge)
            return reply(text, "explain", prior)

    if not points:
        if (
            old_kind in SIM
            or old_kind in ("predict", "explain", "series")
            and not local.get("reply")
        ):
            return decorate(desk._legacy(m, history))
        if local.get("action") in SIM and re.search("模拟|做实验|研究", m):
            return decorate(
                desk._legacy(
                    dict(
                        pendulum="研究单摆周期",
                        spring="弹簧的拉力和形变",
                        fall="自由落体位移",
                    )[local["action"]],
                    history,
                )
            )
        if local.get("reply") and not prior:
            result = reply(local["reply"], "discussion")
            result["evidence"]["origin"] = "本地语言模型讨论，未进行实验验证"
            return result
        if old_kind == "hello" or (action == "greet" and inferred["confidence"] > 0.7):
            return reply(
                "你好，我是凛子。有什么现象让你好奇？给我三组 (x,y)，我会比较几种解释，和你一起设计下一次测量。",
                "hello",
            )
        if prior:
            text = (
                "可以告诉我下一次实测值，问我为什么改变判断，或指定 x 来做预测。"
                + _summary(prior)
            )
            _commit(desk, text, prior, knowledge)
            return reply(text, case=prior)
        return decorate(desk._legacy(m, history))

    legacy = None
    if start:
        case = _search(support, inferred, local, knowledge)
        if len(points) >= 5:
            initial = case
            case = _update(initial, points[-2:], inferred, local, knowledge)
            case["initial_query"] = initial["query"]
            if len(points) <= 64 and len(PAIRS.findall(m)) >= 5:
                legacy = desk._legacy(m, history)
    elif prior:
        case = _update(prior, points, inferred, local, knowledge)
    else:
        return reply(
            "还需要至少三组不同的 (x,y) 才能比较规律。已有实验请在原对话中补测。"
        )
    if not case.get("simulation"):
        _save_concept(case, knowledge, inferred)
    answer = _summary(case)
    if simulated:
        answer = f"模拟器在 x={points[0][0]:.9g} 返回 {points[0][1]:.9g}。" + answer
    if legacy and "numeric_estimate" in legacy["evidence"]:
        answer = (
            f"数值模型估计为 {legacy['evidence']['numeric_estimate']:.8g}。" + answer
        )
    result = reply(answer, "samples", case)
    if legacy:
        result["metrics"].update(legacy["metrics"])
        result["steps"].extend(legacy["steps"])
        result["evidence"].update(
            {
                k: v
                for k, v in legacy["evidence"].items()
                if k not in ("formula", "counterexample", "verification")
            }
        )
        result["evidence"]["independent_fit"] = {
            k: legacy["evidence"].get(k)
            for k in ("formula", "counterexample", "verification")
        }
    result["metrics"].update(queries=len(points), hypotheses=case["tried"])
    result["steps"] += [
        "从上下文解码程序并检索历史结构",
        "用实测检验上一次固定的预测" if "previous" in case else "比较可执行假设",
        "按预测分歧选择下一次测量",
    ]
    result["evidence"]["verification"] = (
        "有限点检验通过" if case["status"] == "empirical" else "未通过独立验证"
    )
    if case["counterexamples"]:
        result["evidence"]["counterexample"] = case["counterexamples"][-1]
    _commit(desk, answer, case, knowledge)
    return result
