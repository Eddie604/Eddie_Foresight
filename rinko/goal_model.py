"""Multi-label tool requirements. Quantities are bound from source text, not generated."""

import re
from .cost import measured, timed
from functools import lru_cache
from importlib.resources import files
from io import BytesIO

import numpy as np
from .dialogue_model import features, vector

LABELS = ("forecast", "stability", "construct", "compare", "inspect", "refit", "other")
DIGITS = "零一二三四五六七八九"
QUANTITY = r"(?:[+-]?\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千]+)"
UNITS = r"(?:个|次)?\s*(?:时间步|时间间隔|间隔|采样点|采样时刻|采样周期|采样间隔|时刻|时点|时段|观测点|数据点|观测值|新点|数值|step(?:s)?|time\s*steps?|intervals?|iterations?|observations?|samples?|points?|rows?|periods?|ticks?|步|帧|期(?!限|待|望)|项(?!目)|轮|条|行|组|点|次)"


def _number(token):
    try:
        return float(token)
    except ValueError:
        pass
    token = token.replace("两", "二").replace("〇", "零")
    if all(c in DIGITS for c in token):
        return float("".join(str(DIGITS.index(c)) for c in token))
    value = unit = 0
    for c in token:
        if c in DIGITS:
            unit = DIGITS.index(c)
        else:
            value += (unit or 1) * {"十": 10, "百": 100, "千": 1000}[c]
            unit = 0
    return float(value + unit)


def quantities(message):
    """Bind a count with its unit, rejecting origin rows and backward windows."""
    candidates = []
    for m in re.finditer(r"(" + QUANTITY + r")\s*" + UNITS, message, re.I):
        prefix = message[max(0, m.start() - 24) : m.start()]
        suffix = message[m.end() : m.end() + 10]
        context = re.split(r"[，,。;；!?！？]", prefix)[-1]
        if re.search(
            r"上次的?|原先的?|此前的?|换$|另$|previous\s*$", context, re.I
        ) and not re.search("再|改|未来|往前|推演|外推", context):
            continue
        if re.search(
            r"(?:不要|不必|跳过|别|omit |skip )", context, re.I
        ) and not re.search("改|而|只|再", context):
            continue
        if re.match(
            r"(?:公式|方程|关系|模型|实验|解释|曲线|样本作为|时间序列|建议|变量|物理量|方程式|规律)",
            suffix,
        ):
            continue
        if re.search(
            r"(?:末尾|末|最?后|最近|结尾|已知|过去|前|原始|已有|最后的|倒数|last|previous|past)\s*$",
            prefix,
            re.I,
        ) and not re.search(
            "向后|往后|向前|往前|以后|之后|接下来|未来|推后", prefix[-4:]
        ):
            continue
        if re.match(
            r"(?:原始|作为|作初|出发|实测|已知|用作|初始|给定|历史|数据作为|为初|输入)",
            suffix,
        ):
            continue
        if re.search(
            r"(?:第|从|用|给定|只有|仅凭|仅取|只取|只喂|只看|保留|利用|取|共|有|这|那|每|using)\s*$",
            prefix,
            re.I,
        ):
            continue
        if m[1] == "一" and re.search(r"上$|进$|每$|同$|这$|前$", prefix):
            continue
        if re.search("行|组|条|次|点|项", m[0]) and not re.search(
            r"未来|外推|生成|算|推|接下|预测|之后|后续|再来|往|下|列出|接着|补|追加|预报|模拟|迭代|执行|滚动|新|向前",
            prefix,
            re.I,
        ):
            continue
        if re.search(
            r"(?:原表|以下|下列|如下|总计|这是|包含|共有|提供|输入|给你|已给|给出这)\s*$",
            prefix,
        ):
            continue
        candidates.append((m[0], _number(m[1])))
    dt = re.search(
        r"(?:Δt|dt\b|采样间隔|步长|time step)\s*(?:改为|设为|为|=|:|of)?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
        message,
        re.I,
    )
    # Distinguish rollout length from counts of source observations or actions.
    specific = [
        pair
        for pair in candidates
        if re.search("步|时刻|期|帧|step|period|iteration|tick", pair[0], re.I)
    ]
    return specific or candidates, float(dt[1]) if dt else None


def tokens(text):
    text = re.sub(r"[零〇一二两三四五六七八九十百千]+(?=" + UNITS + ")", "0", text)
    return features(text, "")


@lru_cache(maxsize=1)
def _load():
    with np.load(
        BytesIO(files("rinko").joinpath("goal_model.npz").read_bytes()),
        allow_pickle=False,
    ) as f:
        p = dict(f)
    return {s: i for i, s in enumerate(p.pop("vocab").tolist())}, p


def classify(message):
    vocab, p = _load()
    clauses = [message] + [
        s
        for s in re.split(r"[,，、。;\n!?？]|(?:然后|并且|同时|再把|接着)", message)
        if len(s.strip()) >= 2
    ]
    x = np.stack([vector(tokens(s), vocab) for s in clauses[:40]])
    logits = np.tanh(x @ p["W"] + p["b"]) @ p["A"] + p["a"]
    probs = 1 / (1 + np.exp(-logits))
    return {name: round(float(v), 4) for name, v in zip(LABELS, probs.max(0))}


GRID = re.compile(
    r"(?:采样间隔|步长|时间间隔|intervals?|time steps?|Δt|dt)\s*(?:依次|分别)?\s*(?:设为|改为|为|=|:|是)?\s*\[([^\]]*)\]",
    re.I,
)


def without_grid(message):
    return GRID.sub("", message)


@measured("planning")
def requirements(message, last_horizon=None):
    grid_pattern = GRID.pattern
    match = re.search(grid_pattern, message, re.I)
    intervals = None
    if match:
        try:
            intervals = [float(v) for v in re.split(r"[\s,，;；、]+", match[1].strip())]
        except ValueError:
            intervals = []
        message = message[: match.start()] + message[match.end() :]
    counts, dt = quantities(message)
    if intervals is not None:
        counts.append(("间隔列表", float(len(intervals))))
    from .operation import interpret

    operation = interpret(message)
    refit = operation["refit"]
    scores = classify(message)
    actions = {k for k in LABELS[:4] if scores[k] > 0.52}
    if (
        not counts
        and scores["refit"] > 0.82
        and max(scores[k] for k in LABELS[:4]) < scores["refit"] - 0.18
    ):
        actions.clear()
    blocked = set()
    for clause in re.split("[，,;。！？]", message):
        neg = re.search(
            r"(?:先不|暂不|先别|不再|不要|别再|不必|放下|跳过|不做|无需|不需要|禁止|omit |skip |without )(.+)",
            clause,
            re.I,
        )
        if neg:
            if counts and quantities(neg[1])[0]:
                # A vetoed length does not cancel a separately requested rollout.
                continue
            non = classify(neg[1])
            blocked.update(k for k in LABELS[:4] if non[k] > 0.8)
    if scores["construct"] < 0.83 and scores["stability"] > 0.9:
        actions.discard("construct")
    actions.difference_update(blocked)
    if counts:
        actions.add("forecast")
    horizon = None
    reason = None
    if counts:
        choices = {v for _, v in counts}
        if len(choices) != 1:
            reason = "存在多个不同的步数，请指定本次需要的预测长度。"
        else:
            h = counts[-1][1]
            if not 1 <= h <= 4096 or not h.is_integer():
                reason = "单次预测的步数应为 1 到 4096 的整数。"
            else:
                horizon = int(h)
    elif actions and (dt is not None or not re.search(r"[0-9]+", message)):
        horizon = last_horizon
    if (
        not counts
        and "forecast" in actions
        and last_horizon
        and re.search(r"\d", message)
        and dt is None
    ):
        reason = "本轮含有未绑定的数字，无法确定新的预测长度。请明确所需步数。"
    if dt is not None and not 0 < dt < 1e12:
        reason = "未来采样间隔应为有限正数。"
    if "construct" in blocked:
        actions.discard("compare")
    if "forecast" in blocked:
        actions.difference_update(("forecast", "compare", "stability"))
    if intervals is not None and (
        not intervals or dt is not None or not all(0 < v < 1e12 for v in intervals)
    ):
        reason = "请给出一组有限正的未来时间间隔，勿同时指定固定步长。"
        intervals = None
    if operation["paired"]:
        actions.add("paired")
        if not counts and not operation["stress"] and scores["construct"] < 0.75:
            actions = {"paired"}
    if operation["stress"] and "stability" not in blocked:
        actions.add("stress")
    if "stability" in actions and not counts and not horizon:
        actions.discard("stability")
        actions.add("stress")
        if scores["forecast"] < 0.92:
            actions.discard("forecast")
    # A field inspection does not inherit an old forecast horizon.
    trajectory = bool(
        re.search(
            r"混沌|李雅普|吸引子|长[时期]统计|初值敏感|lyapunov|chaos|chaotic|attractor",
            message,
            re.I,
        )
    )
    inspection = bool(
        re.search(
            r"简化.{0,8}(方程|模型|表示|公式)|(?:方程|公式|模型).{0,10}(简化|精简|压缩)|逐项消融|自由参数|共享参数|参数约束|simplif\w* .{0,18}(?:equation|model)|ablat\w* .{0,12}term",
            message,
            re.I,
        )
    )
    if "construct" in blocked:
        trajectory = inspection = False
    if trajectory or inspection:
        if not counts and dt is None and intervals is None and not reason:
            actions = {"construct"}
            horizon = None
            reason = None
        else:
            actions.add("construct")
    return dict(
        operation=operation,
        intervals=intervals,
        refit=refit,
        blocked=sorted(blocked),
        scores=scores,
        trajectory=trajectory,
        inspect_equations=inspection,
        actions=sorted(actions),
        horizon=horizon,
        interval=dt,
        quantities=[key for key, _ in counts],
        issue=reason,
    )


@measured("planning")
def extend(plan, model, message, previous):
    """The local model suggests tool dependencies, never numbers or executable code."""
    from .local_language import AVAILABLE, _request
    from .research_cycle import OPERATORS
    from http.client import HTTPException
    import json

    if model not in AVAILABLE:
        return
    schema = dict(
        type="object",
        properties={
            "tools": dict(
                type="array", items=dict(type="string", enum=list(LABELS)), maxItems=6
            ),
            "operators": dict(
                type="array",
                items=dict(type="string", enum=list(OPERATORS)),
                maxItems=2,
            ),
        },
        required=["tools", "operators"],
    )
    try:
        result = timed(
            "language",
            _request,
            "/api/chat",
            dict(
                model=model,
                stream=False,
                format=schema,
                keep_alive="3m",
                options=dict(temperature=0, num_predict=68, num_ctx=2048, num_gpu=0),
                messages=[
                    dict(
                        role="system",
                        content="为研究请求选择操作，允许多选。forecast 联合外推，stability 奇异性检查，construct 构造变量与连续方程，compare 对照回测，inspect 查看证据，refit 重新拟合，other 其他。根据用户描述和历史反馈，为共享投影提出至多两种值得细搜的一元变换 operators。没有依据时返回空列表。",
                    ),
                    dict(
                        role="user",
                        content="已有对象 "
                        + str(previous["names"])
                        + "。前次实测对照 "
                        + str(previous.get("last_validation", {}).get("scores", {}))[
                            :420
                        ]
                        + "。"
                        + message[:720],
                    ),
                ],
            ),
            timeout=12,
        )
        plan["model_cost"] = {
            key: result.get(key)
            for key in (
                "prompt_eval_count",
                "eval_count",
                "total_duration",
                "load_duration",
                "eval_duration",
                "prompt_eval_duration",
            )
        }
        payload = json.loads(result["message"]["content"])
        proposed = payload["tools"]
        operators = payload.get("operators", [])
        if not isinstance(operators, list):
            raise ValueError
        operators = list(dict.fromkeys(k for k in operators if k in OPERATORS))[:2]
        if not isinstance(proposed, list):
            raise ValueError
        accepted = [
            k
            for k in proposed
            if k in LABELS[:4]
            and k not in plan["blocked"]
            and plan["scores"][k] > 0.3
            and not ("forecast" in plan["blocked"] and k in ("stability", "compare"))
            and not ("construct" in plan["blocked"] and k == "compare")
        ]
        plan["language_tools"] = dict(
            proposed=proposed, accepted=accepted, operators=operators, model=model
        )
        plan["actions"] = sorted(set(plan["actions"] + accepted))
    except (OSError, HTTPException, ValueError, KeyError, TypeError):
        plan["language_tools"] = dict(
            model=model, error="本地规划器无有效结果，沿用本地分类网络"
        )


@measured("planning")
def schedule(intent):
    # Request-specific DAG. Only materialize prerequisites of requested products.
    deps = {
        "load": (),
        "forecast": ("load",),
        "stability": ("forecast",),
        "paired": ("load",),
        "stress": ("load",),
        "construct": ("load",),
        "alternative": ("construct", "forecast"),
        "compare": ("alternative",),
        "experiment": ("alternative",),
        "check": (),
    }
    queue = []

    def visit(name):
        if name in queue:
            return
        for d in deps[name]:
            visit(d)
        queue.append(name)

    goals = set(intent["actions"])
    if (
        intent["horizon"]
        and "construct" in goals
        and "forecast" not in intent.get("blocked", ())
    ):
        goals.add("alternative")
    if "stability" in goals and intent.get("version", "original") == "original":
        goals.add("stress")
    if "forecast" in goals and "stability" not in intent.get("blocked", ()):
        goals.add("stability")
    if (
        goals.intersection(("forecast", "compare", "stability"))
        and intent.get("version", "original") == "original"
    ):
        goals.add("paired")
    if goals.intersection(("compare", "alternative")):
        goals.add("experiment")
    for k in deps:
        if k in goals:
            visit(k)
    visit("check")
    return queue
