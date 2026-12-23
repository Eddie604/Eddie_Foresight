"""Optional local semantic planner. No remote URLs or model-generated Python."""

from http.client import HTTPConnection, HTTPException
import json
import os
import re
from time import perf_counter

ACTIONS = (
    "research",
    "observe",
    "predict",
    "explain",
    "recall",
    "greet",
    "other",
    "pendulum",
    "spring",
    "fall",
)
AVAILABLE = ("qwen2.5:0.5b", "qwen2.5:7b")
SCHEMA = dict(
    type="object",
    properties={
        "action": dict(type="string", enum=list(ACTIONS)),
        "proposals": dict(
            type="array",
            items=dict(
                type="string",
                enum="x|poly2|poly3|power|log|exponential|exp|abs|sq|sqrt|sin|cos|inv|inc sq|dec sq|sq mul|sq sq|sq inv|sq sin|sq cos|sin sq|cos sq|inv sq|inc inv|dec inv|inc sqrt|sq inc sqrt|inc sq inv|sq inc inv|sin mul|cos mul".split(
                    "|"
                ),
            ),
            minItems=3,
            maxItems=4,
        ),
        "reply": dict(type="string"),
    },
    required=["action", "proposals", "reply"],
)

INSTRUCTIONS = """你是本地科研助手凛子的语义规划器。根据当前输入、对话和实验状态返回JSON。
action选 research研究新观测、observe补充实测、predict代入、explain解释、recall回忆、
pendulum单摆模拟、spring弹簧模拟、fall自由落体模拟、greet问候或other讨论。
proposals给出三个不同的函数结构，避免重复，先考虑未被反例否定的简单规律。每个是空格分隔的操作序列，起点x，可用
sq平方、sqrt开方、inv取倒数、inc加一、dec减一、mul乘以x、sin、cos，也可直接用 x、poly2、poly3、power、exponential、abs、log、exp。
系数和截距由实验器拟合，禁止代码。
reply只用简短自然中文回答或提出具体探索思路，至多三句话。没有实测不得声称已完成实验，不能声称已经证明或写入记忆。"""


def _request(path, body=None, timeout=1):
    conn = HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        conn.request(
            "GET" if body is None else "POST",
            path,
            None if body is None else json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        reply = conn.getresponse()
        if reply.status != 200:
            raise ValueError("local service unavailable")
        return json.loads(reply.read(131072))
    finally:
        conn.close()


def select(default="off"):
    model = os.environ.get("RINKO_LOCAL_MODEL", default)
    if model in AVAILABLE:
        return model
    if model == "auto":
        try:
            names = [m["name"] for m in _request("/api/tags")["models"]]
            return AVAILABLE[0] if AVAILABLE[0] in names else None
        except (OSError, HTTPException, ValueError, TypeError, KeyError):
            pass
    return None


def plan(model, message, context, history):
    if model not in AVAILABLE:
        return {}
    t = perf_counter()
    chat = not context and not re.search(r"\(.*[,;].*\)|\[\[", message)
    messages = [
        dict(
            role="system",
            content=(
                "你叫凛子，是帮助人研究数学和物理的智能助手。用简洁的中文直接回答，不重复提问，不编造实验结果。能从三对(x,y)开始研究。"
                if chat
                else INSTRUCTIONS
            ),
        )
    ]
    for row in history[-4:]:
        if row.get("role") in ("user", "assistant"):
            messages.append(dict(role=row["role"], content=row["text"][:400]))
    messages.append(
        dict(role="user", content=message if chat else context[:300] + "\n" + message)
    )
    try:
        result = _request(
            "/api/chat",
            dict(
                model=model,
                messages=messages,
                stream=False,
                format="" if chat else SCHEMA,
                keep_alive="3m",
                options=dict(temperature=0, num_predict=185, num_ctx=2048, num_gpu=0),
            ),
            timeout=24,
        )
        text = result["message"]["content"]
        out = (
            dict(action="other", proposals=[], reply=text.strip())
            if chat
            else json.loads(text)
        )
        if (
            out["action"] not in ACTIONS
            or not isinstance(out["reply"], str)
            or not isinstance(out["proposals"], list)
        ):
            raise ValueError("invalid response")
        return dict(
            model=model,
            action=out["action"],
            reply=out["reply"][:440],
            proposals=list(
                dict.fromkeys(
                    p
                    for p in out["proposals"][:5]
                    if isinstance(p, str) and len(p) < 50
                )
            ),
            tokens=result.get("eval_count"),
            input_tokens=result.get("prompt_eval_count"),
            ms=round((perf_counter() - t) * 1000),
        )
    except (OSError, HTTPException, ValueError, KeyError, TypeError):
        return dict(
            model=model,
            error="本地规划器无有效输出",
            ms=round((perf_counter() - t) * 1000),
        )
