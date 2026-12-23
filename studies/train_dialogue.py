"""Reproduce the CPU dialogue checkpoint. No user dialogues or network access."""

import json
from collections import Counter
from pathlib import Path
import random
import time

from rinko.dialogue_model import (
    ACTIONS,
    OPS,
    STOP,
    WIDTH,
    features,
    vector,
    _encode,
    _decode,
    _infer,
)
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED = 20791
WORDS = {
    "research": "研究这些数据|帮我找出规律|请拟合关系|发现一个公式|这个实验有什么规律|能推导公式吗|从测量值提出假设|分析下面这批观测|探索物理规律|找函数|fit data|find formula|discover the relation|investigate observations|study an experiment",
    "observe": "测出来了|测量值是|结果为|实验得到|我刚测到|追加数据|新观测|实测|实际是|和你说的不一样|测完了|反例|补充一组|补测的点|measured|new observation|counterexample|actual value|measurement is",
    "predict": "预测一下|代入计算|求输出|估计|当 x 等于多少时|如果 x 取这个值呢|预测下一个|帮我外推|算出来是多少|x 等于几时的值|predict|evaluate at|what if x equals|estimate the value",
    "explain": "为什么|为什么这样设计实验|解释结论|依据是什么|如何验证|这个结论可靠吗|说说适用条件|存在什么反例|请解释你做了什么|详细讲讲|能证明吗|还能怎样区分|你怎么知道的|why|explain your decision|assumptions|show the reasoning|is that proven",
    "recall": "记住了哪些知识|你学到了什么|你还记得什么|列出已学工具|展示记忆|你之前发现了什么|上次学过的公式|列出历史研究|能复用哪些知识|回顾一下|查看工具库|recall|what have you learned|show memory|list saved tools",
    "greet": "你好|嗨|早上好|晚上好|很高兴认识你|在吗|你是谁|凛子你好呀|介绍一下你自己|你能做什么|你有哪些能力|谢谢你|hello|hi|nice to meet you|who are you|what can you do|thanks",
    "other": "今天天气怎么样|推荐电影|帮我做饭|股票涨了吗|写一首诗|翻译这段文字|介绍一本书|没有更多信息|好的|不知道|我喜欢音乐|how is the weather|tell a story|write a poem|play music|book a hotel",
}
# Separate phrasings for a narrow, synthetic generalization check.
NOVEL = {
    "research": "这些点遵循怎样的关系|对这份样本做个拟合|analyze data and find an equation",
    "observe": "补测结果如下|读数和预期不同|my measured result was",
    "predict": "替我预测对应的数值|换个输入再代入|estimate y for this input",
    "explain": "为何选择这个实验|这条规律的适用范围是什么|explain the evidence",
    "recall": "你过去都积累了哪些工具|把记忆里的研究列出来|what tools did you learn",
    "greet": "你好凛子同学|你能帮我做哪些事情|hello there",
    "other": "写段小说|帮忙规划一下旅游|recommend a movie",
}
CLUES = {
    "inc": "直线|一次函数|匀速|比例|线性|正比|等差|弹簧|linear|straight line",
    "sq": "平方|二次|加速|递增加速|抛物线|自由落体|quadratic|square",
    "inv": "反比|倒数|双曲线|乘积不变|inverse|reciprocal",
    "sqrt": "根号|开方|平方根|单摆|递增趋缓|摆长和周期|square root|pendulum",
    "sq mul": "立方|三次|体积|cube|cubic",
    "sin": "正弦|周期|波动|振荡|sinusoidal|sine wave",
    "cos": "余弦|波动|振荡|周期|cosine",
    "inc sq": "先加一再平方|左移的抛物线|先降后升|shifted quadratic",
    "dec sq": "先减一再平方|右移的抛物线|先降后升|shifted quadratic",
    "sq sq": "四次方|四次曲线|fourth power",
    "inc inv": "平移的倒数|加一再取倒数|shifted reciprocal",
    "inc sqrt": "加一再开方|平移的根式|shifted root",
    "sq sin": "平方后取正弦|变频波动|sine of square",
}
CODE = list(CLUES)
PRIMITIVES = ("sq", "inc", "inv", "sqrt", "sq mul", "sin", "cos")
HISTORY = (
    "",
    "等待测量",
    "等待测量，当前假设 ",
    "已验证 ",
    "反例，否定 ",
    "counterexample ",
    "verified ",
)


def examples(seed, n, held=False):
    rng = random.Random(seed)
    choose = rng.choice

    def sample(s):
        return choose(s.split("|"))

    rows = []
    for j in range(n):
        code = choose(CODE)
        alt = choose([c for c in PRIMITIVES if c != code])
        cue = sample(CLUES[code])
        scope = choose(HISTORY)
        context = scope + (code if scope.endswith(" ") else "")
        y = choose(ACTIONS)
        q = sample((NOVEL if held else WORDS)[y])
        if y == "research":
            q += choose([" (1,2) (3,4) (5,8)", " x=0,1,2 y=1,2,3", " (2,5) (3,6)", ""])
            if rng.random() < 0.8:
                q += " " + cue
            else:
                code = choose(PRIMITIVES)
        elif y in ("observe", "predict"):
            q += choose([" x=1.3", " 22", " (3,4)", " 1,2", ""])
            if "反例" in context or "counterexample" in context:
                code = alt
            elif not context:
                code = choose(PRIMITIVES)
        else:
            code = ""
        if j % 6 == 0:
            # Identical utterance, different action and target under context.
            q = choose(["3.2", "x=8", "(2,6)", "4", "3, 8"])
            if scope in HISTORY[1:3]:
                y = "observe"
            elif scope in HISTORY[4:6]:
                y, code = "observe", alt
            elif scope:
                y = "predict"
            else:
                y, code = "other", ""
        elif j % 6 == 1:
            y = choose(["research", "observe"])
            q = choose(
                [
                    "继续研究",
                    "重新拟合",
                    "换一个假设",
                    "请再试试",
                    "继续",
                    "try again",
                    "update",
                    "(2,4)",
                ]
            )
            if rng.random() < 0.5:
                context = choose(["当前假设 ", "已验证 ", "verified "]) + code
            else:
                context = (
                    choose(["反例，否定 ", "counterexample ", "反例，当前假设 "]) + code
                )
                code = alt
            if q == "(2,4)":
                y = "observe"
            else:
                y = "research"
        if rng.random() < 0.4:
            q = choose(["凛子，", "帮我", "麻烦你", "请你", "Rinko, ", "please "]) + q
        rows.append((q, context, y, code))
    return rows


def train(rows):
    bag = [features(q, c) for q, c, _, _ in rows]
    counts = Counter(k for f in bag for k in f)
    vocab = {token: i for i, (token, _) in enumerate(counts.most_common(2100))}
    x = np.stack([vector(f, vocab) for f in bag])
    targets = np.array([ACTIONS.index(y) for _, _, y, _ in rows])
    labels = np.full((len(rows), 5), -1, dtype=int)
    for i, (_, _, _, code) in enumerate(rows):
        if code:
            seq = [OPS.index(w) for w in code.split()] + [STOP]
            labels[i, : len(seq)] = seq
    rng = np.random.default_rng(SEED)

    def init(a, b, s=0.11):
        return rng.normal(0.0, s, (a, b)).astype(np.float32)

    def zeros(n):
        return np.zeros(n, dtype=np.float32)

    p = dict(
        W=init(len(vocab), WIDTH, 0.05),
        b=zeros(WIDTH),
        A=init(WIDTH, len(ACTIONS)),
        a=zeros(len(ACTIONS)),
        R=init(WIDTH, WIDTH),
        E=init(STOP + 1, WIDTH),
        V=init(WIDTH, STOP + 1),
        v=zeros(STOP + 1),
    )
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(w) for k, w in p.items()}
    for step in range(1, 701):
        batch = rng.integers(len(rows), size=96)
        X = x[batch]
        h, da = _encode(X, p)
        da[np.arange(len(batch)), targets[batch]] -= 1
        g = {k: np.zeros_like(w) for k, w in p.items()}
        g["A"] = h.T @ da
        g["a"] = da.sum(0)
        dh = da @ p["A"].T
        prev = np.zeros_like(h)
        token = np.full(len(batch), STOP, dtype=int)
        steps = []
        for next_token in labels[batch].T:
            mask = next_token >= 0
            if not mask.any():
                break
            z, q = _decode(h, prev, token, p)
            q[np.arange(len(batch)), next_token] -= 1
            q[~mask] = 0
            steps.append((z, q, prev, token))
            prev, token = z, np.where(mask, next_token, STOP)
        dz = np.zeros_like(h)
        for z, q, prev, token in reversed(steps):
            g["V"] += z.T @ q
            g["v"] += q.sum(0)
            du = (q @ p["V"].T + dz) * (1 - z * z)
            g["R"] += prev.T @ du
            np.add.at(g["E"], token, du)
            dh += du
            dz = du @ p["R"].T
        dh *= 1 - h * h
        g["W"] = X.T @ dh
        g["b"] = dh.sum(0)
        for k in p:
            grad = g[k] / len(batch)
            m[k] = 0.9 * m[k] + 0.1 * grad
            v[k] = 0.999 * v[k] + 0.001 * grad**2
            rate = 0.013 if step < 500 else 0.005
            p[k] -= (
                rate
                * m[k]
                / (1 - 0.9**step)
                / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-7)
            )
    return vocab, p


def main():
    start = time.perf_counter()
    cpu = time.process_time()
    rows = examples(SEED, 8500)
    vocab, p = train(rows)
    dest = ROOT / "rinko/dialogue_model.npz"
    np.savez_compressed(dest, **p, vocab=list(vocab), actions=ACTIONS, ops=OPS)
    report = dict(
        seed=SEED,
        training_examples=len(rows),
        steps=700,
        batch=96,
        parameters=sum(w.size for w in p.values()),
        checkpoint_bytes=dest.stat().st_size,
        training_seconds=time.perf_counter() - start,
        training_cpu=time.process_time() - cpu,
        scope="Synthetic bilingual templates. Novel phrasings for base actions. Cue, numeric and retry generation shared. No external or user data.",
    )
    tests = examples(SEED + 1, 1400, True)
    for mode in ("full", "no_history"):
        scores = Counter()
        for q, c, y, code in tests:
            out = _infer(q, c if mode == "full" else "", vocab, p)
            scores["n"] += 1
            scores["action_ok"] += int(out["action"] == y)
            if code:
                scores["programs"] += 1
                scores["program_top1"] += int(code == out["proposals"][0])
                scores["program_top3"] += int(code in out["proposals"][:3])
        for code in CODE:
            out = _infer(
                "继续研究", ("反例，否定 " + code) if mode == "full" else "", vocab, p
            )
            scores["rejected_still_first"] += int(code == out["proposals"][0])
            scores["rejected_in_top3"] += int(code in out["proposals"][:3])
        scores["rejections"] = len(CODE)
        report[mode] = dict(scores)
    report["evaluation_seconds"] = (
        time.perf_counter() - start - report["training_seconds"]
    )
    (ROOT / "studies/dialogue_training.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print(report)


if __name__ == "__main__":
    main()
