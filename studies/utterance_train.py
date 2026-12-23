"""Run python -B -m studies.utterance_train from the source root. NumPy only."""

from collections import Counter
from pathlib import Path
import json
import time
from rinko.utterance import LABELS, THRESHOLD, infer, tokens, vectorize
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "rinko/utterance.npz"
SEED = 604
# Synthetic bilingual utterances. No user transcripts or imported corpora.
BANK = {
    "series": (
        "数列 2,4,6,8|1 4 9 16 找规律|序列 1，1，2，3，5|下一项是什么|数列的递推关系|分析数列|猜测通项公式|这串数字的规律|找出下一个数|2,4,8,16,32|研究数列 1,2,4,8 的规律|整数序列通项|求数列的通项|3 6 12 24 48|接着填数",
        "sequence 3,5,7,9|next term|find recurrence|guess the sequence rule|predict the next number|integer sequence|continue 4 8 12 16|pattern in these numbers|find a closed form|series 1,3,6,10",
    ),
    "samples": (
        "拟合数据|研究这些观测|推断函数关系|根据坐标点发现公式|从样本推导曲线|从数据找公式|观测点 (1,2) (2,4) (3,6)|拟合这些点|寻找规律 (0,0),(1,1),(2,4)|输入输出数据|测量值 (1,3) (2,6)|用观测数据建立模型|点对 (1,2)(3,4)(5,6)|(0,1) (1,4) (2,9) (3,16)|回归拟合|实验数据求函数",
        "fit observations|estimate an equation from data|fit the data (1,2) (3,4)|find a function through points|infer the formula from samples|regression on measured values|curve fitting|analyze these pairs|input output examples|observations (0,1),(1,2),(2,3)",
    ),
    "pendulum": (
        "单摆|单摆实验|探索摆长对周期的影响|摆长和周期|数学摆的规律|摆动的周期|改变摆绳长度|研究钟摆的周期|单摆的物理规律|绳长对摆动的影响|测量摆长|摆锤实验",
        "simple pendulum|pendulum period|effect of changing pendulum length|swing period|oscillation of a pendulum|period and string length|run a pendulum experiment",
    ),
    "spring": (
        "弹簧实验|弹簧的弹力|弹簧形变|研究弹簧|弹力和伸长量|胡克定律|胡克实验|伸长和力的关系|弹性系数|弹簧伸长量|弹性形变|劲度系数",
        "spring force|test Hooke's law|stretching a spring|spring extension experiment|force versus elongation|elastic force|spring stiffness|verify Hooke law",
    ),
    "fall": (
        "自由落体|物体下落|落体运动|下落距离和时间|重力加速度与落体|下落位移|自由下落的规律|从高处落下|自由落体实验|研究小球自由下落|重力下落",
        "free fall|falling object|drop a ball|falling bodies|distance fallen over time|freefall experiment|gravity and falling motion|vertical drop",
    ),
    "predict": (
        "代入 x=8|预测 x 为 2 的值|刚才的公式在 x=4 时是多少|外推 x=6|代入 5|用上一个公式计算 x=10|求 f(7)|当 x 等于 12|x=13|根据刚才结果预测|代入负数 x=-2|把 7 代进去|输入为3时的结果",
        "predict for x=3|evaluate at x=9|substitute 8|find f(13)|use the previous formula at 8|give a prediction at 3|compute when x is 10|what is f(3)",
    ),
    "memory": (
        "你学会了什么|记忆库|列出数学工具|还记得什么|长期记忆|你已经学会了哪些工具|有哪些新知识|我的工具库|查看历史知识|保存的公式|你记住了什么|记忆列表|展示知识库|看一下已有的模型",
        "show your memory|list learned tools|what have you learned|stored formulas|learned concepts|what do you remember|your knowledge base|saved models",
    ),
    "explain": (
        "解释结果|这一步怎么来的|为什么|解释一下|推导过程|你是如何发现的|解释上次结果|如何验证|有什么依据|刚才的公式怎么得出的|给出证据|你怎么知道|这个结论可靠吗|能证明吗|解释这个公式",
        "explain this|show the derivation|why|how did you get that|explain the last result|what is the evidence|show your reasoning|can you prove it|how reliable is it",
    ),
    "hello": (
        "你好|你好呀|凛子|在吗|早上好|你是谁|介绍自己|嗨|下午好|晚上好|你会什么|帮助|你能做什么|怎么使用|打个招呼|你好凛子",
        "hello|hi|who are you|good morning|what can you do|help|hey rinko|introduce yourself|how are you|greetings",
    ),
    "unknown": (
        "明天天气|去旅行|一首诗|买一张车票|写一封信|写段代码|翻译|唱歌|深度学习|网上搜索|股票价格|清除全部|今天几号|煮饭|电子电路|求微积分|量子力学|解方程|未知|随便聊聊|推荐电影|北京|画一幅画|太阳系|机器视觉|化学反应|圆周运动|他是谁|新闻|随便说说|1+2|再见|物理学|查询记忆卡价格|弹簧床价格|1小时|今天天气怎么样",
        "weather forecast|write a song|what time is it|buy a ticket|joke|text translation|delete everything|football|capital of France|quantum mechanics|calculate 3+4|who won|computer science|price|search the web|stock market|news|spring festival|spring flowers|fall foliage|memory card|forget everything|tv series|cook dinner|a movie|French revolution|solve an integral|binary trees|electricity|thanks|goodbye",
    ),
}

def training():
    rows = []
    for label, (cn, en) in BANK.items():
        for stems, prefixes in [(cn, ("", "请", "帮我", "研究一下")), (en, ("", "please ", "can you ", "study "))]:
            for stem in stems.split("|"):
                for i, prefix in enumerate(prefixes):
                    rows.append((prefix + stem, "" if i < 3 else "samples", label))
    for q in ("那8呢", "换成12呢", "7呢", "what about 4", "and 17", "那如果是5呢", "改成 2.5"):
        for prev in LABELS[:5]:
            rows.append((q, prev, "predict"))
        for prev in ("", "unknown"):
            rows.append((q, prev, "unknown"))
    return rows


def fit(X, Y):
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.08, (X.shape[1], 32)).astype("f")
    V = rng.normal(0, 0.16, (32, Y.shape[1])).astype("f")
    b = np.zeros(32, "f")
    c = np.zeros(Y.shape[1], "f")
    params = (W, b, V, c)
    m, v = ([np.zeros_like(p) for p in params] for _ in range(2))
    step = 0
    for _ in range(35):
        indices = rng.permutation(len(X))
        for start in range(0, len(X), 96):
            idx = indices[start:start + 96]
            x = X[idx].copy()
            nz = x.nonzero()
            x[nz] *= (rng.random(len(nz[0])) > 0.17) / 0.83
            h = np.tanh(x @ W + b)
            scores = h @ V + c
            p = np.exp(scores - scores.max(axis=1, keepdims=True))
            d = (p / p.sum(axis=1, keepdims=True) - Y[idx]) / len(idx)
            dh = (d @ V.T) * (1 - h*h)
            step += 1
            for j, (param, grad) in enumerate(zip(params, (x.T @ dh, dh.sum(0), h.T @ d, d.sum(0)))):
                m[j] *= .9
                m[j] += .1 * grad
                v[j] *= .999
                v[j] += .001 * grad**2
                param -= .016 * (m[j] / (1 - .9**step)) / (np.sqrt(v[j] / (1 - .999**step)) + 1e-8)
    return params


def main():
    start = time.perf_counter()
    cpu = time.process_time()
    data = training()
    features = [tokens(q, prev) for q, prev, _ in data]
    df = Counter(k for row in features for k in row)
    vocab = {k: i for i, k in enumerate(sorted(k for k, f in df.items() if f >= 3))}
    X = np.stack([vectorize(q, vocab) for q in features])
    Y = np.eye(len(LABELS), dtype="f")[[LABELS.index(y) for _, _, y in data]]
    W, b, V, c = fit(X, Y)
    np.savez_compressed(WEIGHTS, W=W, b=b, V=V, c=c, labels=LABELS, vocab=list(vocab))
    summary = {
        "seed": SEED,
        "protocol": "Synthetic intent labels and separate author-written probes. Not an external language benchmark.",
        "train_count": len(data),
        "train_unique": len({(q,p) for q,p,_ in data}),
        "vocabulary": len(vocab),
        "abstention_threshold": THRESHOLD,
        "parameters": sum(p.size for p in (W, b, V, c)),
        "checkpoint_bytes": WEIGHTS.stat().st_size,
        "fit_cpu_s": time.process_time() - cpu,
        "fit_wall_s": time.perf_counter() - start,
    }
    evaluate(summary, X, Y, vocab, data)
    print({k:v for k,v in summary.items() if k != 'rows'})
    (ROOT / "studies/utterance_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def evaluate(summary, X, Y, vocab, data):
    rows = []
    for key, cases in PROBES.items():
        for q in cases.split("|"):
            prev = ""
            if "::" in q:
                prev, q = q.split("::")
            assert (q, prev) not in {(t, p) for t, p, _ in data}
            t0 = time.perf_counter_ns()
            label, score = infer(q, prev)
            elapsed = time.perf_counter_ns() - t0
            similarities = X @ vectorize(tokens(q, prev), vocab)
            nn = LABELS[int(Y[similarities.argmax()].argmax())] if similarities.max() > 0 else "unknown"
            rows.append(dict(message=q, context=prev, expected=key, predicted=label,
                             no_context=infer(q)[0], score=round(score, 5), nearest=nn,
                             inference_ns=elapsed))
    summary.update(probes=len(rows),
                   correct={k: sum(row["expected"] == row[k] for row in rows)
                            for k in ("predicted","nearest","no_context")},
                   ood_false_accepts=sum(r["expected"] == "unknown" and r["predicted"] != "unknown" for r in rows),
                   ood_total=sum(row["expected"] == "unknown" for row in rows),
                   inference_wall_ms_including_load=sum(row["inference_ns"] for row in rows) / 1e6,
                   rows=rows)


PROBES = {
    "series": "猜一猜下面的数列有何规律 2、5、10、17、26|帮我找这个序列的下一项|can we extrapolate an integer series?|what comes after 0,1,1,2,3,5,8?|递推式能从 3 9 27 81 推出来吗",
    "samples": "测出了 (1,4) (2,7) (3,10)，能找到关系吗|给一堆散点找拟合函数|infer a curve from the experimental data|what fits (0,3) (1,7) (2,11)?|从观测中找出自变量和因变量之间的关系",
    "pendulum": "加长钟摆会改变周期吗|探索一下单摆的运动吧|measure the period of a swinging pendulum|why does the length of a pendulum matter|想了解小球来回摆动的快慢",
    "spring": "把弹簧拉长需要多大的力|能帮我测一下劲度系数吗|how much does a loaded spring stretch|check the force extension relation|探究橡皮筋的弹力",
    "fall": "一块石头自由下落有多快|你能测下重力加速度吗|how far does a ball fall under gravity|simulate a dropped object's free fall|高空抛物的轨迹",
    "predict": "series::那换成11呢|samples::and 6?|spring::what about 18?|predict the outcome for x=−12|给我算下 f(25) 的值",
    "memory": "告诉我你掌握了哪些工具|查看凛子的知识库|what have you learned so far?|display your saved equations|我前天教过你什么",
    "explain": "samples::上面的结果怎么推的|series::为什么这样判断|spring::what led to that conclusion|why should I trust the result|能否讲一下推理的证据",
    "hello": "凛子晚上好呀|介绍一下你的能力|good afternoon Rinko|hello there|你好，你都会做些什么",
    "unknown": "南京今天会下雨吗|你知道洛伦兹变换吗|给我编一首童谣|如何烤面包|麻烦评价一下新款电脑|book me a flight|find the derivative of a sine wave|let us play chess|what is an operating system|how to get a good night's sleep|x86 processor|what about 18?|给我搜索相关论文|请解释量子色动力学|计算 37 × 28",
}

if __name__ == "__main__":
    main()
