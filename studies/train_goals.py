"""Train a small compositional goal classifier from independent capability phrases."""

import json
from pathlib import Path
import time
import numpy as np
from rinko.goal_model import LABELS, tokens, classify
from rinko.dialogue_model import vector

PHRASES = {
    "forecast": "向前外推|生成未来样本|给出之后的轨迹|逐步迭代|从初值演算|做预测|自由递推|推进状态|联立计算|往后算|未来几个时刻|计算接下来的观测|模拟后续走势|从终点继续|用这些式子推演|运行刚才的函数|输出每个时刻的值|连续滚动|forecast ahead|joint rollout|predict future values|simulate from the end|iterate the equations|extrapolate|continue the projection",
    "stability": "检查数值稳定性|检测奇点|有没有不稳定|检查奇异性|找分母接近零的位置|爆炸和发散风险|是否越界|数值安全|排查不连续和溢出|除零风险|找出计算异常|会崩溃吗|稳定吗|稳定区间|diagnose singularities|audit denominators|test numerical stability|detect divergence",
    "construct": "重新构造模型|设计新坐标|合成新变量|创造中间量|构造中间变量|归纳共同机制|寻找共同作用|提取公共项|理解相互作用|推导微分方程|转为连续形式|建立连续模型|还原连续动力学|修改更新律|用隐变量表示|发明新对象|换个表示|耦合规律|推导运动方程|寻找共同驱动因素|shared force|infer continuous dynamics|new coordinates|discover a common factor|reconstruct differential equations|derive a latent variable",
    "compare": "与基准比较|对比新旧模型|原模型和改进方法谁更好|修改前后效果如何|对照实验|检验长期预测|用历史数据回测|评估改动|评估未来表现|优劣差异|检验改进有没有用|前后误差|有没有改善|比较长期误差|比较两种方案|对比改动前后|compare both methods|backtest alternatives|which is better|evaluate improvement|compare long term accuracy",
    "inspect": "上次是怎么算的|回顾研究记录|解释之前的结论|查看公式|保留原始过程|给我之前的证据|为什么这样判断|误差多少|显示上次的轨迹|复查研究历史|有哪些结果|show history|explain the evidence|previous formulas|review results",
    "refit": "只研究一个变量|改用静态关系|重新拟合|研究数据|推断可能规律|换一个目标|只预测 B|只解释气温|预测产量|改为同一时刻|分析之前的数据|拟合最后一列|改换因变量|先研究这些物理量|从数据找规律|检验未知关系|fit these data|change the target|static regression|analyze these observations",
    "other": "你好|我有一个问题|谢谢|研究单摆周期|弹簧实验|证明恒等式|从最后两行出发|只用初值|数列下一项|能帮帮我吗|列出实例|写报告|不要重新训练|不用真实值|我只提供初始值|今天星期几|保持参数不变|hello|thank you|use the last observations|do not refit",
}
HOLD = [
    "把这组方程一直往未来推演",
    "排查奇异点和发散",
    "找共同的驱动再转为微分方程",
    "对比改进方案的长期表现",
    "回顾上次的结果",
    "改成静态拟合",
    "你好凛子",
]


def train():
    start = time.perf_counter()
    rng = np.random.default_rng(302714)
    sentences = []
    targets = []
    for _ in range(2300):
        ids = rng.choice(len(LABELS), size=rng.choice([1, 1, 1, 2, 3]), replace=False)
        parts = [rng.choice(PHRASES[LABELS[i]].split("|")) for i in ids]
        sentences.append(
            rng.choice(["", "请", "能否", "接下来", "尝试", "请帮我"])
            + rng.choice(["，", "并", "然后", "，再", " and "]).join(parts)
        )
        targets.append([int(i in ids) for i in range(len(LABELS))])
    feats = [tokens(s) for s in sentences]
    vocab = {k: i for i, k in enumerate(sorted({k for f in feats for k in f}))}
    x = np.stack([vector(f, vocab) for f in feats])
    y = np.asarray(targets, dtype=np.float32)
    p = dict(
        W=rng.normal(0, 0.11, (len(vocab), 32)).astype("f"),
        b=np.zeros(32, "f"),
        A=rng.normal(0, 0.19, (32, len(LABELS))).astype("f"),
        a=np.zeros(len(LABELS), "f"),
    )
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    for step in range(1, 321):
        ix = rng.integers(len(x), size=72)
        h = np.tanh(x[ix] @ p["W"] + p["b"])
        err = (1 / (1 + np.exp(-(h @ p["A"] + p["a"]))) - y[ix]) / len(ix)
        dh = (err @ p["A"].T) * (1 - h * h)
        for k, g in dict(
            W=x[ix].T @ dh, b=dh.sum(0), A=h.T @ err, a=err.sum(0)
        ).items():
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * g * g
            p[k] -= (
                0.016
                * (m[k] / (1 - 0.9**step))
                / (np.sqrt(v[k] / (1 - 0.999**step)) + 1.0e-7)
            )
    dest = Path(__file__).resolve().parents[1] / "rinko" / "goal_model.npz"
    np.savez_compressed(dest, vocab=list(vocab), **p)
    report = dict(
        seed=302714,
        examples=len(sentences),
        parameters=sum(a.size for a in p.values()),
        training_s=time.perf_counter() - start,
        examples_only=[
            dict(text=s, expected=k, scores=classify(s)) for k, s in zip(LABELS, HOLD)
        ],
    )
    print(report)
    Path(__file__).with_name("goal_training.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()
