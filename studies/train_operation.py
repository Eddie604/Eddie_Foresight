"""Train independent clause-level intent weights without imposing a forecast length."""

import json
from pathlib import Path
import time
import numpy as np
from rinko.operation import LABELS, interpret
from rinko.dialogue_model import features, vector

BANK = {
    "original": "用已有公式|沿用原式|调用刚才的离散方程|用原来那两条式子|用原模型|照原样运行|不要重新拟合|不重新建模|别重新训练|保留原始系数|不要重新估计参数|保持参数不变|复用上次结果|冻结所有参数|用原公式|从已保存的式子出发|reuse the original|do not refit|keep the old model|use frozen equations",
    "modified": "用连续模型|用修正模型|换成重构方程|采用修改后的模型|用新模型|使用改进版本|采用重构模型|调用修正后的式子|沿用连续候选|选新的那套|用修改后的方程|以连续模型为准|use the revised model|choose continuous equations|use the modified version",
    "recommended": "用推荐模型|用更好的模型|选误差较低的|用上次表现好的|采用推荐版本|使用优胜者|选效果更好的模型|调用推荐模型|choose the winner|use the better model|use your recommendation",
    "repaired": "用修复版|采用去项修复的公式|调用消除奇点后的方程|用修复后的离散式|换成去项模型|使用降风险版本|选修复版|use repaired equations|use the pruned model",
    "refit": "重新拟合|重新估计系数|从头建模|重新训练|重新建模|再拟合一遍|从头估计参数|放弃之前的系数重新学|重新拟合再推演|重估以前的参数|从数据重新拟合|refit these equations|train again|re-estimate coefficients",
    "paired": "同一模型的单步与多步验证|检验原式的多步误差|单步和自由递推对照|评价单步预测和多步滚动|原公式在留出段表现如何|核对历史预测|比较单步与多步|多步验证|保留参数在末段验证|逐步对照真值|检验原模型历史精度|给出单步误差|one step versus rollout|evaluate held out predictions|score the original model",
    "stress": "找过零反例|分母接近零|奇异性检查|排查数值奇异性|找到失效的初态|改变初始条件寻找反例|做压力测试|扰动输入|检验初值敏感性|数值稳定性检查|查找奇异点|检查数值奇点|检查除零风险|删除可疑项|做稳定性测试|设计反例|去掉危险项再试|test perturbations|test for singularities|stress test|vary the initial states",
    "other": "用这些资料找出规律|分析数据|测量数据|推演|往后算|给出未来轨迹|继续向前|预测下一步|外推|计算未来值|对比修改前后|构造连续模型|推导连续方程|改进方案|创造一个新对象|能否找出共同结构|比较新旧模型|建立共享变量|寻找共同作用|对照改进前后的长期表现|从末尾两个点出发|用最后两行|对比重构前后的模型|推导微分方程|能解释吗|物理数据|新实验|新的实测结果|请记录过程|你好|只预测一个变量|只解释某个变量|构造新的中间变量|从新坐标看|evaluate the alternatives|predict the future|model these data",
}


def main():
    start = time.perf_counter()
    rng = np.random.default_rng(8801)
    pairs = [
        (a + b + c, i)
        for i, k in enumerate(LABELS)
        for b in BANK[k].split("|")
        for a, c in [
            ("", ""),
            ("请", ""),
            ("试着", "吧"),
            ("能否", "再算几步"),
            ("这次", "外推下一段"),
            ("", "预测未来样本"),
        ]
    ]
    feats = [features(s, "") for s, _ in pairs]
    vocab = {k: i for i, k in enumerate(sorted({k for row in feats for k in row}))}
    x = np.stack([vector(f, vocab) for f in feats])
    y = np.eye(len(LABELS), dtype="f")[[i for _, i in pairs]]
    w = np.zeros((len(vocab), len(LABELS)), dtype="f")
    for _ in range(320):
        ix = rng.integers(len(x), size=64)
        z = x[ix] @ w
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        w -= 0.52 * (x[ix].T @ (p - y[ix]) + 0.001 * w)
    dest = Path(__file__).resolve().parents[1] / "rinko" / "operation.npz"
    np.savez_compressed(dest, vocab=list(vocab), weights=w)
    result = dict(
        examples=len(pairs), seconds=time.perf_counter() - start, params=w.size
    )
    print(result)
    result["probes"] = [
        dict(message=s, result=interpret(s))
        for s in [
            "重新估计系数再预测7步",
            "不要重新拟合",
            "用修正模型",
            "请用推荐模型",
            "先算一下单步与自由滚动误差",
            "比较修改前后的长期预测",
            "用修复版接着推",
            "上次的两个公式有没有奇点",
        ]
    ]
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    for row in result["probes"]:
        print(row["message"], row["result"])


if __name__ == "__main__":
    main()
