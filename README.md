# 凛子 Rinko · Eddie Foresight

**A local research agent for learning representations, choosing observations and evaluating new rules under a fixed budget.**

凛子是一个可以在本机运行的实验智能体。她在有限观测预算下选择额外样本，构造表示，生成预测，并在连续任务中保留学习状态。Foresight 是研究项目，Rinko 是智能体，Triad 是本次接入的计算框架。

[工作台](#启动工作台) · [Python API](#python-api) · [研究报告](research/Foresight-自主认知闭环与成本边界.md) · [实验复核](research/README.md) · [MIT](LICENSE)

![Rinko 实验台。每个点都对应一次真实预测](docs/workbench.png)

## 启动工作台

需要 Python 3.12 或 3.13 和 NumPy。无需模型服务、API 密钥或联网推理。

```sh
git clone https://github.com/Eddie604/Eddie_Foresight.git
cd Eddie_Foresight
python -m pip install -r requirements.txt
python -m rinko --ui
```

Windows 安装依赖后可双击 `Run-Rinko.cmd`。浏览器会打开本机临时端口。使用 `python -m rinko --ui --port 8765 --no-browser` 可以固定地址，随后打开 http://127.0.0.1:8765/ 。在终端按 Ctrl+C 结束。

1. 第一轮自动运行边界判断示例。轨道按第二个坐标分组，按输入排序。选择任意样本查看输入、预测和真值，或切换成原始顺序的矩阵。
2. 查看主动观测的输入、标签与成本。相同引擎、相同任务下再次运行会延续会话。更改种子不会清除已有知识。
3. “运行记录”保留当前页面的历史。“导出记录”保存 JSON。重置或刷新页面会另起会话，进程退出后不保留记忆。导出的结果用于复查，不是可恢复训练的存档。
4. “实验复核”打开随项目分发的原始报告页面。工作台内的三个模拟任务用于演示操作，不能替代独立测试。

## 一轮计算

每个输入由八个取值为 0、1 或 2 的坐标构成。系统先获得 16 个带标签且指定两轴相等的样本。它有 18 点预算，购买两轴相等的输入花 1 点，购买两轴不等的输入花 3 点。演示在观测完成后生成 96 个未被购买且两轴不同的样本进行评分。

|引擎|用途|
|---|---|
|tri|在线构造三值坐标、组合评分项，工作台默认引擎|
|probe|从预测分歧中设计实验，原始 Triad 程序的默认选项|
|court|验证是否采用新的表示|
|kernel|依据核模型进行预测|
|rules|对固定规则库评分，首次使用会分配约 80 MiB 只读表|
|transplant|使用源训练路径的冻结评分程序，工作台默认路径 0、第 16 代|

## Python API

```python
from rinko import Rinko

agent = Rinko(model="tri")
print(agent.identity.name, agent.identity.romanized)
for seed in (727, 728):
    run = agent.demo(seed=seed)
    print(run["round"], run["errors"], run["credits"])
print(agent.memory)
```

`rinko.core.Rinko` 管理身份、求解器实例、观测预算、重复查询检查和跨轮状态。身份协议为 `rinko.session/1`。工作台、命令行与 Python 接口共享这个入口。身份定义不改变原始算法的数学性质。

接入外部实验时，调用 `agent.solve(axes, initial, observe, targets)`。initial 是 16 个互异的 (输入, 标签) 对，observe(input, cost) 按请求返回 0 或 1。求解器完成观测后，targets(剩余预算, 已观测输入集合) 返回要预测的输入列表。标签只由观测回调提供。若交互中途发生错误，应丢弃当前智能体或重新启动会话。

### 命令行和单文件发行

```sh
python -m rinko --model probe
python -m rinko --model transplant --path 2 --generation 16 --prior
python -m rinko --model tri --pipe
python package.py
python dist/Rinko.pyz --ui
```

逐行 JSON 的提问和反馈顺序沿用 [原始协议](research/README.md)，最终输出增加了 agent、轮次、观测账本和输入等字段。工作台的选择器独立设置模型，命令行的模型和快照参数适用于单题与管道模式。

## 复核与研究边界

```sh
python -B -m unittest -v test_rinko
```

测试核对原始附件摘要、六个引擎与 Triad 参考程序的单题输出、会话隔离和输入约束。原始研究保存在 [research](research) 内。底层求解器仍使用通过校验的同一份源码。原始研究的全量计时重放依赖 Linux，按其说明在副本内运行。工作台中的准确率只描述所选模拟题，不代表通用智能或跨领域持续改进。

## License

MIT © 2026 Eddie604. See [LICENSE](LICENSE).
