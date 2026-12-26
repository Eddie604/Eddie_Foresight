# 凛子 Rinko · Eddie Foresight

[表示等价、压缩与演化](docs/REPRESENTATION_CHANGE.md) · [更正后的方程评测](studies/algebra_corrected.json) · [最终对照](studies/evolution_confirm.json)

[统一表示、参数约束和实测边界](docs/UNIFIED_ALGEBRA.md) · [独立评测](studies/algebra_holdout.json) · [跨任务复用](studies/algebra_transfer.json)

[共享研究状态、残差构造与三组消融](docs/RESEARCH_KERNEL.md) · [浏览器复验](studies/core_browser.json) · [跨任务记忆对照](studies/core_memory.json)

[按预测时距选模与静态查询复验](docs/REPRESENTATION.md) · [40 步波形](studies/forecast_public.csv) · [11 点查询](studies/query_public.csv)

[原坐标方程简化、混沌诊断与跨初态盲测](docs/FIELD_AUDIT.md) · [浏览器三轮实测](studies/equation_browser.json)

[科研接口的独立验证、动力学候选选择与陌生世界实验](docs/SCIENCE_EVIDENCE.md) · [Chrome 复验](studies/science_browser.json)


**A calm, local-first personal research workspace built around Rinko (凛子) and the Triad active-learning architecture.**

**Foresight** 是研究项目，**Triad** 是计算架构，**凛子（Rinko）** 是整个个人智能工作空间的视觉与交互中心。她在有限观测预算下主动选择样本、构造表示、生成预测，并在连续任务中保留会话内学习状态。

[快速启动](#启动工作空间) · [视觉与主题](#三套主题与六种模式) · [实验室与科研能力](#实验室与计算引擎) · [Python API](#python-api) · [设计系统](docs/DESIGN_SYSTEM.md) · [能力边界](docs/CAPABILITY_MATRIX.md) · [MIT](LICENSE)

![Rinko 个人智能工作空间首页（极地初雪 · 日间）](docs/screenshots/home-polar-light.png)

## 让凛子规划下一批实验

在首页第一行输入“设计主动实验，预算16次，范围[-1.7,1.7]，误差界0”，下一行起粘贴 [示例表](studies/active_example.csv)。收到测点后，分别输入“实验结果”并附上[第一批](studies/active_batch1.csv)、[第二批](studies/active_batch2.csv)。示例使用全新研究库。可用 Python 接口 `Rinko().investigate_response` 自动连接可查询的模拟器。

[研究与复现报告](docs/ACTIVE_EXPERIMENTS.md)给出三套独立合成盲测、实时反馈对照、失败规则修正和全部反例的位置。[旧流程诊断](docs/ACTIVE_DIAGNOSIS.md)说明旧主动组为何在同样测量次数下只用 32 行估计系数。

## 共享数学对象与新实验

导入 [61 行原始轨迹](studies/public61.csv)，要求“联合外推20步，检查奇点，构造共享变量和连续模型，比较长期预测”，再提交 [20 行后续实测](studies/oscillator_future20.csv)。[本轮研究报告](docs/SHARED_OBJECTS.md)列出已知题回归、48 项独立出题的合成测试、随机采样胜出的反例和复现方法。

## 直接研究多变量观测

首页可直接粘贴一段自然语言和观测表，或点“添加数据”导入 CSV、TSV、TXT、Markdown 和 JSON。例如「我不知道这是什么物理系统，请找出可能的规律，并用后面的观测验证」。无需指定求解器。凛子会说明识别出的变量与时间假设，比较单步预测、连续推演和基线，支持追问同一份数据。

继续问“沿用刚才的公式，从末两行往后推十三步，检查数值异常，比较重构前后的长期预测”。凛子会调用已保存的式子，在预测表中并排列出两条轨迹。随后提交同列名、对应预测时刻的实测数据，可核对冻结的预测并更新模型选择。详见[跨轮计算、实测反馈与失败记录](docs/EXECUTABLE_RESEARCH.md)。桌面工作区会把原始观测与研究记录保存在本地 SQLite 文件，清空页面不会删除该文件。

[研究入口、复验记录与容量边界](docs/RESEARCH_ENTRY.md) · [浏览器实测](studies/table_browser.json) · [噪声和规律突变等挑战](studies/table_challenge.json)

## 让凛子从观测开始研究

运行 `python -m rinko --ui`。在首页输入「请分析这些观测 (0,0) (1,1) (2,4)」。凛子会提出多个假设，选择下一次测量的位置。回复「实测为 …」或补充一对新的观测，再问「为什么改变了之前的看法？」。也可以输入「研究单摆周期与摆长的关系」，随后回复「继续模拟」。

[完整用例、实验数据和能力边界](docs/RESEARCH_DIALOGUE.md)涵盖自主选点、反例纠错、跨会话记忆和模型消融。研究程序与本项目训练的小模型随仓库提供。若本机 Ollama 已装 `qwen2.5:0.5b`，桌面版还会自动使用它参与本地对话与提出结构建议。设 `$env:RINKO_LOCAL_MODEL='off'` 可关闭。当前工作空间会在本地保存实验观测和学习状态。

## 凛子如何修改自己的学习规则

输入「预测 x=8 研究这些观测 (0,1) (1,4) (2,9) (3,16) (4,25) (5,36)」，在原有“过程与证据”里对照数值预测、构造规则、权重变化和公式验证。凛子可以从历史样例归纳生成模板，修改神经读出的更新公式，并根据后续观测调整方法权重。

[机制、复现实验与失败案例](docs/SELF_MODIFICATION.md)覆盖 11 个合成领域。等信息预算复验中，反馈后重拟合获得最低平均预测损失，按预设成本计价仍输给固定更新。跨陌生领域稳定正迁移和持续净收益尚未通过验收。

## 直接和凛子做实验

运行 `python -m rinko --ui`，在首页输入「研究这些观测 (0,1) (1,4) (2,9) (3,16) (4,25) (5,36)」，随后问「刚才的公式在 x=8 时是多少？」。也可以试「研究单摆周期与摆长的关系」和「证明 (x^2-1)/(x-1) = x+1」。展开“过程与证据”查看候选、留出检查和适用条件。

本地意图网络和公式网络随仓库分发，无需在线聊天 API。当前支持有限科研对话、模拟实验、可执行公式与跨题工具检索。详见[架构、复现实验、负面结果与成本边界](docs/COGNITION.md)。通用自主创造智能仍是研究目标。

## 界面概览

- **首页工作空间**：以三维参数化冰晶标志 **Rinko** 为视觉核心，提供随时间变化的自然问候语、支持结构化参数与 `/` 指令的启动器，以及四个轻量化快捷入口。
- **三套主题 · 六种视觉模式**：内置 **极地初雪 Polar Snow**（默认）、**深空极光 Cosmic Aurora** 与 **月下凛花 Lunar Blossom**，均包含独立的日间与夜间模式，支持手动切换、跟随系统与本地定时切换。
- **独立实验室页面**：保留全部六个真实计算引擎与三种模拟任务，提供预测矩阵、样本分组、正误分布（含 8 维边际剖面）、多轮准确率、预算消耗曲线与可选经典轨道六种科研视图。
- **自主研究、知识记忆与成长中心**：提供《自主认知闭环与成本边界》全文阅读与交互式 `/review` 复核入口、`snapshots.py` 冻结源训练快照浏览器，以及严格区分会话学习、历史记录与独立验证的四层成长中心。
- **Rinko v3 数理创造引擎（`rinko/science/`）**：新增量纲代数与 Buckingham Π 无量纲化、观测等价剪枝符号回归、Weak-SINDy 微分方程与 SVD 守恒量发现、VoI 主动破缺实验、独立证明义务管理与 Z3 数学归纳/超越域 TCC 验证、命题-证书强绑定记忆库（含 `pending_verification` 隔离与依赖图级联吊销），以及自主科研议程生成与纵向演化评测。

![Rinko 实验室视图](docs/workbench.png)

## 启动工作空间

需要 **Python 3.12 或 3.13**，以及 `numpy`、`scipy`、`sympy`、`z3-solver`（均见 [requirements.txt](requirements.txt)）。普通用户运行时**无需安装 Node.js**，无需模型服务、API 密钥或联网加载任何外部资源。

```sh
git clone https://github.com/Eddie604/Eddie_Foresight.git
cd Eddie_Foresight
python -m pip install -r requirements.txt
python -m rinko --ui
```

Windows 安装依赖后可直接双击 `Run-Rinko.cmd`。使用 `python -m rinko --ui --port 8765 --no-browser` 可固定本地端口并打开 http://127.0.0.1:8765/ 。

## 实验室与计算引擎

每个输入由 8 个取值为 `0`、`1` 或 `2` 的三值坐标构成。每轮从 16 个同轴初始样本开始，使用 18 点观测预算（同轴 `x₀ = x₆` 计 1 点，否则计 3 点），完成后对 96 个未见测试样本进行预测。

| 引擎 | 用途 |
|---|---|
| `tri` | 在线构造三值坐标与组合评分项，工作空间默认引擎 |
| `probe` | 从预测分歧中设计验证实验，原始 Triad 程序的默认选项 |
| `court` | 验证是否采用新的二进制表示 |
| `kernel` | 依据核模型进行预测 |
| `rules` | 对固定语法规则库评分，首次使用会分配约 80 MiB 只读表 |
| `transplant` | 加载源训练路径（Path 0–2、代数 0–16）的冻结评分程序 |

## Python API 与命令行

```python
from rinko import Rinko

agent = Rinko(model="tri")
print(agent.identity.name, agent.identity.romanized)
for seed in (727, 728):
    run = agent.demo(seed=seed)
    print(run["round"], run["errors"], run["credits"])
print(agent.memory)
```

```sh
python -m rinko --model probe
python -m rinko --model transplant --path 2 --generation 16 --prior
python -m rinko --model tri --pipe
python package.py
python dist/Rinko.pyz --ui
```

## 前端开发与分层测试

```sh
# 1. 快速回归与工程/红队校验（约 30 秒）
python -B -m unittest -v test_rinko test_discovery test_web_ui test_adversarial_audit

# 2. 科学计算核心回归（M1-M4 + API）
python -B -m unittest -v test_science

# 3. 独立科研验收与多结构族盲测（含 7 组受控消融、多种子与外部盲测）
python -B -m unittest -v test_scientific_acceptance
python -B -m studies.science_audit

# 如需修改前端源码（位于 frontend/），构建输出至 rinko/web/
npm --prefix frontend install
npm --prefix frontend run build
```

更多说明见 [构建与打包文档](docs/BUILD_AND_PACKAGING.md)、[真实能力边界清单](docs/CAPABILITY_MATRIX.md) 与 [浏览器兼容性报告](docs/BROWSER_AND_COMPATIBILITY_REPORT.md)。

## 复核与研究边界

原始研究档案保存在 [research](research) 内，底层求解器与 `MANIFEST.sha256` 摘要保持完整未改动。工作空间中尚未接入通用自然语言对话、通用文件理解与跨进程训练权重恢复，详见 [能力边界清单](docs/CAPABILITY_MATRIX.md)。

## License

MIT © 2026 Eddie604. See [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
