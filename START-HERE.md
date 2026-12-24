# 凛子 Rinko · 完整运行包

基于用户提供的 e7334bc 快照，已更新科研验证、动力学选择、界面和陌生世界实验。参见[本轮结果](docs/SCIENCE_EVIDENCE.md)。压缩包根目录的 SHA256SUMS 可用于核对文件，包含完整源码、编译好的前端、六份 NPZ 权重、测试与研究记录，以及 dist/Rinko.pyz。包内没有个人历史、外部大语言模型、Python 解释器或第三方依赖安装包。

## 启动

请先解压到独立目录，保留旧版研究库。推荐 Python 3.12。首次使用时在解压后的项目根目录打开终端，执行

```sh
python -m pip install -r requirements.txt
python -B -m rinko --ui
```

Windows 同一 Python 环境安装依赖后，也可双击 Run-Rinko.cmd。程序使用本机浏览器，关闭时在终端按 Ctrl+C。无需 Git 或 Node.js。若只运行压缩应用，可在安装相同依赖后执行 python dist/Rinko.pyz --ui。可选的本地语言规划器需要另行提供本地模型，核心数值实验不依赖它。

## 可直接验证的例子

在首页粘贴 studies/public61.csv 全部内容，再提问“只用末两行联合外推20步。检查奇点，寻找共享中间变量和连续方程，比较原模型和新模型。”得到预测后才提交 studies/oscillator_future20.csv 进行复核。该案例为已知回归题，不能当作全新盲测。

若要直接检查结构如何产生，可在根目录执行 python -B verify_discovery.py。它把相同的 61 行数据交给模型，打印自动选择的结构、拟合系数和 20 步预测误差，再改动一次模型选出的组合方向进行对照。它不改动源码或研究库。

## 怎样解释结果

- 六份权重支持话语理解、目标识别、操作与程序提议、模型偏好等任务。求解器还依赖代码定义的运算与搜索规则。
- rinko/modal.py 规定可用变换与投影方向。正弦和变量差都在可生成范围内。凛子可以从候选里选出一个共享项，再估计它在各个方程中的系数。该过程属于受限的符号回归和系统辨识。
- rinko/shared_dynamics.py 会从观测估计导数、拟合参数、根据残差搜索组合并对候选进行自由递推比较。数值证据不能自动保证推导正确、因果成立或在任意条件下通用。
- rinko/productions.py 和 rinko/revision.py 研究如何归纳和撤回构造模板。新的适用条件仍在对照试验阶段。
- 独立查看 Rinko-Law-Explorer.html 可离线浏览逐题对比。完整评测见 studies/law_audit/Rinko-Law-Audit.md，复验方法见同目录 REPLAY.md。历史报告保留原误报。请与本轮复验分开解读。

