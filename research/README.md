# Foresight Triad 复核指南

阅读《Foresight-自主认知闭环与成本边界.md》。离线查看“实验复核.html”，可改费用比较各族。实验对象限定为八个三值坐标的二分类设备。运行环境为 Linux、Python 3.12.16、NumPy 2.3.5，实测使用单线程 BLAS。pyz 仅含求解器及三条源训练评分程序快照，无试题、测试标签或外部服务。未内置 Python 和 NumPy。

## 独立程序

```sh
python -m pip install -r requirements.txt
python Foresight-Triad.pyz
python Foresight-Triad.pyz --model tri
python Foresight-Triad.pyz --model transplant --path 2 --generation 16 --prior
python Foresight-Triad.pyz --model rules --pipe
python -B smoke.py
```

默认 probe 为本轮诊断实验，研究表现并非最优。另有 court、kernel。tri 在线写入评分程序，transplant 冻结源路径 0 至 2 的指定代 0 至 16，--prior 增加固定 K。rules 首次启动构造约 80 MiB 只读表。未指定 --pipe 时输出单题合成演示，不能用作验收。--pipe 使用逐行 JSON。先送 {"axes":[0,6],"initial":[[[0,0,0,0,0,0,0,0],1],...]}，省略号处须补齐到 16 个不同标注，每个输入八个 0 至 2 的整数且指定两轴相等。每次收到 ask 回复单个裸整数 0 或 1。收到 ready 后送未买过且两轴不等的输入数组，正式协议每题 96 个。得到 predictions 后可继续同域下一题，重启清空历史。仅用于可信输入。示范见 smoke.py。

## 重放

在解压的 Triad 目录，以未改动副本运行，勿使用 -O。verify.py 使用 Linux fork 做多进程计时。建议约 1 GiB 可用内存。计时、CPU 和内存峰值会波动。首次运行前先验摘要，分析脚本重写表格，建议使用副本。

```sh
sha256sum -c MANIFEST.sha256
sha256sum -c first.lock second.lock third.lock
python -B verify.py
python -B final.py
python -B analysis.py main
python -B analysis.py reserve
python -B closing_analysis.py
python -B -m notes.review.check
python -B census.py
python -B causal.py
python -B noise.py
python -B boundary.py
python -B truth.py
python -B ledger.py
python -B dashboard.py
python -B build.py
python -B smoke.py
```

verify.py 覆盖 bench.py、develop.py、run.py、reserve.py 和第一次代码复核。final.py 单独重算第三卷。已有 out/*.gz 时，bench.save 逐项核对非计时字段，保留原始计时。若想全新计时，可在另一副本另建空 out，按前述顺序运行。ledger.py 需要三个原始运行日志及最后复跑日志作费用展示，建议保留 .log，移走 .gz、replay.json，并将 final.py 标准输出另存，旧日志不代表本机计时。摘要文件仅适用于原始副本。先导版备份于 notes/pilot，可在独立副本替换 solvers/tri.py，清空 out 后运行 bench.py。自检逐分支见 notes。

## 证据索引

- contract.md、frozen.md、reserve.md、closure.md 为协议。first.lock、second.lock、third.lock 为内部摘要，非第三方时间戳。
- out/ 下 equip、discrete、process、unseen、closure 加编号的 gz 是 40 份压缩 JSON。每题行含初例、询问及答案、模型诊断、测试输入及真值、各臂预测、开销。读取示例为 python -B -c "from bench import data;print(data('equip0')['rows'][0]['res']['T111'])"。
- main、reserve、closure 开头的 totals、domains、effects、paths 表保存试卷汇总、逐族、交叉效应和移植。P 臂按三路径平均，effects 的前者减后者为节省。双、三因素交互的编码见 analysis.py。时间不影响策略。每份 paths 单独扣训练费用，合并多卷时勿重复扣。
- ledger、switch、truth、census 分别为开销、换律局部窗口、全真值核对及前两卷的观测冲突。probes、representation、votes 是前两卷揭盲后重放。noise 仅用第二卷。selection、comparisons、bounds 是第三卷选择审计及未用人群枚举。诊断脚本直接取答案的费用不纳入竞赛，只能作分析。
- out/replay.log、replay.json、finalreplay.log 保存复跑信息。notes/review 审计前两卷，第三卷使用 closing_analysis.py 与 truth.py 检查。结构性约束、成本漏项和研究结论以报告为准。
