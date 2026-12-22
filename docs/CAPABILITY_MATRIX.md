# 凛子 Rinko · 已实现与未实现功能边界清单

本清单严格依据当前仓库源码（`rinko/core.py`、`rinko/server.py`、`rinko/snapshots.py`、`research/`）核对，不虚构未接入的能力。

## 一、已实现并正常开放的真实能力

| 模块 | 真实能力描述 | 对应入口 / 接口 |
|---|---|---|
| **六种真实计算引擎** | `tri`、`probe`、`court`、`kernel`、`rules`、`transplant` 全部可用，数学逻辑与 `research/Foresight-Triad.pyz` 一致 | `POST /run`、`rinko.core.Rinko` |
| **三种模拟研究任务** | `boundary`（边界判断）、`switch`（条件切换）、`pair`（三值组合），明确标注为演示模拟任务 | `POST /run` |
| **连续会话学习** | 同一引擎、任务及快照参数下连续运行保留进程内求解器记忆（`terms` / `log` / `hist` / `memory`） | `Lab.run`、`rinko.session/1` |
| **主动观测与预算控制** | 每轮 16 个初始同轴样本、18 点预算（同轴 1 点 / 跨轴 3 点）、96 个未见测试样本预测 | `rinko/core.py` |
| **冻结源训练快照库** | 完整浏览 Path `0–2`、Generation `0–16` 的先验向量 `K` 与评分程序项 `M`，支持一键以 `Transplant` 运行 | `GET /api/meta`、`知识与记忆` |
| **六种科研数据可视化** | 预测矩阵、样本分组、正误分布（含 8 维边际剖面）、多轮准确率、预算成本曲线、经典轨道（可选） | `实验室` |
| **原始研究报告与实验复核** | 完整阅读《自主认知闭环与成本边界》与交互式跨任务费用复核工具 `实验复核.html` | `GET /api/research-report`、`GET /review` |
| **Rinko v3 数理创造引擎** | Buckingham Π 无量纲约简、缺失常数证明、Pareto-MDL 符号发现、Weak-SINDy ODE、SVD 守恒律、VoI 主动破缺；独立证明义务状态机（严格区分 `PROVED_TRUE` / `DOMAIN_EMPTY` / `SOLVER_UNKNOWN`）、化简前复合/符号指数 TCC 条件证明（`PROVED_CONDITIONAL_DOMAIN`）与无条件演绎证明（`PROVED_UNCONDITIONAL`） | `Rinko.theorize`、`Rinko.prove`、`数理创造` |
| **四层隔离与依赖级联记忆库** | 仅命题-证书严格绑定通过的演绎定理（`verified_theorems`）与通过外推 OOD 及真实 $\Delta\text{MDL}$ 验证的定律（`validated_laws`）可参与 Wake-Sleep 概念提炼；缺失状态或证据记录导入时自动进入待验证隔离区（`pending_verification`）；支持反例触发的知识依赖图级联吊销（`invalidate_knowledge`） | `ScienceLibrary`、`/api/science/library` |
| **自主科研议程与演化评测** | 异常检测、理论分歧关键实验合成、表示瓶颈识别（`CuriosityEngine`）及 6 项纵向演化指标追踪（`EvolutionEvaluator`） | `Rinko.propose_questions`、`Rinko.evaluate_evolution` |
| **记录导出与本地复查导入** | 支持导出 `rinko-runs.json` 及从文件导入历史 JSON 用于本机可视化复查 | `实验室`、`TaskComposer` |
| **三套主题与六种视觉模式** | Polar Snow / Cosmic Aurora / Lunar Blossom × 日间/夜间，支持手动/跟随系统/本地定时 | `设置`、`localStorage` |
| **Rinko 动态立体标志** | Three.js 自定义冰晶着色器、8 种真实状态联动、SVG 降级与减少动态效果支持 | `RinkoEmblem` |

---

## 二、尚未实现、明确标注边界的功能

| 能力 | 当前真实状态与边界说明 |
|---|---|
| **通用自然语言对话** | **未接入**大语言模型。首页输入框现作为**结构化任务启动器**（支持 `/run`、`/continue`、参数简写与预设选择）；输入开放式自然语言时会给出明确边界提示，绝不伪造聊天回复。 |
| **通用文件理解与文档问答** | **未接入**。当前仅支持导入此前导出的 `rinko-runs.json` 运行记录用于本地复查。 |
| **跨重启训练状态恢复（Triad v1）** | Triad v1 `/run` 会话仍仅存进程内存（`rinko-runs.json` 仅用于复查）；v2（`Workshop.dump`/`Researcher.dump`）与 v3（`ScienceLibrary` / `.rinko_science_library.json`）已支持完整 JSON 跨重启持久化恢复。 |
| **通用知识库与向量检索** | **未接入**。`知识与记忆` 仅展示当前会话表示状态与 `snapshots.py` 冻结源训练轨迹。 |
| **完全自主科研与自动代码部署** | **未启用**。所有求解器代码经过 SHA-256 锁定且只读运行；`成长中心` 严格区分会话内状态、本地历史与原始独立测试集 `REVISE` 裁决，不夸大为“自主进化”。 |
