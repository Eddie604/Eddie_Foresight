# 凛子研究实测摘要

## 真实工作流

侧会话按原生成程序与种子提供了 [61 行公开输入](../studies/public61.csv)，未提供未来真值。真实 Chrome 各跑两轮，记录包含问题、参数、压力实验与版本。两组从最后两行同步递推 20 步，独立解释器核验通过。

| 首问 | 原式历史留出 11 步的单步 RMSE | 同段自由递推 RMSE | 未来 20 步 |
| --- | --- | --- | --- |
| [只送 CSV](../studies/public61_bare.json) | 0.00416 / 0.00664 | 0.03056 / 0.04436 | [预测表](../studies/public61_bare_predictions.csv) |
| [带研究问句](../studies/public61_replay.json) | 0.00409 / 0.00664 | 0.02837 / 0.04412 | [预测表](../studies/public61_predictions.csv) |

语义提示改变候选集合。纯表版本引入上一步 B 变化率的倒数，实际预测路径最小分母绝对值 0.00588。9 组压力条件有 2 组除零停止，2 组近零告警。删项重估未通过中段选择，保留风险记录。两版均无法给出未知未来 RMSE。另见[合成轨迹四轮反馈和工作台重建](../studies/project_browser.json)。

## 新实验

- [40 项新轨迹](../studies/outside_final.json)按旧版 12eb9bf 配对，新连续模型同轨归一化误差 0.614 → 0.627，换初态 0.659 → 0.648。稀疏动力学为 0.381 / 0.415。确定性案例中项集合恢复 14/32，参数误差在 10% 内由 16 提升到 18。高噪声与稀疏采样仍有失败。
- [直接作用函数复现](../studies/rectangle_reference.json)按给定顺序生成，14 个均值中 5 个复现到小数点后五位。高频反例由 1.355 退至 1.677。[新构造器的 84 次开发实验](../studies/rule_replay.json)平均 RMSE 基础 0.803，固定语法 0.508，按需 0.146，同族复用 0.025。新方法有额外探测，不能将差距全部归因于规则生成。
- [16 项隔离留出](../studies/hidden_rules.json)在探测区外，新方法归一化误差 0.839，固定 0.823，同观测核岭 0.714。可探测外圈有 2 项劣于冻结基线。[35 项交错漂移测试](../studies/rule_stream.json)每项平均候选从 240 降至 194，但复用后撤回策略使平均误差从 0.431 升至 0.436。稳定正迁移未通过。
- [旧成本](../studies/turn_cost_before.json)与[新成本](../studies/turn_cost.json)分别记录首轮和热运行。机器负载不同。合成四轮中完整请求浏览器耗时 4.41 秒，本地模型占 4.08 秒，输入 133、输出 37 token。成本权重为策略参数，未计硬件能耗。

## 接口与边界

Rinko.induce(x,y,oracle=...,epsilon=...,bounds=...) 支持两输入、多输出。Rinko.evaluate_induced(model,x) 复用程序。以 Rinko.review_induced(model,x,y) 返回的版本继续工作。只有明确可干预同一函数且每次误差绝对值不超过 ε 时，矩形差超过 4ε 加数值余量才能否定可加分离族。理由是可加项抵消，四项误差绝对值之和至多 4ε。未超界不证明可加。位置轨迹不提供这种干预接口。系统可组合、泛化和复用表达式槽位，元操作和候选变换仍由人定义。

复验入口为 python -B -m studies.replay_public、studies.project_browser、studies.turn_cost、studies.rectangle_reference、studies.rule_replay、studies.hidden_rules、studies.rule_stream 和 studies.outside_cases --final。浏览器需 Chrome 与 Playwright。重跑覆盖对应结果。两项留出按各自封存时的代码计分，后续增加的撤回接口未用于留出选模。
