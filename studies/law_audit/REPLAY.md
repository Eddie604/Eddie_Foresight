# 复验本轮测试

压缩包根目录含冻结版 rinko、项目许可证和本目录 studies/law_audit。受测版本为 af6ceefa38475c3774eff34aff304cf04119cf92。此次仅添加评测和记录，不修改求解器。测试需要 Python 3.12。记录环境为 NumPy 2.3.5、SciPy 1.17.0、SymPy 1.14.0、z3-solver 5.5.0.0。浏览器测试另需 Playwright 和可用的 Chromium。若复现机已安装其他依赖版本，先检查 first/environment.json。原始结果可直接阅读，不需重新运行。

以下命令从解压根目录开始，在 Bash 中运行。新结果写入 replay，原记录 first 保持不变。dynamics.py 会创建目标目录，故要先运行。Windows PowerShell 可先设置 $env:PYTHONPATH=(Get-Location).Path，再进入同一目录并执行相同的 Python 命令。为稳定计时，建议每次只启动一条命令。

```sh
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd studies/law_audit
python -B dynamics.py replay
python -B formulas.py replay
python -B controls.py replay
python -B calibration.py replay
python -B gates.py replay
python -B desktop.py replay
```

在原项目中运行时也从根目录设置 PYTHONPATH。浏览器脚本优先使用 PATH 中的 chromium 或 google-chrome，否则使用 Playwright 默认的 Chromium。可通过 python -m playwright install chromium 安装默认浏览器。测试服务器仅在本机启用，使用独立的临时研究库。不同平台浮点误差、分解算法与浏览器负载都会影响结果，混沌问题尤其敏感。

- 在本目录执行 python -B audit.py 可校验 first 的条数及公开数据切分，并重建 results.csv。第一行是表头，line 从 1 开始，对应 first 下 source 同名 JSONL 的行号。无法计算和不适用的字段留空。若公式首字符容易被电子表格识别为指令，CSV 前置单引号，原始公式在 JSONL 中。
- 执行 python -B dashboard.py explorer.html 可从 first 的完整模型重新积分并生成浏览器。它会比对 108 个主动力学实例的两条轨迹的完成步数和完整误差。图中为第一通道，数据为原始生成程序与模型重算所得。超出作图范围的细节请查 JSONL。
- 主实验为 ode、synthetic、observed。maps 使用预先对齐的一步输入输出。density、calibration、gates 为诊断，仍保留原失败。nulls 为无信号测试。desktop 的 checks.coverage 表示完整任务覆盖，完成连续分支并不代表其余分支成功。
- observed.json 中每组 rows 均为输入、响应两个数字，保留来源顺序和原始链接。NIST 原发布表列顺序为响应在前，此处已经调换。FIRAS 取前两列，未使用不确定度列。此处对公开样本做等权回归，不能据此进行高精度物理常数测定。
- 评估阈值和比较口径见 Rinko-Law-Audit.md。部分物理量取无量纲尺度。未进行全局代数等价证明、因果识别、独立第三方封题或外部仪器实验。每组子任务均独立初始化。

SHA256SUMS 位于压缩包根目录，在根目录执行 sha256sum -c SHA256SUMS 可校验归档文件。
