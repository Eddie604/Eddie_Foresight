# 自动化测试与真实浏览器兼容性报告

## 1. 算法与后端兼容性测试（`test_rinko.py` & `test_web_ui.py`）

执行命令：

```sh
python -B -m unittest -v test_rinko test_web_ui
```

| 测试用例 | 验证范围 | 结果 |
|---|---|---|
| `test_reference` | 6 个引擎（`tri` / `probe` / `court` / `kernel` / `rules` / `transplant`）单题输出与 `research/Foresight-Triad.pyz` 严格一致 | 通过 |
| `test_isolated` | 智能体实例隔离、异常输入校验与轮次计数不变量 | 通过 |
| `test_provenance` | `research/` 目录下 `MANIFEST.sha256`、`first.lock`、`second.lock`、`third.lock` 全部 SHA-256 摘要校验 | 通过 |
| `test_lab` | `Lab.run` 会话创建、连续轮次状态延续与配置变更校验 | 通过 |
| `test_static_and_meta_endpoints` | `/`、`/identity`、`/api/meta`、`/api/research-report`、`/icon.svg`、`/favicon.ico` 与离线 CSP | 通过 |
| `test_all_models_and_transplant_params` | Web 接口运行全部 6 种引擎及 `transplant` 路径/代数/先验连续会话 | 通过 |
| `test_security_traversal_and_bad_host` | 路径穿越请求拦截（404） | 通过 |
| `test_pyz_package_standalone` | `package.py` 构建 `dist/Rinko.pyz` 并从独立临时目录执行 `--model tri` | 通过 |

---

## 2. 真实浏览器多轮视觉与兼容性验收（`scripts/visual_audit.py`）

测试环境：Windows 11 · Python 3.13.9 · Chrome `158.0.8127.108`（Playwright `channel="chrome"`），DPI 缩放 `1.5×`（150%）。

### 多轮迭代记录

1. **第一轮运行与检查**：验证首页六种视觉模式、实验室与命令面板；发现并修复 `LabVisualizations.tsx` 中 `orbit` 视图的条件 `useMemo` React Hook 调用顺序缺陷，以及暗色模式下原生 `<select><option>` 对比度问题。
2. **第二轮全量截图与独立审美复核（Agent 08）**：完成 21 张全页面、全模式与移动端截图，零控制台报错与零溢出；独立审美审查子智能体（Agent 08）从真实用户视角指出 9 项精修建议（包括 3D 标志实体花瓣与柔光核心重构、消除嵌套卡片、修复图表标签碰撞与移动端底部栏对齐等）。
3. **第三轮视觉精修与复测**：全面落实全部 9 项精修，重新生成品牌资产并构建验证，最终取得 **0 控制台错误、0 页面异常、0 外部网络请求、0 横向溢出**。

### 分辨率与边界测试矩阵

| 检查项 | 覆盖范围 | 实测结果 |
|---|---|---|
| **7 档标准分辨率** | `1920×1080`、`1536×864`、`1440×900`、`1366×768`、`1280×720`、`1024×768`、`390×844` | 首页与实验室均无横向溢出 (`scrollWidth <= innerWidth`) |
| **高 DPI 缩放** | 150% (`device_scale_factor=1.5`) 验证 | 字体、1px 细线与 3D Canvas 清晰无模糊 |
| **六种视觉模式** | Polar Snow / Cosmic Aurora / Lunar Blossom × 日间/夜间 | 全部正常渲染与持久化，刷新无闪烁 |
| **无 WebGL / 减少动画降级** | 禁用 `WebGLRenderingContext` + `prefers-reduced-motion: reduce` | 自动切换为静态矢量 `RinkoEmblemSvg` 并停止动画 |
| **完全离线模式** | `context.set_offline(True)` + 拦截非本机请求 | 0 个外部请求，页面与字体完全本地可用 |
| **连续多轮实验** | 同会话连续运行 3 轮（种子 727 → 728 → 729） | 多轮准确率曲线与预算成本图准确更新 |
