# Rinko Design System & Theme Specification

## 1. 产品气质与核心原则

- **Foresight** 是研究项目，**Triad** 是计算架构，**凛子（Rinko）** 是整个个人智能工作空间的视觉与交互中心。
- **人格关键词**：清冷、理性、温柔、独立、好奇、克制、精致。
- **空间秩序**：参考 Linear、Raycast、Apple、Arc 与 Claude 的桌面工作空间原则，使用可折叠左侧导航栏（`248px` / `64px`）、居中舒适留白的中央工作区（*Yohaku*），以及默认隐藏、按需展开的右侧技术检查器（`348px`）。
- **材质与边界**：以背景明度层级（`--bg-sidebar` / `--bg-canvas` / `--bg-surface`）和 `1px` 低不透明度细线（`--border-subtle`）区分功能区，避免重阴影与多层卡片堆叠。

---

## 2. Rinko 原创动态标志（3D 参数化冰晶曲面）

- **几何构造**（`frontend/src/components/emblem/rinkoGeometry.ts`）：
  由 6 片呈 $C_6$ 旋转对称、具手性 $Z$ 轴波浪与莫比乌斯半扭转的实体透镜状冰晶曲面构成，围绕中心柔光光学核心。
- **双着色器渲染**（`frontend/src/components/emblem/RinkoEmblem.tsx`）：
  1. 晶体花瓣采用自定义 `ShaderMaterial`（Schlick Fresnel 边缘高光、蓝紫微色散与中心透射光晕）。
  2. 中心光核采用体积感径向柔和发光 Billboard 着色器，消除夜间模式硬球边缘。
- **八种真实运行状态映射**：
  - `idle`（待机）：缓慢呼吸与微弱空间漂移
  - `input`（接收输入）：光核向内聚拢
  - `computing`（正在计算）：曲面平稳轴向旋转
  - `observing`（主动观测）：晶体花瓣沿径向轻度外展
  - `generating`（结果生成）：焦散光线沿曲线流动
  - `verified`（验证完成）：柔和光晕扩散后趋于平静
  - `waiting`（等待操作）：保持静止与极微弱呼吸
  - `error`（运行异常）：降低整体亮度至 ~56% 并转为琥珀警示色
- **降级与性能**：支持 `WebGL 高画质`、`WebGL 轻量`、`静态 SVG 矢量降级`（`RinkoEmblemSvg.tsx`）、`关闭动画`，并在页面不可见（`visibilitychange`）或离开视口（`IntersectionObserver`）时自动暂停渲染。

---

## 3. 三套主题、六种视觉模式

所有主题均在 `<html data-theme="polar|aurora|lunar" data-mode="light|dark">` 下切换，支持手动切换、跟随系统（`prefers-color-scheme`）与本地时钟定时切换（默认 `07:00–19:00` 为日间，不请求地理位置权限）。

| 主题 | 模式 | 主背景 | 侧边栏 | 浮层/表面 | 强调色 | 辅助色 | 正文 |
|---|---|---|---|---|---|---|---|
| **A. 极地初雪 Polar Snow**（默认） | 晨雪 · 日间 | `#F7F9FC` | `#EEF2F8` | `#FFFFFF` | `#647DE8` | `#ADA0E8` | `#202738` |
| **A. 极地初雪 Polar Snow** | 星霜 · 夜间 | `#10131B` | `#151925` | `#1C2130` | `#91ACFF` | `#B4A1FA` | `#E6EBF5` |
| **B. 深空极光 Cosmic Aurora** | 晴空 · 日间 | `#F2F7FB` | `#E8F0F7` | `#FCFEFF` | `#397FAD` | `#8278D3` | `#1B3044` |
| **B. 深空极光 Cosmic Aurora** | 极夜 · 夜间 | `#0C1120` | `#11192A` | `#192339` | `#83CCED` | `#AC9BF5` | `#E4EFF9` |
| **C. 月下凛花 Lunar Blossom** | 春晓 · 日间 | `#FAF8FB` | `#F2EDF5` | `#FFFDFF` | `#9276AF` | `#D6A4B7` | `#352D40` |
| **C. 月下凛花 Lunar Blossom** | 月影 · 夜间 | `#171520` | `#211D2B` | `#2B2536` | `#C6A8E4` | `#E1AEC5` | `#F0E8F4` |

三套主题在圆角尺度（`Polar 12/24px`、`Aurora 10/20px`、`Lunar 14/26px`）、行距（Lunar 正文 `1.72`）、背景几何水印（冰晶六边形 / 极坐标星轨 / 月下弧线）以及 Rinko 3D 花瓣形态上均有实质区分。

---

## 4. 字体与科研可视化规范

- **字体栈**：本地离线打包 `Inter Variable` + `JetBrains Mono Variable`（OFL-1.1），搭配中文系统字体（思源黑体 / 苹方 / 微软雅黑）。中文标题采用中等字重（`500`），避免过粗。
- **非红绿双形编码**：实验室中所有正误图表均不使用红/绿区分，而采用 **蓝色实心圆点 `●`（正确 / 同轴 1 点）** 与 **暖琥珀空心菱形 `◇`（错误 / 跨轴 3 点）** 的双形 + 双色阶编码。
- **动效时长**：Hover `140ms`、按钮反馈 `120ms`、菜单展开 `190ms`、侧边栏 `250ms`、页面切换 `240ms`、主题切换 `360ms`；系统或用户启用减少动态效果时自动归零。
