# 前端构建、离线运行与打包说明

## 1. 运行架构与便携性保证

- 普通用户**无需安装 Node.js**。Vite 构建产物已预先输出至 `rinko/web/`，并随 Python 包及单文件 `dist/Rinko.pyz` 一同分发。
- 全部 JS、CSS、SVG、ICO 与 `Inter` / `JetBrains Mono` `.woff2` 字体均由本机 HTTP 服务提供，严格离线运行（CSP `default-src 'self'`），无任何外部 CDN 请求。

### 常用启动方式

```sh
# 方式 A：Windows 双击启动
Run-Rinko.cmd

# 方式 B：Python 模块启动
python -m rinko --ui

# 方式 C：单文件 zipapp 启动（可脱离源码目录运行）
python dist/Rinko.pyz --ui
```

---

## 2. 前端开发与构建

源码位于 `frontend/`（React 19 + TypeScript + Vite 6 + Tailwind CSS v4 + Three.js + Motion + Lucide + D3）：

```sh
# 1. 安装前端依赖（仅开发/修改前端时需要 Node.js）
npm --prefix frontend install

# 2. 本地热更新开发（可配合 python -m rinko --ui --port 8765 --no-browser）
npm --prefix frontend run dev

# 3. 类型检查与生产构建（输出至 ../rinko/web）
npm --prefix frontend run build
```

---

## 3. 品牌视觉资产重生成

Rinko 的矢量 SVG（浅色/深色/迷你）、透明背景 PNG（128/256/512px）及多尺寸 Windows ICO（`16..256px`）由以下脚本确定性生成，输出至 `frontend/public/` 与 `docs/brand/`：

```sh
python scripts/generate_brand_assets.py
```

---

## 4. 打包 `Rinko.pyz` 与完整发布 ZIP

```sh
# 生成单文件离线可执行包 dist/Rinko.pyz
python package.py

# 运行核心算法与 Web 服务自动化回归测试
python -B -m unittest -v test_rinko test_web_ui

# 生成完整发布包 dist/Eddie_Foresight.zip
python scripts/build_release_zip.py
```
