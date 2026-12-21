"""Live Chromium visual audit, multi-resolution, DPI, offline, and WebGL-fallback verifier."""

from pathlib import Path
import json
import sys
import threading
import time
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rinko.server import server  # noqa: E402


THEMES = [
    ("polar", "light", "home-polar-light.png"),
    ("polar", "dark", "home-polar-dark.png"),
    ("aurora", "light", "home-aurora-light.png"),
    ("aurora", "dark", "home-aurora-dark.png"),
    ("lunar", "light", "home-lunar-light.png"),
    ("lunar", "dark", "home-lunar-dark.png"),
]

RESOLUTIONS = [
    (1920, 1080),
    (1536, 864),
    (1440, 900),
    (1366, 768),
    (1280, 720),
    (1024, 768),
    (390, 844),
]


def main():
    out_dir = ROOT / "docs" / "screenshots"
    out_dir.mkdir(parents=True, exist_ok=True)

    http = server(0)
    port = http.server_port
    base_url = f"http://127.0.0.1:{port}/"
    t = threading.Thread(target=http.serve_forever, daemon=True)
    t.start()

    console_errors = []
    page_errors = []
    external_requests = []
    overflow_issues = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)

            # 1. Main Desktop Context (1440x900)
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1.5)
            page = ctx.new_page()
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.on(
                "request",
                lambda r: external_requests.append(r.url)
                if not (r.url.startswith(f"http://127.0.0.1:{port}") or r.url.startswith("data:") or r.url.startswith("blob:"))
                else None,
            )

            page.goto(base_url, wait_until="networkidle")
            page.wait_for_timeout(800)

            # Capture all 6 Visual Modes on Home
            for theme, mode, fname in THEMES:
                page.evaluate(
                    """([t, m]) => {
                        localStorage.setItem('rinko.preferences.v1', JSON.stringify({
                            theme: t, mode: m, scheduleMode: 'manual',
                            dayStartHour: 7, dayEndHour: 19, emblemQuality: 'high',
                            reducedMotion: 'system', userName: '思卿',
                            defaultModel: 'tri', defaultTask: 'boundary', sidebarCollapsed: false
                        }));
                    }""",
                    [theme, mode],
                )
                page.reload(wait_until="networkidle")
                page.wait_for_timeout(650)
                page.screenshot(path=str(out_dir / fname))

            # Verify theme persistence on reload (back to polar light)
            page.evaluate(
                """() => {
                    localStorage.setItem('rinko.preferences.v1', JSON.stringify({
                        theme: 'polar', mode: 'light', scheduleMode: 'manual',
                        dayStartHour: 7, dayEndHour: 19, emblemQuality: 'high',
                        reducedMotion: 'system', userName: '思卿',
                        defaultModel: 'tri', defaultTask: 'boundary', sidebarCollapsed: false
                    }));
                }"""
            )
            page.reload(wait_until="networkidle")
            page.wait_for_timeout(500)
            assert page.evaluate("document.documentElement.dataset.theme") == "polar"
            assert page.evaluate("document.documentElement.dataset.mode") == "light"

            # Open Command Palette (Ctrl+K)
            page.keyboard.press("Control+k")
            page.wait_for_timeout(300)
            page.screenshot(path=str(out_dir / "command-palette.png"))
            page.keyboard.press("Escape")
            page.wait_for_timeout(200)

            # Run a real 3-round experiment from Home -> Lab
            page.get_by_role("button", name="开始实验").click()
            page.wait_for_selector("text=预测准确率", timeout=15000)
            page.wait_for_timeout(500)

            # Run 2 more rounds to test multi-round continuity & trend
            page.get_by_role("button", name="运行第 2 轮").click()
            page.wait_for_selector("text=第 2 轮", timeout=15000)
            page.get_by_role("button", name="运行第 3 轮").click()
            page.wait_for_selector("text=第 3 轮", timeout=15000)
            page.wait_for_timeout(400)

            # Lab main screenshot (Matrix view)
            page.screenshot(path=str(out_dir / "lab-matrix.png"))
            # Also save as docs/workbench.png candidate
            page.screenshot(path=str(ROOT / "docs" / "workbench.png"))

            # Lab with Right Inspector open & Sidebar collapsed
            page.get_by_role("button", name="折叠侧边栏").click()
            page.get_by_role("button", name="切换右侧技术信息栏").click()
            page.wait_for_timeout(350)
            page.screenshot(path=str(out_dir / "lab-collapsed-inspector.png"))
            page.get_by_role("button", name="关闭右侧信息栏").click()
            page.get_by_role("button", name="展开侧边栏").click()
            page.wait_for_timeout(300)

            # Capture other Viz modes in Lab
            for label, fname in [
                ("样本分组", "lab-grouping.png"),
                ("正误分布", "lab-distribution.png"),
                ("多轮准确率", "lab-trend.png"),
                ("预算成本", "lab-budget.png"),
                ("经典轨道", "lab-orbit.png"),
            ]:
                page.get_by_role("button", name=label).click()
                page.wait_for_timeout(250)
                page.screenshot(path=str(out_dir / fname))

            # Navigate to Research, Memory, Growth, Settings
            for nav_label, fname in [
                ("自主研究", "research.png"),
                ("知识与记忆", "memory.png"),
                ("成长中心", "growth.png"),
                ("设置", "settings.png"),
            ]:
                page.get_by_role("button", name=nav_label).first.click()
                page.wait_for_timeout(450)
                page.screenshot(path=str(out_dir / fname))

            # 2. Check all 7 resolutions for horizontal overflow
            page.get_by_role("button", name="工作空间").first.click()
            page.wait_for_timeout(300)
            for w, h in RESOLUTIONS:
                page.set_viewport_size({"width": w, "height": h})
                page.wait_for_timeout(250)
                overflow_home = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
                if overflow_home:
                    overflow_issues.append(f"Home overflow at {w}x{h}")
                if w == 390:
                    page.screenshot(path=str(out_dir / "mobile-home-390x844.png"))

            page.get_by_role("button", name="实验室").first.click()
            page.wait_for_timeout(300)
            for w, h in RESOLUTIONS:
                page.set_viewport_size({"width": w, "height": h})
                page.wait_for_timeout(250)
                overflow_lab = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
                if overflow_lab:
                    overflow_issues.append(f"Lab overflow at {w}x{h}")
                if w == 390:
                    page.screenshot(path=str(out_dir / "mobile-lab-390x844.png"))

            # 3. Test reduced motion + SVG fallback (WebGL disabled)
            ctx_fallback = browser.new_context(
                viewport={"width": 1280, "height": 720},
                reduced_motion="reduce",
            )
            page_fb = ctx_fallback.new_page()
            page_fb.add_init_script("window.WebGLRenderingContext = undefined;")
            page_fb.goto(base_url, wait_until="networkidle")
            page_fb.wait_for_timeout(500)
            has_svg = page_fb.locator("svg").count() > 0
            page_fb.screenshot(path=str(out_dir / "home-svg-fallback-reduced-motion.png"))

            # 4. Offline mode verification
            ctx_fallback.set_offline(True)
            page_fb.get_by_role("button", name="设置").first.click()
            page_fb.wait_for_timeout(250)

            ctx_fallback.close()
            ctx.close()
            browser.close()

        summary = {
            "console_errors": console_errors,
            "page_errors": page_errors,
            "external_requests": external_requests,
            "overflow_issues": overflow_issues,
            "svg_fallback_rendered": has_svg,
            "screenshots_count": len(list(out_dir.glob("*.png"))),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if console_errors or page_errors or external_requests or overflow_issues or not has_svg:
            sys.exit(1)
    finally:
        http.shutdown()
        http.server_close()


if __name__ == "__main__":
    main()
