"""Known oscillator regression via the real desktop. No synthetic future in the solver."""

import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter

import numpy as np
from playwright.sync_api import sync_playwright
from rinko.server import server
from rinko.projection import ar2
from .replay_public import DATA, audit


def observations():
    a, b, u, v = 1.35, -0.48, 0.12, 0.57
    seed = 317

    def noise():
        nonlocal seed
        seed = seed * 16807 % 2147483647
        return 0.002 * (2 * seed / 2147483647 - 1)

    for i in range(81):
        yield f"{i * 0.2:.1f},{a + noise():.4f},{b + noise():.4f}"
        for _ in range(200):
            p = 0.85 * math.sin(a - b)
            u += 0.001 * (-3 * math.sin(a) - p - 0.06 * u)
            v += 0.001 * (-1.8 * math.sin(b) + p - 0.04 * v)
            a += 0.001 * u
            b += 0.001 * v


def run():
    public = DATA.read_text(encoding="utf-8-sig").strip()
    x = np.loadtxt(DATA, delimiter=",", skiprows=1)[:, 1:]
    report = dict(
        scope="已知题回归，先在桌面页面冻结，再由评估脚本生成后续观测。",
        turns=[],
        page_errors=[],
    )
    with (
        TemporaryDirectory() as tmp,
        sync_playwright() as pw,
        server(0, science_library_path=Path(tmp) / "lab.json", planner="off") as http,
    ):
        Thread(target=http.serve_forever, daemon=True).start()
        path = shutil.which("chromium") or shutil.which("google-chrome")
        browser = pw.chromium.launch(
            **({"executable_path": path} if path else {"channel": "chrome"})
        )
        try:
            page = browser.new_page()
            page.on("pageerror", lambda exc: report["page_errors"].append(str(exc)))
            page.goto(f"http://127.0.0.1:{http.server_port}/")
            report["browser"] = browser.version

            def send(text):
                box = page.get_by_role("textbox")
                box.fill(text)
                start = perf_counter()
                with page.expect_response("**/api/cognition") as event:
                    box.press("Enter")
                res = event.value
                assert res.ok, res.text()
                reply = res.json()
                page.get_by_role("log").get_by_text(
                    reply["answer"], exact=True
                ).last.wait_for()
                report["turns"].append(
                    dict(
                        prompt=text,
                        answer=reply["answer"],
                        ms=round(1000 * (perf_counter() - start), 2),
                        checks=reply["evidence"].get("checks"),
                    )
                )
                return reply["evidence"]

            first = send(public)
            frozen = send(
                "只用末两行联合外推20步。检查奇点和压力测试，比较单步和自由递推，寻找共享中间变量与连续方程，对比改造前后的长期预测。"
            )
            page.locator("summary").filter(has_text="预测表").last.click()
            count = (
                page.get_by_role("table", name="联合递推结果")
                .last.locator("tbody tr")
                .count()
            )
            assert count == 20
            report["rendered_rows"] = count
            checks = audit(first, frozen, public)
            report["prior_checks"] = checks["checks"]
            assert all(checks["checks"].values()), checks
            report["stress"] = frozen["stress"]
            report["continuous"] = frozen["continuous"]
            paths = {
                "original": frozen["forecast"]["rows"],
                "modified": frozen["alternative"]["rows"],
                "ar2": ar2(x, 20),
                "persistence": np.tile(x[-1], (20, 1)).tolist(),
            }
            report["paths"] = paths
            preserved = send("继续研究")
            assert preserved["checks"]["preserved"]
            data = list(observations())
            assert public.splitlines()[1:] == data[:61]
            actual = np.array([r.split(",")[1:] for r in data[61:]], float)
            report["rmse"] = {
                key: np.sqrt(np.mean((np.asarray(rows) - actual) ** 2, axis=0)).tolist()
                for key, rows in paths.items()
            }
            graded = send("新的实测结果，请复核。\nt,A,B\n" + "\n".join(data[61:]))[
                "prospective_validation"
            ]
            report["grade"] = graded
            for key in ("original", "modified"):
                np.testing.assert_allclose(
                    list(graded["scores"][key]["rmse"].values()), report["rmse"][key]
                )
            next_run = send("用推荐模型再外推5步。")
            assert len(next_run["forecast"]["rows"]) == 5
            assert next_run["forecast"]["origin"] == 16.0
            assert (
                next_run["forecast"]["model_id"]
                == frozen[
                    {
                        "original": "forecast",
                        "modified": "alternative",
                        "repaired": "repair_projection",
                    }[graded["best"]]
                ]["model_id"]
            )
            assert not report["page_errors"]
        finally:
            browser.close()
            http.shutdown()
    return report


if __name__ == "__main__":
    result = run()
    print(result["rmse"], result["grade"]["best"])
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
