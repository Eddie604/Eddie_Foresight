"""Visible data, real HTTP/browser, and a future kept out of the conversation until scoring."""

import json
from time import perf_counter
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import numpy as np
from playwright.sync_api import sync_playwright
from rinko.server import server


def run(n=61, h=20):
    t = np.arange(n + h) * 0.125
    a = np.sin(t * 0.72) + 0.23 * np.cos(1.37 * t + 0.42)
    b = np.cos(t * 0.72) - 0.41 * np.sin(1.37 * t + 0.42)

    def table(first, end):
        return "t,A,B\n" + "\n".join(
            f"{u:.12g},{v:.12g},{w:.12g}"
            for u, v, w in zip(t[first:end], a[first:end], b[first:end])
        )

    record = {"table": table(0, n), "turns": []}
    with (
        TemporaryDirectory() as tmp,
        sync_playwright() as p,
        server(0, science_library_path=Path(tmp) / "lab.json", planner="auto") as s,
    ):
        Thread(target=s.serve_forever, daemon=True).start()
        browser = p.chromium.launch(channel="chrome", headless=True)
        try:
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_default_timeout(100000)
            page.goto(f"http://127.0.0.1:{s.server_port}/")

            def send(message):
                box = page.get_by_role("textbox")
                box.fill(message)
                start = perf_counter()
                with page.expect_response("**/api/cognition") as response:
                    box.press("Enter")
                rep = response.value
                assert rep.ok, rep.text()
                raw = rep.request.post_data_json
                if record["turns"]:
                    assert (
                        raw["history"][-1]["research_id"]
                        == record["turns"][-1]["reply"]["research_id"]
                    )
                r = rep.json()
                page.get_by_role("log").get_by_text(
                    r["answer"], exact=True
                ).last.wait_for()
                record["turns"].append(
                    dict(
                        request=message,
                        reply=r,
                        browser_ms=round((perf_counter() - start) * 1000, 3),
                    )
                )
                print(r["answer"][:110], r["metrics"], flush=True)
                return r["evidence"]

            first = send(
                "这是一组没有标注规律的物理数据，请给每个状态建立模型。\n"
                + record["table"]
            )
            q = f"调用刚刚建立的方程，只从末尾两次测量开始联合外推 {h} 步。检查奇异点，寻找共同驱动，创造中间变量，推导连续方程，对照修改前后长期表现。请记录过程。"
            projected = send(q)
            f = projected["forecast"]
            assert first["lineage"]["model"] == f["model_id"]
            assert len(f["rows"]) == h and f["status"] == "complete"
            assert all(projected["checks"].values()), projected["checks"]
            assert "continuous" in projected and "comparison" in projected
            page.locator("summary").filter(has_text="预测表").last.click()
            assert (
                page.get_by_role("table", name="联合递推结果")
                .last.locator("tbody tr")
                .count()
                == h
            )
            assert projected["paired"]["model_id"] == f["model_id"]
            assert projected["stress"]["tests"]
            assert "experiment" in projected
            # Recreate the desk on disk, keeping the page and pending forecasts.
            from rinko.cognition import ResearchDesk

            s.desk = ResearchDesk(s.desk.path, planner="auto")
            record["desk_reopened"] = True
            truth = np.column_stack((a[n:], b[n:]))
            record["future_rmse"] = {
                key: np.sqrt(
                    np.mean((np.asarray(projected[key]["rows"]) - truth) ** 2, axis=0)
                ).tolist()
                for key in ("forecast", "alternative")
            }
            labels = send("后来实际测得以下数值。核对原先的预测。\n" + table(n, n + h))
            assert labels["prospective_validation"]["n"] == h
            report = labels["prospective_validation"]["paired"]
            assert report["model_id"] == f["model_id"]
            assert report["free"]["rows"] == f["rows"]
            page.locator("summary").filter(has_text="同一公式逐步核验").last.click()
            assert (
                page.get_by_role("table", name="单步与自由递推核验")
                .last.locator("tbody tr")
                .count()
                == h
            )
            applied = send("用推荐模型，从新的末两行出发向后算七步。")
            assert len(applied["forecast"]["rows"]) == 7
            assert applied["forecast"]["origin"] == float(t[-1])
            assert not errors, errors
        finally:
            browser.close()
            s.shutdown()
    return record


if __name__ == "__main__":
    result = run()
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    print(result["future_rmse"])
