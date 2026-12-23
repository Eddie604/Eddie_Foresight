"""Exercise the shipped UI with a local synthetic instrument, including a rejected row."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import sync_playwright
from rinko.server import server
import numpy as np


def sample(points):
    a, b = np.asarray(points).T
    return np.column_stack([np.cos(a) * b + a * b**2, np.tanh(a * b) - b])


def csv(points):
    return "p,q,C,D\n" + "\n".join(
        ",".join(map(str, row))
        for row in np.column_stack((points, sample(points))).tolist()
    )


def run():
    src = Path(__file__).parent
    report = dict(turns=[], errors=[])
    rng = np.random.default_rng(7681)
    x = rng.uniform(-1, 1, (28, 2))
    x[:, 1] = x[:, 0] * 0.91 + x[:, 1] * 0.09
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
            page.set_default_timeout(6000)
            report["browser"] = browser.version
            page.on("pageerror", lambda e: report["errors"].append(str(e)))
            page.goto(f"http://127.0.0.1:{http.server_port}/")

            def send(prompt):
                box = page.get_by_role("textbox")
                box.fill(prompt)
                with page.expect_response("**/api/cognition") as event:
                    box.press("Enter")
                res = event.value
                assert res.ok, res.text()
                reply = res.json()
                page.get_by_role("log").get_by_text(
                    reply["answer"], exact=True
                ).last.wait_for()
                e = reply["evidence"]
                report["turns"].append(
                    dict(prompt=prompt, answer=reply["answer"], evidence=e)
                )
                return e

            (src / "active_example.csv").write_text(csv(x) + "\n")
            e = send("设计主动实验，预算16次，范围[-1.7,1.7]，误差界0\n" + csv(x))
            assert e["diagnosis"]["axis_ratio"] < 0.25
            keep = send("继续研究")
            bad = send("实验结果\n" + csv(x[:8]))
            assert not bad["checks"]["accepted"]
            for saved in (keep, bad):
                assert saved["frozen"] == e["frozen"] and saved["points"] == e["points"]
            for i in (1, 2):
                pts = e["points"]
                assert len(pts) == 8
                want = np.sqrt(
                    np.mean((np.asarray(e["frozen"]) - sample(pts)) ** 2, axis=0)
                )
                data = csv(pts[::-1])
                (src / f"active_batch{i}.csv").write_text(data + "\n")
                e = send("实验结果\n" + data)
                np.testing.assert_allclose(e["rmse"], want, atol=1e-12)
            assert e["checks"]["completed"] and not e["points"]
            end = send("预测实验\np,q\n0.4,0.3")
            assert len(end["predicted_rows"]) == 1
            assert end["lineage"]["model"] == e["lineage"]["model"]
            assert not report["errors"]
        finally:
            browser.close()
            http.shutdown()
    return report


if __name__ == "__main__":
    result = run()
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    print(len(result["turns"]), result["errors"])
