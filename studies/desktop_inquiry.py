"""Opt-in desktop smoke. Use a private temporary library and local Ollama if present."""

import json
import tempfile
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright
from rinko.server import server


def run():
    snapshots = []
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        path = Path(tmp) / "lab.json"
        with server(0, science_library_path=path, planner="auto") as s:
            Thread(target=s.serve_forever, daemon=True).start()
            try:
                b = pw.chromium.launch(channel="chrome", headless=True)
                page = b.new_page()
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.set_default_timeout(90000)
                url = f"http://127.0.0.1:{s.server_port}/"
                page.goto(url)

                def send(q):
                    box = page.get_by_role("textbox")
                    box.fill(q)
                    with page.expect_response("**/api/cognition") as response:
                        box.press("Enter")
                    rep = response.value
                    assert rep.ok, rep.text()
                    data = rep.json()
                    page.get_by_role("log").get_by_text(
                        data["answer"], exact=True
                    ).last.wait_for()
                    exp = data["evidence"].get("experiment", {})
                    snap = dict(
                        message=q,
                        answer=data["answer"],
                        metrics=data["metrics"],
                        planner=data["evidence"].get("language", {}).get("planner"),
                        state=exp.get("status"),
                        reused=exp.get("reused"),
                    )
                    snapshots.append(snap)
                    print(
                        data["kind"],
                        snap["state"],
                        snap["reused"],
                        data["answer"][:55],
                        flush=True,
                    )
                    return exp

                send("你好，凛子，你能帮我做什么？")
                exp = send("请分析这些观测 (0,0) (1,1) (2,4)")
                for _ in range(2):
                    q = exp["query"]
                    v = q * q + q * (q - 1) * (q - 2)
                    exp = send(f"实测为 {v:.15g}")
                assert exp["counterexamples"] and exp["status"] == "empirical"
                send("你为什么改变了之前的看法？")
                send("研究单摆周期与摆长的关系")
                sim = send("继续模拟")
                assert sim["simulation"] == "pendulum"
                page.reload()
                exp = send("看看另一组 (0,3) (1,5) (2,11) (3,33)")
                assert exp["reused"]
                assert not errors, errors
                b.close()
            finally:
                s.shutdown()
    return snapshots


if __name__ == "__main__":
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(run(), ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
