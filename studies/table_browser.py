"""Browser acceptance from the real composer through HTTP, including file input."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import sync_playwright
from rinko.server import server
from .table_challenge import trajectory


def run():
    out = []
    with (
        TemporaryDirectory() as tmp,
        sync_playwright() as pw,
        server(0, science_library_path=Path(tmp) / "lab.json") as http,
    ):
        Thread(target=http.serve_forever, daemon=True).start()
        try:
            browser = pw.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_default_timeout(90000)
            page.goto(f"http://127.0.0.1:{http.server_port}/")
            box = page.get_by_role("textbox")

            def submit(msg, expected, attachment=None):
                box.fill(msg)
                if attachment:
                    page.locator('input[accept*=".csv"]').set_input_files(
                        dict(
                            name="observations.csv",
                            mimeType="text/csv",
                            buffer=attachment.encode(),
                        )
                    )
                    page.wait_for_function(
                        "n => document.querySelector('textarea').value.length === n",
                        arg=len(msg) + len(attachment) + 1,
                    )
                    msg += "\n" + attachment
                assert box.input_value() == msg
                with page.expect_response("**/api/cognition") as resp:
                    box.press("Enter")
                r = resp.value
                assert r.ok, r.text()
                reply = r.json()
                assert r.request.post_data_json["message"] == msg
                assert reply["metrics"]["rows"] == expected, reply["answer"]
                assert reply["kind"] == "observations"
                page.get_by_role("log").get_by_text(
                    reply["answer"], exact=True
                ).last.wait_for()
                out.append(
                    dict(
                        chars=len(msg),
                        bytes=len(r.request.post_data_buffer),
                        rows=expected,
                        columns=reply["metrics"]["columns"],
                        mode=reply["evidence"]["mode"],
                        status=r.status,
                        elapsed_ms=reply["metrics"]["elapsed_ms"],
                    )
                )

            submit(
                "我拿到了一段匿名记录。能否自己找出解释它的规律？\n" + trajectory(61),
                61,
            )
            submit("请只预测 B，用最后一段验证。", 61)
            submit("请研究这组物理观测，能发现怎样的变化规律？", 2500, trajectory(2500))
            submit("改成同一时刻的静态关系，解释 B。", 2500)
            assert not errors, errors
            browser.close()
        finally:
            http.shutdown()
    return out


if __name__ == "__main__":
    result = run()
    print(result)
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
