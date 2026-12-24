"""Exercise actual Chromium, local HTTP and disk persistence in a temporary workspace."""

from contextlib import contextmanager
import json
from math import isclose
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import sync_playwright
from rinko.server import server


@contextmanager
def running(path):
    with server(0, science_library_path=path, planner="off") as s:
        thread = Thread(target=s.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{s.server_port}/"
        finally:
            s.shutdown()
            thread.join(timeout=10)


def run():
    result = {}
    errors = []
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        path = Path(tmp) / "demo.json"
        browser = pw.chromium.launch(channel="chrome", headless=True)

        def connect(url):
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_default_timeout(60000)
            page.goto(url, wait_until="domcontentloaded")
            print("Loaded UI", flush=True)
            page.get_by_text("数理创造", exact=True).first.click()
            page.get_by_text("运行量纲约简 + 符号发现", exact=True).wait_for()
            page.locator("option[value=pendulum_t]").first.wait_for(state="attached")
            return page

        def exercise(label, button):
            with page.expect_response("**/api/science/theorize") as response:
                page.get_by_role("button", name=button, exact=True).click()
            r = response.value
            assert r.ok, r.text()
            model = r.json()["result"]
            e = model["evidence"]
            print(label, model["status"], e, flush=True)
            panel = page.get_by_role("status", name="物理研究证据")
            panel.get_by_text(e["reason"], exact=True).wait_for()
            for title, key, yes, no in [
                ("接口执行", "executed", "已完成", "未完成"),
                ("候选公式", "candidate", "已生成", "无候选"),
                ("独立验证", "validated", "通过", "未通过"),
                ("持久化", "persisted", "已写入", "未写入"),
            ]:
                row = panel.locator("dl > div").filter(has_text=title)
                assert row.locator("dd").inner_text() == (yes if e[key] else no)
            assert ("独立验证通过" in panel.inner_text()) == e["validated"]
            assert (model["status"] == "DISCOVERED") == e["validated"]
            result[label] = dict(
                status=model["status"],
                http=r.status,
                evidence=e,
                save_requested=r.request.post_data_json["record_to_library"],
                panel=panel.inner_text(),
            )
            return e

        with running(path) as url:
            page = connect(url)
            save = page.get_by_role("checkbox", name="独立验证通过后写入本地知识库")
            assert not save.is_checked()
            save.check()
            accepted = exercise("confirmed", "运行量纲约简 + 符号发现")
            assert accepted["validated"] and accepted["persisted"]
            saved = json.loads(path.read_text(encoding="utf8"))
            rng = Random(63107)
            sample = dict(
                X=[[rng.uniform(0.5, 4)] for _ in range(12)],
                y=[rng.uniform(0.5, 4) for _ in range(12)],
                var_specs=[dict(name="x", dim="1")],
                target_dim="1",
                task_name="independent_random_pairs",
            )
            page.get_by_text("验证自定义观测", exact=True).click()
            page.get_by_label("自定义物理观测 JSON").fill(json.dumps(sample))
            denied = exercise("unconfirmed", "检验观测")
            assert (
                denied["executed"]
                and not denied["validated"]
                and not denied["persisted"]
            )
            assert result["unconfirmed"]["status"] == "INCONCLUSIVE"
            assert saved == json.loads(path.read_text(encoding="utf8"))
            page.close()

        with running(path) as url:
            page = connect(url)
            page.get_by_text("MDL 概念创造库", exact=True).click()
            page.get_by_text("pendulum_t:", exact=False).first.wait_for()
            stored = page.request.get(url + "api/science/library").json()
            reloaded = json.loads(path.read_text(encoding="utf8"))
            assert reloaded["validated_laws"] == saved["validated_laws"]
            # Verification replays rounded observations on load.
            assert isclose(
                stored["validated_laws"][0]["mse_ood"],
                saved["validated_laws"][0]["mse_ood"],
                abs_tol=1e-12,
            )
            for field in ["task", "formula", "n_ood", "ood_fingerprint"]:
                assert (
                    stored["validated_laws"][0][field]
                    == saved["validated_laws"][0][field]
                )
            assert len(stored["validated_laws"]) == 1
            result["after_restart"] = dict(
                tasks=[law["task"] for law in stored["validated_laws"]]
            )
            page.reload(wait_until="domcontentloaded")
            messages = []
            for question in [
                "请研究这些观测 (0,1) (1,4) (2,9) (3,16) (4,25)",
                "刚才的公式在 x=8 时是多少？",
            ]:
                box = page.get_by_role("textbox").first
                box.fill(question)
                with page.expect_response("**/api/cognition") as response:
                    box.press("Enter")
                r = response.value
                assert r.ok, r.text()
                reply = r.json()
                page.get_by_role("log").get_by_text(
                    reply["answer"], exact=True
                ).last.wait_for()
                messages.append(dict(question=question, answer=reply["answer"]))
            assert abs(reply["evidence"]["prediction"] - 81) < 1e-7
            result["followup"] = messages
            page.close()
        browser.close()
        assert not errors, errors
        result["page_errors"] = errors
    return result


if __name__ == "__main__":
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(run(), ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
