"""Browser replay of public synthetic inputs. No labels read here."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
from zipfile import ZipFile
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BASE = "d7eef236a73a33c9361a53d22af551eab3e07456"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", action="store_true")
    parser.add_argument(
        "--inputs", type=Path, default=Path(__file__).with_name("public_observations")
    )
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        directory = Path(tmp).resolve()
        source = ROOT
        if args.before:
            archive = directory / "baseline.zip"
            subprocess.run(
                ["git", "archive", "--format=zip", "-o", str(archive), BASE, "rinko"],
                cwd=ROOT,
                check=True,
            )
            with ZipFile(archive) as z:
                z.extractall(directory)
            source = directory
        sys.path.insert(0, str(source))
        from rinko import server as svc

        assert Path(svc.__file__).resolve().parent == source / "rinko"
        runs = {}
        with (
            sync_playwright() as pw,
            svc.server(
                0, science_library_path=directory / "bank.json", planner="off"
            ) as http,
        ):
            thread = Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                chrome = shutil.which("chromium") or shutil.which("google-chrome")
                browser = pw.chromium.launch(
                    **({"executable_path": chrome} if chrome else {"channel": "chrome"})
                )
                for task, messages in [
                    ("raw_signal", ["", "请预测未来40步，逐行列出预测结果。"]),
                    (
                        "wake",
                        [
                            "请研究两列观测的变化规律，给出离散更新关系。",
                            "请预测未来40步，逐行列出预测结果。",
                            "沿用上次选中的表示，预测接下来13步。",
                            "仅用原始离散公式从末两行同步自由推演40步。",
                        ],
                    ),
                    (
                        "threshold",
                        [
                            "请研究 Y 与 X 的关系，找出可用于预测的公式。",
                            "预测 X 分别为0.72、1.02、1.32、1.62、1.92、2.22、2.52、2.82、2.88、2.94、3.00 时的Y值",
                            "预测 X 分别为2.94、0.72、2.94 时的 Y 值",
                        ],
                    ),
                ]:
                    data = (
                        (
                            args.inputs
                            / (("wake" if task == "raw_signal" else task) + ".csv")
                        )
                        .read_text(encoding="utf-8-sig")
                        .strip()
                    )
                    turns = []
                    page = browser.new_page()
                    errors = []
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    page.set_default_timeout(90000)
                    page.goto(
                        f"http://127.0.0.1:{http.server_port}/",
                        wait_until="domcontentloaded",
                    )
                    for i, prompt in enumerate(
                        messages[:2] if args.before else messages
                    ):
                        message = (
                            prompt if i else (prompt + "\n" + data if prompt else data)
                        )
                        box = page.get_by_role("textbox")
                        box.fill(message)
                        start = perf_counter()
                        with page.expect_response("**/api/cognition") as event:
                            box.press("Enter")
                        resp = event.value
                        assert (
                            resp.ok
                            and resp.request.post_data_json["message"] == message
                        )
                        r = resp.json()
                        answer = r["answer"]
                        page.get_by_role("log").get_by_text(
                            answer, exact=True
                        ).last.wait_for()
                        e = r.get("evidence", {})
                        keep = (
                            "lineage",
                            "checks",
                            "plan",
                            "forecast",
                            "original_forecast",
                            "horizon",
                            "static_query",
                            "static_model",
                            "static_selection",
                            "generated_programs",
                            "paired",
                            "failures",
                        )
                        elapsed = round((perf_counter() - start) * 1000, 2)
                        turns.append(
                            dict(
                                prompt=prompt,
                                answer=answer,
                                ms=elapsed,
                                kind=r.get("kind"),
                                metrics=r.get("metrics"),
                                evidence={k: e[k] for k in keep if k in e},
                            )
                        )
                        print(
                            task,
                            i,
                            elapsed,
                            r.get("kind"),
                            list(turns[-1]["evidence"]),
                            answer[:75],
                            flush=True,
                        )
                    page.close()
                    runs[task] = dict(
                        input_sha256=hashlib.sha256(data.encode()).hexdigest(),
                        turns=turns,
                        errors=errors,
                    )
                browser.close()
            finally:
                http.shutdown()
                thread.join(timeout=10)
        path = Path(__file__).with_name(
            "representation_before.json"
            if args.before
            else "representation_browser.json"
        )
        path.write_text(
            json.dumps(runs, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
            encoding="utf8",
        )
        assert not any(v["errors"] for v in runs.values())
        if not args.before:
            a, b = (
                [t["evidence"] for t in runs[k]["turns"]] for k in ("wake", "threshold")
            )
            f = a[1]["forecast"]
            assert (
                f["times"] == [30.25 + i * 0.25 for i in range(40)]
                and len(f["rows"]) == 40
            )
            assert (
                a[2]["forecast"]["model_id"] == f["model_id"]
                and len(a[2]["forecast"]["rows"]) == 13
            )
            assert a[3]["forecast"]["rows"] == a[1]["original_forecast"]["rows"]
            q = b[1]["static_query"]
            assert (
                len(q["rows"]) == 11
                and q["model_id"] == b[2]["static_query"]["model_id"]
            )
            assert [row["x"] for row in b[2]["static_query"]["rows"]] == [
                2.94,
                0.72,
                2.94,
            ]
            assert len({t["lineage"]["dataset"] for t in b}) == 1


if __name__ == "__main__":
    main()
