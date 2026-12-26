"""Exercise Rinko through the visible UI. Only previously published inputs are read."""

import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter

from playwright.sync_api import sync_playwright
from rinko import server as svc
from rinko.cognition import ResearchDesk

HERE = Path(__file__).parent
PROMPTS = {
    "wake": [
        "请研究两列观测的变化规律，给出离散更新关系。",
        "请预测未来40步，逐行列出预测结果。",
        "沿用上次选中的表示，预测接下来13步。",
        "仅用原公式从末两行同步自由推演40步。",
    ],
    "threshold": [
        "请研究 Y 与 X 的关系，找出可用于预测的公式。",
        "预测 X 分别为0.72、1.02、1.32、1.62、1.92、2.22、2.52、2.82、2.88、2.94、3.00 时的Y值",
        "预测 X 分别为2.94、0.72、2.94 时的 Y 值",
        "使用原模型预测 X 分别为2.94、0.72、2.94 时的 Y 值",
    ],
}
KEEP = {
    "lineage",
    "research",
    "forecast",
    "original_forecast",
    "horizon",
    "static_model",
    "static_query",
    "checks",
    "plan",
    "failures",
    "model_id",
}


def submit(page, message, prompt):
    page.bring_to_front()
    box = page.get_by_role("textbox")
    box.fill(message)
    assert box.input_value() == message
    started = perf_counter()
    with page.expect_response("**/api/cognition") as event:
        box.press("Enter")
    response = event.value
    assert response.ok, response.status
    payload = response.request.post_data_json
    assert payload["message"] == message
    reply = response.json()
    text = reply["answer"]
    assert text.strip()
    page.get_by_role("log").get_by_text(text, exact=True).last.wait_for(state="visible")
    evidence = reply.get("evidence", {})
    history = [
        row.get("research_id")
        for row in payload["history"]
        if row["role"] == "assistant"
    ]
    record = dict(
        prompt=prompt,
        http=response.status,
        visible=True,
        history=history,
        answer=text,
        ms=round(1000 * (perf_counter() - started), 2),
        metrics=reply.get("metrics"),
        evidence={k: v for k, v in evidence.items() if k in KEEP},
    )
    print(prompt[:28], record["ms"], list(record["evidence"]), flush=True)
    return record


def run():
    report = dict(
        scope="两个独立页面，前两轮后重建 ResearchDesk，保留同一路径的本地数据库。最后清空对话检查隔离。",
        tasks={},
        page_errors=[],
    )
    with (
        TemporaryDirectory() as tmp,
        sync_playwright() as pw,
        svc.server(
            0, science_library_path=Path(tmp) / "bank.json", planner="off"
        ) as http,
    ):
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            chrome = shutil.which("chromium") or shutil.which("google-chrome")
            browser = pw.chromium.launch(
                **({"executable_path": chrome} if chrome else {"channel": "chrome"})
            )
            report["browser"] = browser.version
            pages = {}
            for step in range(4):
                if step == 2:
                    http.desk = ResearchDesk(http.desk.path, planner="off")
                for name, sequence in PROMPTS.items():
                    message = prompt = sequence[step]
                    if not step:
                        data = (
                            (HERE / "public_observations" / (name + ".csv"))
                            .read_text("utf-8-sig")
                            .strip()
                        )
                        report["tasks"][name] = dict(
                            sha256=hashlib.sha256(data.encode()).hexdigest(), turns=[]
                        )
                        message += "\n" + data
                        page = pages[name] = browser.new_page()
                        page.on(
                            "pageerror",
                            lambda error: report["page_errors"].append(str(error)),
                        )
                        page.set_default_timeout(90000)
                        page.goto(
                            f"http://127.0.0.1:{http.server_port}/",
                            wait_until="domcontentloaded",
                        )
                    turn = submit(pages[name], message, prompt)
                    report["tasks"][name]["turns"].append(turn)
            page = pages["threshold"]
            page.get_by_role("button", name="新对话").click()
            message = "预测 X 为 2.94 时的 Y 值"
            report["cleared_session"] = submit(page, message, message)
            browser.close()
        finally:
            http.shutdown()
            thread.join(timeout=10)
    return report


def check(report):
    assert not report["page_errors"], report["page_errors"]
    sessions = set()
    tasks = {}
    for name, task in report["tasks"].items():
        prior = []
        dataset = None
        tasks[name] = []
        for i, turn in enumerate(task["turns"]):
            assert turn["history"] == prior
            ev = turn["evidence"]
            tasks[name].append(ev)
            path = ev["lineage"]
            assert path["parent"] == (prior[-1] if prior else None)
            prior.append(path["turn"])
            if not i:
                dataset = path["dataset"]
                sessions.add(dataset)
            assert dataset == path["dataset"]
            if i:
                research = ev["research"]
                assert {
                    "active_id",
                    "goal",
                    "roles",
                    "versions",
                    "plan",
                } <= research.keys()
                product = ev["forecast" if name == "wake" else "static_query"]
                assert research["versions"][research["active_id"]]["available"]
                assert research["versions"][research["original_id"]]["available"]
                assert research["outputs"] == len(product["rows"])
                assert path["model"] == research["active_id"] == product["model_id"], (
                    name,
                    i,
                    path,
                    product["model_id"],
                )
    assert len(sessions) == 2
    a, b = tasks["wake"], tasks["threshold"]
    chosen, again, base = (step["forecast"] for step in a[1:])
    assert chosen["times"] == [30.25 + i * 0.25 for i in range(40)]
    assert len(chosen["rows"]) == 40
    assert again["model_id"] == chosen["model_id"] != base["model_id"]
    assert again["rows"] == chosen["rows"][:13]
    assert base["model_id"] == a[1]["original_forecast"]["model_id"]
    assert base["rows"] == a[1]["original_forecast"]["rows"]
    frozen = b[0]["static_model"]
    chosen, again, base = (step["static_query"] for step in b[1:])
    assert chosen["model_id"] == frozen["model_id"] == again["model_id"]
    assert base["model_id"] == frozen["original_id"] != chosen["model_id"]
    assert chosen["training_id"] == again["training_id"] == base["training_id"]
    assert len(chosen["rows"]) == 11
    assert [r["outside_observed"] for r in chosen["rows"]] == [False] * 7 + [True] * 4
    for q in (chosen, again, base):
        lo, hi = q["bounds"]
        assert all(r["extrapolated"] == (not lo <= r["x"] <= hi) for r in q["rows"])
    for q in (again, base):
        assert [r["x"] for r in q["rows"]] == [2.94, 0.72, 2.94]
    assert [r["y"] for r in base["rows"]] == [r["original_y"] for r in again["rows"]]
    cleared = report["cleared_session"]
    assert not cleared["history"]
    assert "static_query" not in cleared["evidence"]
    assert cleared["evidence"].get("lineage", {}).get("dataset") not in sessions


def main():
    report = run()
    check(report)
    report["passed"] = True
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
