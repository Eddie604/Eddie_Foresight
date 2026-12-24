"""Anonymous three-channel regression in the shipped web UI.

python -m studies.equation_browser --before  # isolated frozen service + web bundle
python -m studies.equation_browser           # same messages, current working tree
"""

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

BASE = "8b4a58154cab57f675e1b878d80462e9a88599ed"
ROOT = Path(__file__).resolve().parents[1]


def observations(count=401):
    """RK4 from a known system, kept entirely outside the research service."""

    def rhs(s):
        x, y, z = s
        return (10 * (y - x), x * (28 - z) - y, x * y - 8 * z / 3)

    s = (1.2, -0.4, 2.7)
    dt = 0.001
    rows = ["t,A,B,C"]
    for i in range(count):
        rows.append(f"{i * 0.02:.2f}," + ",".join(f"{v:.10f}" for v in s))
        for _ in range(20):
            a = rhs(s)
            b = rhs([v + dt * d / 2 for v, d in zip(s, a)])
            c = rhs([v + dt * d / 2 for v, d in zip(s, b)])
            d = rhs([v + dt * g for v, g in zip(s, c)])
            s = tuple(
                v + dt * (w + 2 * x + 2 * y + z) / 6
                for v, w, x, y, z in zip(s, a, b, c, d)
            )
    return "\n".join(rows)


def run(service_root, before):
    # Each CLI invocation starts a fresh interpreter. Never import the working
    # copy when measuring the baseline, including its embedded JavaScript.
    sys.path.insert(0, str(service_root))
    from rinko import server as svc

    assert Path(svc.__file__).resolve().parent == service_root / "rinko"

    data = observations()
    texts = [
        "我记录了三路同时变化的信号。请根据这些观测研究它们的变化规律。\n" + data,
        "用上面的数据提取连续微分方程，检查是否存在等价的简化表示。逐项消融，比较简化前后的方程、项数、参数数和计算成本，解释取舍。",
        "沿用刚才的连续方程，检验初值扰动会怎样影响轨迹，能否判断混沌？请检验长期统计特征，说明证据的局限。",
    ]
    out = dict(
        scope="已知系统的匿名回归。研究服务只能看到观测与追问。",
        source=BASE if before else "working tree",
        rows=len(data.splitlines()) - 1,
        csv_sha256=hashlib.sha256(data.encode()).hexdigest(),
        turns=[],
        page_errors=[],
    )
    with (
        TemporaryDirectory() as tmp,
        sync_playwright() as pw,
        svc.server(
            0, science_library_path=Path(tmp) / "demo.json", planner="off"
        ) as http,
    ):
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            chrome = shutil.which("chromium") or shutil.which("google-chrome")
            browser = pw.chromium.launch(
                **({"executable_path": chrome} if chrome else {"channel": "chrome"})
            )
            out["browser"] = browser.version
            page = browser.new_page()
            page.on("pageerror", lambda e: out["page_errors"].append(str(e)))
            page.set_default_timeout(180000)
            page.goto(
                f"http://127.0.0.1:{http.server_port}/", wait_until="domcontentloaded"
            )
            for i, text in enumerate(texts):
                box = page.get_by_role("textbox")
                box.fill(text)
                assert box.input_value() == text
                start = perf_counter()
                with page.expect_response("**/api/cognition") as event:
                    box.press("Enter")
                r = event.value
                assert r.ok, r.text()
                assert r.request.post_data_json["message"] == text
                reply = r.json()
                answer = reply["answer"]
                assert answer.strip()
                page.get_by_role("log").get_by_text(answer, exact=True).last.wait_for()
                e = reply.get("evidence") or {}
                continuous = e.get("continuous") or {}
                audit = continuous.get("audit")
                trajectory = e.get("trajectory")
                turn = dict(
                    prompt=text.splitlines()[0],
                    http=r.status,
                    kind=reply.get("kind"),
                    answer=answer,
                    ms=round(1000 * (perf_counter() - start), 1),
                    metrics=reply.get("metrics"),
                    checks=e.get("checks"),
                    continuous_keys=list(continuous),
                    equations=continuous.get("equations"),
                    audit=audit,
                    trajectory=trajectory,
                )
                out["turns"].append(turn)
                print(
                    i + 1,
                    turn["kind"],
                    turn["ms"],
                    list(continuous),
                    bool(trajectory),
                    answer[:120],
                    flush=True,
                )
            browser.close()
        finally:
            http.shutdown()
            thread.join(timeout=10)
    assert not out["page_errors"], out["page_errors"]
    assert out["turns"][0]["metrics"]["rows"] == out["rows"]
    if not before:
        audit = out["turns"][1]["audit"]
        assert audit and "equivalence" in audit and audit["decision"], out["turns"][1][
            "answer"
        ]
        for version in ["before", "after"]:
            record = audit[version]
            assert len(record["equations"]) == 3
            assert {"terms", "parameters", "cost"} <= record.keys()
        trajectory = out["turns"][2]["trajectory"]
        assert trajectory and trajectory["summary"], out["turns"][2]["answer"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", action="store_true")
    if parser.parse_args().before:
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            archive = folder / "baseline.zip"
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(ROOT),
                    "archive",
                    "--format=zip",
                    "--output",
                    str(archive),
                    BASE,
                    "rinko",
                ],
                check=True,
            )
            with ZipFile(archive) as z:
                z.extractall(folder)
            report = run(folder, True)
        path = Path(__file__).with_name("equation_before.json")
    else:
        report = run(ROOT, False)
        path = Path(__file__).with_suffix(".json")
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
