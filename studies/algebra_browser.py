"""Chrome regressions for displayed equations and the actual persisted executor."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Thread

import numpy as np
from playwright.sync_api import sync_playwright

from rinko import canonical, horizon, kernel, projection, server, static_query
from studies.core_browser import submit
from studies.equation_browser import observations


def cases():
    yield (
        "continuous",
        observations(),
        "我记录了三路同时变化的信号。请根据这些观测研究它们的变化规律。",
        "用上面的数据提取连续微分方程，检查是否存在等价的简化表示。逐项消融，比较简化前后的方程、项数、参数数和计算成本，解释取舍。",
    )
    yield (
        "dynamic",
        (Path(__file__).parent / "public_observations" / "wake.csv")
        .read_text("utf-8-sig")
        .strip(),
        "请研究两列观测的变化规律，给出离散更新关系。",
        "请预测未来40步，逐行列出预测结果。",
    )
    x = np.linspace(-1, 1, 70)
    yield (
        "static",
        "X,Y\n" + "\n".join(f"{a:.16g},{2 * a * a - 0.4 * a + 0.1:.16g}" for a in x),
        "请研究 Y 与 X 的关系，找出可用于预测的公式。",
        "预测 X 分别为0.5、-0.7、1.2、0.5 时的 Y 值",
    )


def verify(name, page, desk, record):
    first, last = record["turns"]
    ev = last["evidence"]
    path = ev["lineage"]
    assert path["parent"] == first["evidence"]["lineage"]["turn"], "unbound follow-up"
    assert path["dataset"] == first["evidence"]["lineage"]["dataset"], "dataset changed"
    reg = ev["research"]
    active = reg["active_id"]
    math = reg["math"]
    assert active == path["model"] == math["model_id"], "mismatched lineage and formula"
    assert reg["versions"][active]["available"], "executor missing"
    assert {"terms", "parameters", "bindings", "features"} <= math.keys(), (
        "incomplete audit"
    )
    assert math["verification"]["passed"], "display verification failed"
    answer = page.get_by_role("log").get_by_text(last["answer"], exact=True).last
    assert answer.is_visible()
    text = "".join(answer.inner_text().split())
    assert f"执行表示{active[:10]}" in text, "active model ID not visible"
    assert math["equations"], "empty equation set"
    for group in ["equations", "definitions"]:
        for lhs, rhs in math[group].items():
            token = f"{lhs}={rhs}"
            assert "".join(token.split()) in text, f"missing visible {group}: {token}"
    record["visible_math"] = True
    table, state, turn = desk.notebook.previous(
        [dict(role="assistant", research_id=path["turn"], text=last["answer"][:1600])]
    )
    assert turn == path["turn"]
    model = kernel.resolve(state, active)
    if name == "continuous":
        assert reg["versions"][active]["slot"] == "continuous"
        t, x = projection.coordinates(table, state)
        check = record["replay"] = canonical.equivalence(model, t, x)
        assert check["passed"], "physical-coordinate replay failed"
        assert model["audit"]["after"]["cost"] < model["audit"]["before"]["cost"]
        return
    if name == "dynamic":
        forecast = ev["forecast"]
        assert forecast["model_id"] == active != reg["original_id"]
        assert forecast["times"] == [30.25 + i * 0.25 for i in range(40)]
        t, x = projection.coordinates(table, state)
        replay = horizon.replay(
            model, t, x, [forecast["initial_dt"], *forecast["intervals"]]
        )
        assert replay["model_id"] == active and replay["times"] == forecast["times"]
        predicted = np.array(replay["rows"])
        actual = np.array(forecast["rows"])
    else:
        query = ev["static_query"]
        assert (
            query["model_id"] == active == first["evidence"]["static_model"]["model_id"]
        )
        assert model["method"] == "residual", "no residual model was selected"
        x = np.array([row["x"] for row in query["rows"]])
        assert x.tolist() == [0.5, -0.7, 1.2, 0.5]
        predicted = static_query._eval(model, x)
        actual = np.array([row["y"] for row in query["rows"]])
    record["replay"] = dict(
        rows=len(predicted), max_absolute_error=float(np.max(abs(actual - predicted)))
    )
    np.testing.assert_allclose(predicted, actual, atol=1e-12, rtol=1e-12)


def run():
    result = dict(
        scope="合成回归。通过页面发送两轮输入并核对可见回答，从服务端持久化版本独立调用执行器。",
        tasks={},
        failures=[],
    )
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        chrome = shutil.which("chromium") or shutil.which("google-chrome")
        browser = pw.chromium.launch(
            **({"executable_path": chrome} if chrome else {"channel": "chrome"})
        )
        result["browser"] = browser.version
        for name, data, question, follow in cases():
            record = result["tasks"][name] = dict(turns=[], page_errors=[])
            with server.server(
                0, science_library_path=Path(tmp) / f"{name}.json", planner="off"
            ) as http:
                thread = Thread(target=http.serve_forever, daemon=True)
                thread.start()
                page = browser.new_page()
                page.set_default_timeout(60000)
                page.on(
                    "pageerror",
                    lambda error, r=record: r["page_errors"].append(str(error)),
                )
                try:
                    page.goto(
                        f"http://127.0.0.1:{http.server_port}/",
                        wait_until="domcontentloaded",
                    )
                    record["turns"].append(
                        submit(page, question + "\n" + data, question)
                    )
                    record["turns"].append(submit(page, follow, follow))
                    verify(name, page, http.desk, record)
                    assert not record["page_errors"], "page errors"
                except Exception as exc:
                    issue = dict(
                        task=name, error=type(exc).__name__, description=str(exc)[:500]
                    )
                    result["failures"].append(issue)
                    print(issue, flush=True)
                finally:
                    page.close()
                    http.shutdown()
                    thread.join(timeout=10)
        browser.close()
    return result


if __name__ == "__main__":
    path = Path(__file__).with_suffix(".json")
    report = run()
    if path.exists():
        old = json.loads(path.read_text("utf8"))
        report["prior_failures"] = old.get("prior_failures", []) + old.get(
            "failures", []
        )
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
        encoding="utf8",
    )
    if report["failures"]:
        raise SystemExit(1)
