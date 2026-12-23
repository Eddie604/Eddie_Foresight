"""Replay the observed public trajectory through Chrome; no future labels supplied."""

from contextlib import closing
import argparse
import csv
import json
import math
import operator
import sqlite3
import zlib
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter

import numpy as np
from playwright.sync_api import sync_playwright
from rinko.server import server


HERE = Path(__file__).resolve().parent
DATA = HERE / "public61.csv"
SOURCE = "d5b757bbb9ee4b430da3062e7d03cea9428c5c236ab5b2175128106e5b2dc4b4"
HORIZON = 20
UNARY = {
    "sin": math.sin,
    "cos": math.cos,
    "abs": abs,
    "sqrt": math.sqrt,
    "sq": lambda x: x * x,
    "sqrt_pos": lambda x: math.sqrt(max(0, x)),
}
BINARY = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
}


def fingerprint(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()[:24]


def replay(models, initial, steps, *, observed=None):
    """Independent scalar interpreter for the serialized equations, not rinko.rollout."""
    rows = []
    divisors = []
    a, b = initial

    def value(tree):
        op, *args = tree
        if op == "input":
            return float(features[args[0]])
        if op == "const":
            return float(args[0])
        vs = [value(t) for t in args]
        if op == "div":
            divisors.append(abs(vs[1]))
        return (UNARY[op] if op in UNARY else BINARY[op])(*vs)

    for i, dt in enumerate(steps[1:]):
        if observed is not None:
            a, b = observed[i : i + 2]
        features = list(b) + [(cur - prev) / steps[i] for cur, prev in zip(b, a)]
        try:
            row = []
            for j, p in enumerate(models):
                rhs = p["bias"] + math.fsum(
                    term["weight"] * value(term["expr"]) for term in p["terms"]
                )
                row.append(b[j] + dt * rhs)
            if any(not math.isfinite(v) or abs(v) > 1e12 for v in row):
                break
        except (ArithmeticError, ValueError):
            break
        rows.append(row)
        a, b = b, row
    return rows, min(divisors, default=None)


def audit(first, second, text):
    header, *rows = list(csv.reader(text.splitlines()))
    data = np.asarray(rows, float)
    t, x = data[:, 0], data[:, 1:]
    names = header[1:]
    model = {k: first["models"][k]["program"] for k in names}
    m_id = fingerprint(model)
    programs = list(model.values())
    f = second["forecast"]
    p = second["paired"]
    checks = {}
    checks["exact_model_id"] = (
        m_id
        == first["lineage"]["model"]
        == second["lineage"]["model"]
        == f["model_id"]
        == p["model_id"]
    )
    checks["parent_and_data"] = (
        first["lineage"]["turn"] == second["lineage"]["parent"]
        and first["lineage"]["dataset"] == second["lineage"]["dataset"]
    )
    checks["program_versions"] = all(
        r["version"] == 1 and r["mode"] == "rate" for r in programs
    )
    checks["initial"] = (
        np.array_equal(f["initial"], x[-2:])
        and f["origin"] == t[-1]
        and names == f["columns"]
    )
    expected = t[-1] + np.median(np.diff(t)) * np.arange(1, HORIZON + 1)
    checks["clock"] = len(f["times"]) == HORIZON and np.allclose(
        expected, f["times"], rtol=0, atol=1.0e-10
    )
    steps = [float(t[-1] - t[-2]), *f["intervals"]]
    checks["intervals"] = np.allclose(steps, np.diff(t).mean(), rtol=0, atol=1e-10)
    predicted, den = replay(programs, x[-2:].tolist(), steps)
    checks["first_step"] = np.allclose(f["rows"][0], predicted[0], atol=1.0e-10, rtol=0)
    checks["all_steps"] = len(predicted) == HORIZON and np.allclose(
        f["rows"], predicted, atol=1.0e-8, rtol=1.0e-8
    )
    checks["alternative_version"] = second["alternative"]["model_id"] == fingerprint(
        second["continuous"]
    )
    checks["alternative_initial"] = np.array_equal(
        second["alternative"]["initial"], x[-2:]
    )
    m = p["steps"]
    h = x[-m - 2 :].tolist()
    checks["history_source"] = (
        np.array_equal(p["initial"], h[:2])
        and np.array_equal(p["actual"], h[2:])
        and np.array_equal(p["times"], t[-m:])
    )
    errors = {}
    for label in ("single", "free"):
        test, _ = replay(
            programs,
            h[:2],
            np.diff(t[-m - 2 :]).tolist(),
            observed=h if label == "single" else None,
        )
        checks[label + "_replayed"] = np.allclose(
            p[label]["rows"], test, atol=1.0e-8, rtol=1.0e-8
        )
        err = np.sqrt(np.mean((np.asarray(test) - x[-m:]) ** 2, axis=0))
        checks[label + "_errors"] = np.allclose(
            err, [p[label]["rmse"][k] for k in names]
        )
        errors[label] = dict(zip(names, err.tolist()))
    trials = []
    for row in second["stress"]["tests"]:
        d = row["diagnostics"]
        test, minimum = replay(
            programs, row["initial"], [d["min_interval"]] * (HORIZON + 1)
        )
        ok = (
            len(test) == d["completed"]
            and (len(test) == HORIZON) == (row["status"] == "complete")
            and (minimum is not None and minimum <= 1.0e-9) == d["near_singular"]
            and (
                (not test and row["last"] is None)
                or (test and np.allclose(test[-1], row["last"], atol=1e-7, rtol=1e-7))
            )
        )
        trials.append(
            dict(
                name=row["name"],
                steps=len(test),
                minimum_divisor=minimum,
                verified=bool(ok),
            )
        )
    checks["stress_replayed"] = bool(trials) and all(a["verified"] for a in trials)
    checks["tasks_completed"] = all(second["checks"].values())
    return dict(
        checks={k: bool(v) for k, v in checks.items()},
        model_id=m_id,
        first_step=predicted[0],
        minimum_divisor=den,
        same_formula_history_rmse=errors,
        stress=trials,
        future_rmse=None,
        note="未提供未来真实观测。历史同式核验与前缀重拟合比较均不代表未来误差。",
    )


def run(*, bare=False):
    table = DATA.read_bytes()
    digest = sha256(table.replace(b"\r\n", b"\n")).hexdigest()
    if digest != SOURCE:
        raise ValueError("public trajectory changed")
    text = table.decode("utf-8-sig").strip()
    record = dict(source_sha256=digest, turns=[])
    with (
        TemporaryDirectory() as tmp,
        sync_playwright() as pw,
        server(0, science_library_path=Path(tmp) / "lab.json", planner="auto") as http,
    ):
        Thread(target=http.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(channel="chrome", headless=True)
        try:
            page = browser.new_page()
            page.set_default_timeout(115000)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"http://127.0.0.1:{http.server_port}/")

            def send(message):
                box = page.get_by_role("textbox")
                box.fill(message)
                start = perf_counter()
                with page.expect_response("**/api/cognition") as event:
                    box.press("Enter")
                res = event.value
                assert res.ok, res.text()
                raw = res.request.post_data_json
                assert raw["message"] == message
                reply = res.json()
                record["turns"].append(
                    dict(
                        request=message,
                        transport=raw,
                        reply=reply,
                        browser_ms=round((perf_counter() - start) * 1000, 2),
                    )
                )
                page.get_by_role("log").get_by_text(
                    reply["answer"], exact=True
                ).last.wait_for()
                print(reply["answer"][:360], flush=True)
                return reply["evidence"]

            first = send(
                text
                if bare
                else "请从这组无标签观测出发，为每个状态建立运动方程。\n" + text
            )
            second = send(
                f"请直接调用刚才的原式，只从末两行出发，联合递推 {HORIZON} 步并逐步列出结果。检查数值奇异性，对原式做压力测试，比较同一公式的单步和自由递推。寻找共同作用，创造中间变量，推导连续方程，比较改造前后长期预测表现。请保存完整研究过程。"
            )
            page.locator("summary").filter(has_text="预测表").last.click()
            count = (
                page.get_by_role("table", name="联合递推结果")
                .last.locator("tbody tr")
                .count()
            )
            record["browser"] = dict(
                version=browser.version, rendered_rows=count, errors=errors
            )
            (database,) = Path(tmp).glob("*.research.local.sqlite3")
            with closing(
                sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
            ) as db:
                for turn in record["turns"]:
                    payload = db.execute(
                        "select payload from turns where id=?",
                        (turn["reply"]["research_id"],),
                    ).fetchone()[0]
                    stored = json.loads(zlib.decompress(payload))
                    turn["saved"] = (
                        stored["reply"]["evidence"]["lineage"]
                        == turn["reply"]["evidence"]["lineage"]
                    )
        finally:
            browser.close()
            http.shutdown()
    verification = audit(first, second, text)
    verification["checks"]["browser"] = count == HORIZON and not errors
    verification["checks"]["saved"] = all(r["saved"] for r in record["turns"])
    verification["checks"]["context"] = (
        record["turns"][1]["transport"]["history"][-1]["research_id"]
        == record["turns"][0]["reply"]["research_id"]
    )
    record["audit"] = verification
    f = second["forecast"]
    alt = second["alternative"]["rows"]
    stem = "public61_bare" if bare else "public61"
    with (HERE / (stem + "_predictions.csv")).open(
        "w", newline="", encoding="utf8"
    ) as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ["step", "t", *f["columns"], *("modified_" + k for k in f["columns"])]
        )
        for i, (when, row) in enumerate(zip(f["times"], f["rows"])):
            writer.writerow(
                [i + 1, when, *row, *(alt[i] if i < len(alt) else [""] * len(row))]
            )
    (HERE / ("public61_bare.json" if bare else "public61_replay.json")).write_text(
        json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
    print(verification)
    if not all(verification["checks"].values()):
        raise AssertionError("independent checks failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bare",
        action="store_true",
        help="Run only the CSV-only case, keeping the earlier phrased replay.",
    )
    if not parser.parse_args().bare:
        run()
    run(bare=True)
