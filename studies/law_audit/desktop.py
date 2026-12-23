"""Exercise the actual UI and include page rendering in observed latency."""

from dynamics import *
from rinko.server import server
from playwright.sync_api import sync_playwright
import shutil
from tempfile import TemporaryDirectory
from threading import Thread

PROMPT = "只用末两行联合外推200步。检查奇点和压力测试，比较单步和自由递推，寻找共享中间变量与连续方程，对比改造前后的长期预测。"


def run(browser, system, idx):
    f, h, x, _, _, d = SYSTEMS[system]
    data = solve(f, x, h, N + H)[:, : d or len(x)]
    t = np.arange(N) * h
    msg = (
        "t,"
        + ",".join("abcd"[: data.shape[1]])
        + "\n"
        + "\n".join(
            ",".join(map(str, row)) for row in np.column_stack([t, data[:N]]).tolist()
        )
    )
    result = dict(
        system=system,
        repeat=idx,
        prompt=PROMPT,
        turns=[],
        errors=[],
        browser=browser.version,
    )
    with (
        TemporaryDirectory() as tmp,
        server(0, science_library_path=Path(tmp) / "lab.json", planner="off") as http,
    ):
        Thread(target=http.serve_forever, daemon=True).start()
        page = browser.new_page()
        try:
            page.set_default_timeout(15000)
            page.on("pageerror", lambda e: result["errors"].append(str(e)))
            page.goto(f"http://127.0.0.1:{http.server_port}/")
            for text in [msg, PROMPT]:
                box = page.get_by_role("textbox")
                box.fill(text)
                start = clock()
                with page.expect_response("**/api/cognition") as event:
                    box.press("Enter")
                res = event.value
                assert res.ok, res.text()
                r = res.json()
                page.get_by_role("log").get_by_text(
                    r["answer"], exact=True
                ).last.wait_for()
                elapsed = ms(start)
                result["turns"].append(
                    dict(wall_ms=elapsed, metrics=r["metrics"], answer=r["answer"])
                )
            ev = r["evidence"]
            result["total_ms"] = sum(q["wall_ms"] for q in result["turns"])
            for key in ["forecast", "alternative", "repair_projection"]:
                if key in ev:
                    p = ev[key]["rows"]
                    result[key] = score(p, data[N:], data[:N].std(0))
            result["checks"] = ev.get("checks")
            result["continuous"] = ev.get("continuous")
        except Exception:
            result["exception"] = traceback.format_exc()
        finally:
            page.close()
            http.shutdown()
    return result


if __name__ == "__main__":
    with (
        (Path(sys.argv[1]) / "desktop.jsonl").open("x") as out,
        sync_playwright() as pw,
    ):
        browser = pw.chromium.launch(
            executable_path=shutil.which("chromium") or shutil.which("google-chrome")
        )
        for i in range(2):
            for s in [
                "Lorenz63",
                "Van_der_Pol",
                "Kepler",
                "Thomas",
                "Coupled_angles",
                "Hidden_Duffing",
            ]:
                r = run(browser, s, i)
                print(
                    s,
                    i,
                    r.get("total_ms"),
                    r.get("alternative"),
                    r.get("exception", "")[-120:],
                    flush=True,
                )
                out.write(
                    json.dumps(r, ensure_ascii=False, default=native, allow_nan=False)
                    + "\n"
                )
                out.flush()
        browser.close()
