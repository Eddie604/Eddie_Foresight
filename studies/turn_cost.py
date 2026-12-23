"""Warm and cold costs, in processes isolated from the browser and user notebooks."""

import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time
from tempfile import TemporaryDirectory


def worker():
    start = perf_counter()
    from rinko.cognition import ResearchDesk
    from studies.table_challenge import trajectory

    try:
        import psutil

        proc = psutil.Process()
    except ImportError:
        proc = None
    startup = perf_counter() - start
    with TemporaryDirectory() as temp:
        desk = ResearchDesk(Path(temp) / "d.json", planner="off")
        sample = trajectory(61)
        results = []
        for i in range(4):
            prev = []
            for kind, msg in [
                ("fit", sample),
                ("roll", "沿用已有式子从末两行外推二十步"),
                (
                    "research",
                    "沿用原式往后算二十步，检查奇异性，建立共享变量和连续模型，比较改造前后长期表现",
                ),
            ]:
                cpu = process_time()
                clk = perf_counter()
                r = desk.ask(msg, prev)
                end = perf_counter()
                assert (
                    r["metrics"].get("predicted") == 20
                    if kind != "fit"
                    else r["metrics"]["rows"] == 61
                )
                results.append(
                    dict(
                        index=i,
                        kind=kind,
                        wall_ms=round((end - clk) * 1000, 3),
                        cpu_ms=round((process_time() - cpu) * 1000, 3),
                        rss_bytes=proc.memory_info().rss if proc else None,
                        metrics=r["metrics"],
                    )
                )
                prev = [
                    dict(
                        role="assistant",
                        text=r["answer"][:1600],
                        research_id=r["research_id"],
                    )
                ]
        return dict(
            import_ms=round(startup * 1000, 3),
            requests=results,
            notebook_bytes=desk.notebook.path.stat().st_size,
        )


def run():
    import statistics as st

    records = [
        json.loads(
            subprocess.check_output(
                [sys.executable, "-B", "-m", "studies.turn_cost", "worker"],
                env=dict(os.environ, RINKO_LOCAL_MODEL="off", PYTHONIOENCODING="utf-8"),
            )
        )
        for _ in range(3)
    ]
    summary = {}
    for cold in (True, False):
        for kind in ("fit", "roll", "research"):
            rs = [
                r
                for proc in records
                for r in proc["requests"]
                if r["kind"] == kind and (r["index"] == 0) == cold
            ]
            phases = {k for r in rs for k in r["metrics"].get("phases_ms", {})}
            summary[kind + ("_first" if cold else "_warm")] = dict(
                wall_ms=st.median(r["wall_ms"] for r in rs),
                cpu_ms=st.median(r["cpu_ms"] for r in rs),
                phases_ms={
                    k: st.median(r["metrics"]["phases_ms"].get(k, 0) for r in rs)
                    for k in sorted(phases)
                },
            )
    return dict(
        protocol="3 new processes x 4 repetitions; first and warm medians per request type. Planner off. Imports recorded separately.",
        summary=summary,
        records=records,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        print(json.dumps(worker(), allow_nan=False))
    else:
        data = run()
        out = (
            Path(sys.argv[1])
            if len(sys.argv) > 1
            else Path(__file__).with_suffix(".json")
        )
        out.write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf8",
        )
        print(data["summary"])
