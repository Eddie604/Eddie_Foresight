"""Paired online evaluation through ResearchDesk. Run python -B -m studies.core_transfer.

Ten anonymous observation tables in the same order in each arm. One private
persistent desk per arm, clean conversation per table, restart before querying.
Never send targets, case labels, formulas or external scores to a desk.
"""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
import zipfile

import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
OLD = "4192e5fc5426765952f24be12aa1456e5aefd105"
SEED = 810749
METHODS = ("archive", "disabled", "default")


def cases():
    rng = np.random.default_rng(SEED)
    for i in range(5):
        n, h = [(132, 22), (141, 25), (114, 15), (159, 31), (119, 18)][i]
        dt = [0.08, 0.17, 0.12, 0.22, 0.09][i]
        s = np.arange(n + h)
        p = rng.uniform(-np.pi, np.pi)
        f = rng.uniform(0.23, 0.32)
        a = f * s + p
        b = 0.73 * f * s + 0.13
        if i == 0:
            tag = "modulated"
            pair = [
                (1 + 0.28 * np.cos(b)) * np.sin(a),
                0.85 * np.cos(a - 0.12) + 0.4 * np.cos(b),
            ]
        elif i == 1:
            tag = "pulse"
            pair = [np.exp(1.5 * np.sin(a)), np.tanh(1.9 * np.cos(a + 0.43))]
        elif i == 2:
            tag = "relaxation"
            pair = [
                0.3 + 1.6 * np.exp(-0.019 * s),
                -0.28 + 0.51 * np.exp(-0.041 * s) + 0.6 * np.exp(-0.019 * s),
            ]
        elif i == 3:
            tag = "switch"
            theta = np.where(s < n - 43, a, a + 0.081 * (s - (n - 43)))
            pair = [np.sin(theta) - 0.31 * np.sin(2 * theta + 0.7), np.cos(theta + 0.1)]
        else:
            tag = "independent_time"
            pair = rng.standard_t(5, (2, n + h))
        v = np.column_stack(pair)
        v += rng.normal(0, 0.012, v.shape)
        train = np.round(np.column_stack((s[:n] * dt, v[:n])), 10)
        yield tag, {"train": train.tolist(), "h": h}, v[n:]

        n = 39 + i * 3
        x = np.round(np.linspace(0.48, 4.36, n), 9)
        q = np.array([2.06, 4.7, 0.67, 3.74, 0.29, 4.27, 1.49, 5.03, 0.67])
        m = rng.uniform(0.7, 1.35)
        if i == 0:
            tag = "shifted_inverse"

            def rule(t):
                return 0.31 + m / (t + 0.64)
        elif i == 1:
            tag = "stretched_decay"

            def rule(t):
                return 1.7 * np.exp(-m * t**0.74)
        elif i == 2:
            tag = "log_bowl"

            def rule(t):
                return 0.43 + 0.55 * (np.log(t) - m) ** 2
        elif i == 3:
            tag = "mixed_odd"
            x -= 2.15
            q -= 2.15

            def rule(t):
                return 0.12 + m * t - 0.16 * t**3
        else:
            tag = "independent_table"

            def rule(t):
                return rng.normal(size=t.shape)

        y = rule(x) + rng.normal(0, 0.003, n)
        truth = rule(q)
        truth[-1] = truth[2]
        yield (
            tag,
            {"train": np.round(np.column_stack((x, y)), 10).tolist(), "q": q.tolist()},
            truth[:, None],
        )


def request(desk_cls, db, options, case):
    h = case.get("h")
    table = np.array(case["train"])
    msg = (
        "请研究这些变量随时间的变化规律。\nt,R,S"
        if h
        else "分析静态关系，解释 Yield。\nDose,Yield"
    )
    msg += "\n" + "\n".join(",".join(map(str, r)) for r in table)
    start = perf_counter()
    first = desk_cls(db, **options).ask(msg)
    fitted = perf_counter() - start
    context = [
        dict(
            role="assistant",
            text=first["answer"][:1600],
            research_id=first["research_id"],
        )
    ]
    ask = (
        f"请预测未来 {h} 步，逐行列出预测结果。"
        if h
        else "预测 Dose 分别为"
        + "、".join(f"{x:.9g}" for x in case["q"])
        + " 时的 Yield 值。"
    )
    start = perf_counter()
    turn = desk_cls(db, **options).ask(ask, context)
    e = turn["evidence"]
    out = dict(fit_s=fitted, query_s=perf_counter() - start, kind=turn["kind"])
    if h:
        obj = e["forecast"]
        times = table[-1, 0] + np.arange(1, h + 1) * np.median(np.diff(table[:, 0]))
        out.update(
            method=e.get("horizon", {}).get("selected", obj.get("source")),
            rows=obj["rows"],
            valid_grid=bool(
                obj["columns"] == ["R", "S"]
                and len(obj["times"]) == h
                and np.allclose(obj["times"], times)
            ),
        )
    else:
        obj = e["static_query"]
        rows = obj["rows"]
        out.update(
            method=obj.get("method"),
            rows=[[r["y"]] for r in rows],
            valid_grid=bool(
                len(rows) == len(case["q"])
                and np.allclose([r["x"] for r in rows], case["q"])
            ),
            statuses=[r["status"] for r in rows],
        )
    for label, item in (("fit", first), ("query", turn)):
        record = item.get("evidence", {}).get("research") or {}
        out[label + "_adaptive"] = record.get("adaptive")
        out[label + "_active_id"] = record.get("active_id")
    out["id_matches"] = (
        bool(out["query_active_id"] == obj.get("model_id"))
        if out["query_active_id"] and obj.get("model_id")
        else None
    )
    return out


def send(item):
    print("@out " + json.dumps(item, ensure_ascii=True, allow_nan=False), flush=True)


def worker():
    sys.path.insert(0, sys.argv[2])
    from rinko.cognition import ResearchDesk
    import rinko.cognition as c

    if Path(c.__file__).resolve().parent != Path(sys.argv[2]).resolve() / "rinko":
        raise RuntimeError("incorrect source")
    db = Path(sys.argv[3]) / "knowledge.json"
    options = {"adaptive": False} if sys.argv[4] == "disabled" else {}
    send(dict(python=sys.version.split()[0], numpy=np.__version__))
    for line in sys.stdin:
        start, cpu = perf_counter(), process_time()
        try:
            response = request(ResearchDesk, db, options, json.loads(line))
        except Exception as exc:
            response = dict(failure=f"{type(exc).__name__}: {exc}")
        response.update(
            s=perf_counter() - start,
            cpu_s=process_time() - cpu,
            bytes=sum(p.stat().st_size for p in db.parent.rglob("*") if p.is_file()),
        )
        try:
            send(response)
        except (ValueError, TypeError):
            send(
                dict(
                    failure="non-JSON response",
                    s=perf_counter() - start,
                    cpu_s=process_time() - cpu,
                )
            )


def read(proc):
    for line in proc.stdout:
        if line.startswith("@out "):
            return json.loads(line[5:])
    raise RuntimeError(f"worker terminated {proc.wait()}")


def evaluate(arm, src, db, tests):
    db.mkdir()
    t0 = perf_counter()
    with subprocess.Popen(
        [sys.executable, "-B", "-I", str(HERE), "--worker", str(src), str(db), arm],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf8",
        errors="replace",
        cwd=db,
    ) as child:
        info = read(child)
        info.update(startup_s=perf_counter() - t0, results={})
        for key, train, _ in tests:
            child.stdin.write(json.dumps(train) + "\n")
            child.stdin.flush()
            info["results"][key] = read(child)
        child.stdin.close()
    info["elapsed_s"] = perf_counter() - t0
    return info


def score(row, target, train):
    prediction = np.asarray(row.get("rows", []), float)
    if (
        not row.get("valid_grid")
        or prediction.shape != target.shape
        or not np.isfinite(prediction).all()
    ):
        return dict(
            penalized=10.0,
            failure=row.get("failure", "missing points or incorrect grid"),
        )
    err = prediction - target
    normalized = float(np.sqrt(np.mean((err / train.std(axis=0)) ** 2)))
    return dict(
        rmse=np.sqrt(np.mean(err**2, axis=0)).tolist(),
        nrmse=normalized,
        penalized=min(10.0, normalized),
    )


def summarize(arms, tests):
    for key, train, target in tests:
        y = np.asarray(train["train"])[:, 1:]
        for method in METHODS:
            row = arms[method]["results"][key]
            row["quality"] = score(row, target, y)
            print(
                key,
                method,
                row.get("method"),
                row["quality"].get("failure", ""),
                round(row["quality"]["penalized"], 6),
            )
    for method, info in arms.items():
        summary = info["summary"] = {}
        for category in ("all", "time", "static"):
            names = [
                k
                for k, train, _ in tests
                if category == "all" or (category == "time") == ("h" in train)
            ]
            rows = [info["results"][k] for k in names]
            loss = np.array([r["quality"]["penalized"] for r in rows])
            record = dict(
                n=len(rows),
                failures=sum("failure" in r["quality"] for r in rows),
                mean_capped=float(loss.mean()),
                wall_s=sum(r["s"] for r in rows),
                cpu_s=sum(r["cpu_s"] for r in rows),
            )
            for ref in ("archive", "disabled"):
                delta = loss - np.array(
                    [arms[ref]["results"][k]["quality"]["penalized"] for k in names]
                )
                record[ref] = dict(
                    wins=int(sum(delta < -1.0e-8)),
                    losses=int(sum(delta > 1.0e-8)),
                    ties=int(sum(abs(delta) <= 1.0e-8)),
                )
            summary[category] = record
        print(method, summary["all"])


def main():
    if sys.argv[1:2] == ["--worker"]:
        worker()
        return
    tests = list(cases())
    report = dict(
        seed=SEED,
        archive=OLD,
        protocol=sha256(HERE.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        scope="One path per case. Per-channel scale is training SD. Each missing or misaligned forecast costs 10. NRMSE capped at 10 before macro averaging. Ties within 1e-8. One private persistent desk per arm, clean conversation and restart per query. Wall time is one run in fixed order, startup separately logged. No feedback of future labels. Negative controls included. No cross-task causality inferred from changes between tasks.",
        tasks={
            k: dict(
                digest=sha256(json.dumps(case).encode()).hexdigest(),
                n=len(case["train"]),
                truth=truth.tolist(),
            )
            for k, case, truth in tests
        },
        arms={},
    )
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        archive = base / "old.zip"
        subprocess.run(
            ["git", "archive", "--format=zip", "-o", str(archive), OLD, "rinko"],
            cwd=ROOT,
            check=True,
        )
        with zipfile.ZipFile(archive) as z:
            z.extractall(base / "source")
        for method in METHODS:
            report["arms"][method] = evaluate(
                method,
                base / "source" if method == "archive" else ROOT,
                base / method,
                tests,
            )
    summarize(report["arms"], tests)
    HERE.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
