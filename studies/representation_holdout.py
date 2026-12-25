"""Fixed blind evaluation. Run from the repository with python -B -m studies.representation_holdout.

Only training CSV and follow-up queries enter the child. Ground truth, task
identities and baseline scoring stay in the evaluator. No choice is made on
test RMSE. The original comparison replays the first-turn executable.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

SEED = 17056391
HERE = Path(__file__).resolve()


def unseen():
    rng = np.random.default_rng(SEED)
    for tag, n, h in (
        ("cycle", 107, 17),
        ("fractional", 154, 36),
        ("chirp", 146, 27),
        ("transient", 118, 14),
        ("drift", 96, 23),
        ("noise", 129, 26),
    ):
        s = np.arange(n + h)
        phase = 2 * np.pi * s / (18 if tag == "cycle" else 24.63) + rng.uniform(-2, 2)
        if tag == "chirp":
            phase += 0.00067 * s * s
        z = np.column_stack(
            (
                0.52 * np.sin(phase) + 0.28 * np.sin(3 * phase + 0.71),
                1.7 * np.cos(phase + 0.4) + 0.32 * np.cos(2 * phase),
            )
        )
        if tag == "transient":
            z *= np.exp(-s[:, None] / 42)
        if tag == "drift":
            z = np.column_stack((0.012 * s - 0.6, np.exp(-s / 64)))
        if tag == "noise":
            z = rng.normal(size=z.shape)
        z += rng.normal(0, 0.016, z.shape)
        grid = np.round(0.13 * s, 8)
        data = np.round(np.column_stack((grid, z)), 10)
        yield tag, dict(train=data[:n].tolist(), steps=h), data[n:, 1:]

    x = np.round(np.linspace(0.34, 3.34, 44), 8)
    for tag, rule in [
        ("scale", lambda u: 1.34 * u**-0.748),
        ("quadratic", lambda u: 2.3 - 0.61 * u + 0.17 * u**2),
        ("saturation", lambda u: 4.0 * u / (0.57 + u)),
        ("crossing", lambda u: 1.1 * u - 0.77),
        ("uncorrelated", lambda u: rng.normal(size=u.shape)),
    ]:
        if tag == "crossing":
            x = x - 2
        q = np.array([3.69, 0.83, 1.64, 2.86, 1.64, 0.23, 4.04, 1.29])
        if tag in {"crossing", "uncorrelated"}:
            q -= 2
        y = rule(x) + rng.normal(0, 0.004, len(x))
        train = np.round(np.column_stack((x, y)), 10)
        target = rule(q)
        if tag == "uncorrelated":
            target[4] = target[2]
        yield tag, dict(train=train.tolist(), query=q.tolist()), target[:, None]


def worker(case, folder):
    from rinko.cognition import ResearchDesk
    from rinko import rollout

    data = np.array(case["train"])
    h = case.get("steps")
    prompt = (
        "研究下列观测中各变量的演化规律。\nt,U,V"
        if h
        else "研究静态关系，解释 Flux。\nSize,Flux"
    )
    prompt += "\n" + "\n".join(",".join(map(str, row)) for row in data)
    path = folder / "record.json"
    start = perf_counter()
    answer = ResearchDesk(path).ask(prompt)
    elapsed = perf_counter() - start
    hist = [
        dict(
            role="assistant",
            text=answer["answer"][:1600],
            research_id=answer["research_id"],
        )
    ]
    ask = (
        f"请预测未来 {h} 步，逐行列出预测结果"
        if h
        else "预测 Size 分别为"
        + "、".join(f"{v:.8g}" for v in case["query"])
        + " 时的 Flux 值"
    )
    start = perf_counter()
    reply = ResearchDesk(path).ask(ask, hist)
    out = dict(
        fit_s=elapsed, restart_query_s=perf_counter() - start, kind=reply["kind"]
    )
    ev = reply.get("evidence", {})
    models = answer["evidence"]["models"]
    if h:
        dt = data[-1, 0] - data[-2, 0]
        old = rollout.predict(
            [models[name]["program"] for name in ("U", "V")],
            data[-2:, 1:],
            np.full(h + 1, dt),
        )
        out["original"] = old["rows"]
        selected = ev.get("forecast", {})
        out.update(
            method=ev.get("horizon", {}).get("selected"),
            selected=selected.get("rows", []),
            grid_ok=bool(
                len(selected.get("times", [])) == h
                and np.allclose(
                    selected["times"], data[-1, 0] + dt * np.arange(1, h + 1)
                )
                and selected.get("columns") == ["U", "V"]
            ),
        )
    else:
        query = ev.get("static_query", {})
        rows = query.get("rows", [])
        out.update(
            method=query.get("method"),
            selected=[[r["y"]] for r in rows],
            grid_ok=bool(
                len(rows) == len(case["query"])
                and np.allclose([r["x"] for r in rows], case["query"])
                and [r["extrapolated"] for r in rows]
                == [
                    not data[:, 0].min() <= v <= data[:, 0].max() for v in case["query"]
                ]
            ),
        )
        try:
            out["original"] = [
                [rollout.execute(models["Flux"]["program"], [v])] for v in case["query"]
            ]
        except (ValueError, ArithmeticError, KeyError) as err:
            out.update(original=[], original_failure=str(err))
        if data[:, 0].min() > 0:
            probe = ResearchDesk(path).ask(
                "预测 Size 分别为 -0.5、0、1 时的 Flux 值", hist
            )
            out["domain_probe"] = (
                probe.get("evidence", {}).get("static_query", {}).get("rows", [])
            )
    if not out["grid_ok"]:
        out["failure"] = reply["answer"][:240]
    return out


def baselines(case):
    train = np.asarray(case["train"])
    x = train[:, 1:]
    h = case.get("steps") or len(case["query"])
    out = dict(mean=np.tile(x.mean(0), (h, 1)), persistence=np.tile(x[-1], (h, 1)))
    if case.get("steps"):
        # Choose lag only by past pairwise differences on a common interval.
        cut = len(x) // 2
        lag = min(
            range(2, cut), key=lambda k: np.mean((x[cut:] - x[cut - k : -k]) ** 2)
        )
        out["lag"] = x[-lag:][np.arange(h) % lag]
        M = np.column_stack((np.ones(len(x) - 2), x[1:-1], x[:-2]))
        W = np.linalg.lstsq(M, x[2:], rcond=None)[0]
        seq = list(x[-2:])
        for _ in range(h):
            seq.append(np.r_[1.0, seq[-1], seq[-2]] @ W)
        out["ar2"] = seq[2:]
    else:
        u, v = train.T
        q = np.array(case["query"])
        out["quadratic"] = np.polyval(np.polyfit(u, v, 2), q)[:, None]
        if np.all(train > 0) and np.all(q > 0):
            out["power"] = np.exp(
                np.polyval(np.polyfit(np.log(u), np.log(v), 1), np.log(q))
            )[:, None]
    return out


def score(case, target, pred):
    a = np.asarray(pred, float)
    if a.shape != target.shape or not np.isfinite(a).all():
        return dict(status="incomplete", completed=len(a))
    delta = a - target
    scale = np.array(case["train"])[:, 1:].std(axis=0)
    return dict(
        status="complete",
        rmse=np.sqrt(np.mean(delta**2, axis=0)).tolist(),
        normalized=float(np.sqrt(np.mean((delta / scale) ** 2))),
    )


def main():
    if "--worker" in sys.argv:
        for line in sys.stdin:
            try:
                with TemporaryDirectory() as tmp:
                    response = worker(json.loads(line), Path(tmp))
                    text = json.dumps(response, allow_nan=False)
            except Exception as err:
                text = json.dumps(dict(failure=repr(err)))
            print("@prediction " + text, flush=True)
        return
    report = dict(
        seed=SEED,
        protocol=hashlib.sha256(HERE.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        scope="One path per case. Mean-normalized errors use the training standard deviation per channel. Original is direct first-turn replay. Grid or order failures count as incomplete. Durations exclude interpreter startup. No pooled transfer claim.",
        cases={},
    )
    with subprocess.Popen(
        [sys.executable, "-B", "-m", "studies.representation_holdout", "--worker"],
        cwd=HERE.parents[1],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf8",
    ) as child:
        for key, case, target in unseen():
            child.stdin.write(json.dumps(case) + "\n")
            child.stdin.flush()
            line = next(s for s in child.stdout if s.startswith("@prediction "))
            reply = json.loads(line.split(" ", 1)[1])
            methods = baselines(case)
            methods["original"] = reply.get("original", [])
            methods["selected"] = (
                reply.get("selected", []) if reply.get("grid_ok") else []
            )
            scores = {k: score(case, target, v) for k, v in methods.items()}
            report["cases"][key] = dict(
                size=len(case["train"]),
                test=len(target),
                truth=target.tolist(),
                reply=reply,
                scores=scores,
            )
            print(
                key,
                reply.get("method"),
                reply.get("failure", ""),
                {k: round(v.get("normalized", -1), 6) for k, v in scores.items()},
                flush=True,
            )
        child.stdin.close()
    HERE.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
