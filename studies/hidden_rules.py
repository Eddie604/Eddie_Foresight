"""One-shot function challenge. No evaluator state or target values enter solver stdin."""

import os
import sys
import time
import hashlib
import json
import subprocess
import threading
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve()
PROTOCOL = HERE.with_name("hidden_rules_protocol.json")
POLICIES = ("adaptive", "fixed", "always", "base")
BANDS = ("inside", "probe_region", "beyond")
NAMES = (
    "compression",
    "phase",
    "transport",
    "geometry",
    "switch",
    "affine",
    "twin_plus",
    "twin_minus",
)
# Run the learner in a separate interpreter. Its entrypoint never imports this file.
WORKER = r"""
import sys,json,contextlib,time
import numpy as np
OUT=sys.stdout
with contextlib.redirect_stdout(sys.stderr):
    from rinko.induction import evolve,predict
def send(data):
    print(json.dumps(data,ensure_ascii=True,allow_nan=False,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v)),flush=True,file=OUT)
def read():
    return json.loads(input())
def probe(a,b):
    send({"probe":[float(a),float(b)]})
    y=read()
    if isinstance(y,dict):raise ValueError(y.get("error","probe failed"))
    return np.asarray(y,dtype=float)
while True:
    try:req=read()
    except EOFError:break
    try:
        t=time.perf_counter()
        with contextlib.redirect_stdout(sys.stderr):
            m=evolve(np.array(req['x']),np.array(req['y']),oracle=probe,epsilon=req['epsilon'],
                     bounds=[[-1.7,1.7],[-1.7,1.7]],budget=384,memory=[],policy=req['policy'])
        send({'fitted':True,'cost':m['cost'],'decision':m['decision'],'rule':m['rule'],'fit_ms':1000*(time.perf_counter()-t)})
        data=read()
        if data is None:continue
        t=time.perf_counter()
        with contextlib.redirect_stdout(sys.stderr):
            z=predict(m,np.array(data))
        send({'prediction':np.asarray(z,float).tolist(),'predict_ms':1000*(time.perf_counter()-t)})
    except Exception as e:send({'error':type(e).__name__+' '+str(e)[:320]})
"""


def fingerprint(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def challenge(name, seed, epsilon):
    # The two intervention worlds agree on the entire admissible probe box.
    idx = NAMES.index(name) if not name.startswith("twin") else 6
    seeds = np.random.SeedSequence([idx, seed]).spawn(4)
    params, support, noise, testing = [np.random.default_rng(k) for k in seeds]
    k, r = params.uniform(0.68, 1.23, 2)

    def law(x):
        a, b = x.T
        if name == "compression":
            u = (a - r * b) / (1 + k * (a + b) ** 2)
            return np.column_stack((0.32 * a + u, 0.7 * b - 0.83 * u))
        if name == "phase":
            u = np.cos(k * a * b + r * b * b)
            return np.column_stack((0.3 * a + u, 0.2 - a * u))
        if name == "transport":
            u = np.tanh(k * (a - b) + r * a * b)
            return np.column_stack((a + 0.6 * u, b - 0.5 * u))
        if name == "geometry":
            u = np.sqrt(0.15 + (a - r) ** 2 + (b + k) ** 2)
            return np.column_stack(((a - r) / u, (b + k) / u))
        if name == "switch":
            u = np.maximum(a + k * b - r / 2, 0.0)
            return np.column_stack((0.4 * b - u, a + u**2))
        if name == "affine":
            return np.column_stack((k * a + 0.1, r * b - 0.2))
        s = 1.0 if name == "twin_plus" else -1.0
        u = s * 4 * np.maximum(np.max(abs(x), 1) - 1.7, 0.0)
        return np.column_stack((k * a + u, r * b - u))

    x = support.uniform(-1, 1, (72, 2))
    perturb = noise.uniform(-epsilon, epsilon, (72 + 56, 2))
    y = law(x) + perturb[:72]

    def shell(lo, hi):
        u = testing.uniform(-lo, lo, (96, 2))
        u[np.arange(len(u)), testing.integers(2, size=len(u))] = testing.uniform(
            lo, hi, len(u)
        ) * testing.choice([-1.0, 1.0], len(u))
        return u

    z = np.vstack(
        [testing.uniform(-1, 1, (96, 2)), shell(1.02, 1.66), shell(1.76, 2.2)]
    )

    # Never provide the response for an exact audit point to an adaptive learner.
    def answer(point, i):
        if (
            i >= 56
            or point.shape != (2,)
            or not np.isfinite(point).all()
            or np.any(abs(point) > 1.7)
        ):
            raise ValueError("invalid or excessive oracle query")
        if np.any(np.all(point == z, axis=1)):
            raise ValueError("audit point overlap")
        return law(point[None])[0] + perturb[72 + i]

    return x, y, z, law(z), answer


def krr(x, y, z):
    """Choose kernel width and ridge using only observed labels, with an unpenalized intercept."""

    def dist(a, b):
        return np.maximum(
            (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T, 0.0
        )

    ds = dist(x, x)
    best = None
    for width in (0.22, 0.55, 1.2, 2.8):
        lam, v = np.linalg.eigh(np.exp(-0.5 * ds / width**2))
        for noise in (1.0e-7, 1.0e-4, 0.01, 0.1):
            inv = (v / (np.maximum(lam, 0) + noise)) @ v.T
            w = inv.sum(1)
            a = inv - np.outer(w, w) / w.sum()
            coeff = a @ y
            score = float(np.mean((coeff / a.diagonal()[:, None]) ** 2))
            if best is None or score < best[0]:
                best = score, width, noise, coeff, w @ y / w.sum()
    loo, width, ridge, coeff, offset = best
    return np.exp(-0.5 * dist(z, x) / width**2) @ coeff + offset, dict(
        loo_mse=loo, width=width, ridge=ridge
    )


def measure(pred, truth):
    if (
        pred.shape != truth.shape
        or not np.isfinite(pred).all()
        or np.max(abs(pred)) > 1e100
    ):
        raise ValueError("invalid, missing or divergent prediction")
    metrics = {}
    for j, band in enumerate(BANDS):
        s = slice(96 * j, 96 * (j + 1))
        e = pred[s] - truth[s]
        scale = np.maximum(truth[s].std(0), 1e-9)
        gap = np.linalg.norm(e / scale, axis=1)
        metrics[band] = dict(
            nrmse=float(np.sqrt(np.mean((e / scale) ** 2))),
            rmse=np.sqrt(np.mean(e * e, axis=0)).tolist(),
            worst_index=96 * j + int(np.argmax(gap)),
            worst_norm=float(gap.max()),
        )
    return metrics


def fit(proc, x, y, z, truth, oracle, eps, policy):
    notes = dict(probes=[])
    queries = []

    def send(obj):
        proc.stdin.write(json.dumps(obj, allow_nan=False, ensure_ascii=True) + "\n")
        proc.stdin.flush()

    def read():
        msg = proc.stdout.readline()
        if not msg:
            raise TimeoutError("worker exited or exceeded wall budget")
        return json.loads(msg)

    try:
        send(dict(x=x.tolist(), y=y.tolist(), epsilon=eps, policy=policy))
        failure = None
        while True:
            msg = read()
            if "probe" not in msg:
                break
            pt = np.asarray(msg["probe"])
            try:
                obs = oracle(pt, len(queries))
                queries.append((pt, obs))
                notes["probes"].append(pt.tolist())
                send(obs.tolist())
            except ValueError as exc:
                failure = str(exc)
                send(dict(error=failure))
        notes.update(msg)
        if not msg.get("fitted"):
            return notes, queries
        if failure:
            notes["error"] = failure
            send(None)
            return notes, queries
        # Only test coordinates cross this boundary after commit. Probing stops here.
        send(z.tolist())
        out = read()
        if "probe" in out:
            raise RuntimeError("post-commit oracle call")
        if "error" in out:
            notes.update(out)
            return notes, queries
        notes["predict_ms"] = out["predict_ms"]
        pred = np.array(out["prediction"])
        notes["metrics"] = measure(pred, truth)
        notes["fail_examples"] = []
        for result in notes["metrics"].values():
            i = result["worst_index"]
            notes["fail_examples"].append(
                dict(x=z[i].tolist(), pred=pred[i].tolist(), truth=truth[i].tolist())
            )
        notes["digest"] = hashlib.sha256(pred.astype("<f8").tobytes()).hexdigest()
    except (
        ValueError,
        KeyError,
        TypeError,
        TimeoutError,
        BrokenPipeError,
        RuntimeError,
    ) as exc:
        notes["error"] = str(exc)
        if isinstance(exc, RuntimeError):
            proc.kill()
    return notes, queries


def baseline(x, y, z, truth):
    t = time.perf_counter()
    p, config = krr(x, y, z)
    return dict(
        n=len(y),
        config=config,
        ms=(time.perf_counter() - t) * 1000,
        metrics=measure(p, truth),
    )


def aggregate(records):
    methods = (*POLICIES, "rbf", "rbf_matched")
    output = {}
    for label, group in [
        ("all", records),
        ("nonlinear", [r for r in records if r["name"] in NAMES[:5]]),
        ("noisy", [r for r in records if r["epsilon"] > 0]),
        ("null", [r for r in records if r["name"] == "affine"]),
        ("twins", [r for r in records if r["name"].startswith("twin")]),
    ]:
        table = {}
        for arm in methods:
            entries = [r["arms"][arm] for r in group]
            table[arm] = dict(
                n=len(entries),
                completed=sum("metrics" in row for row in entries),
                calls=sum(len(row.get("probes", [])) for row in entries),
                by_band={
                    band: float(
                        np.mean(
                            [
                                min(
                                    10.0,
                                    row.get("metrics", {})
                                    .get(band, {})
                                    .get("nrmse", 10.0),
                                )
                                for row in entries
                            ]
                        )
                    )
                    for band in BANDS
                },
            )
        output[label] = table
    return output


def run(cfg):
    start = time.perf_counter()
    entries = []
    p = subprocess.Popen(
        [sys.executable, "-B", "-c", WORKER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        cwd=HERE.parent.parent,
        text=True,
        encoding="utf8",
        env={**os.environ, "PYTHONIOENCODING": "utf8"},
    )
    stop = threading.Timer(26, p.kill)
    stop.start()
    try:
        for name in NAMES:
            for eps in cfg["epsilon"]:
                x, y, z, truth, oracle = challenge(name, cfg["seed"], eps)
                arms = {"rbf": baseline(x, y, z, truth)}
                for policy in POLICIES:
                    if p.poll() is not None:
                        arms[policy] = dict(error="wall limit or crashed solver")
                        continue
                    row, queries = fit(p, x, y, z, truth, oracle, eps, policy)
                    arms[policy] = row
                    if policy == "adaptive" and queries:
                        xx, yy = zip(*queries)
                        arms["rbf_matched"] = baseline(
                            np.vstack([x, *xx]), np.vstack([y, *yy]), z, truth
                        )
                arms.setdefault("rbf_matched", arms["rbf"])
                entries.append(dict(name=name, epsilon=eps, arms=arms))
    finally:
        stop.cancel()
        try:
            p.stdin.close()
        except BrokenPipeError:
            pass
        if p.poll() is None:
            try:
                p.wait(timeout=1)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        p.stdout.close()
    questions = []
    for eps in cfg["epsilon"]:
        a, b = [
            r["arms"]["adaptive"]
            for r in entries
            if r["name"].startswith("twin") and r["epsilon"] == eps
        ]
        questions.append(
            dict(
                epsilon=eps,
                same_probes=a.get("probes") == b.get("probes"),
                identical_predictions=bool(
                    a.get("digest") and a.get("digest") == b.get("digest")
                ),
            )
        )
    return dict(
        protocol_sha256=fingerprint(PROTOCOL),
        solver_sha256=fingerprint(HERE.parent.parent / "rinko" / "induction.py"),
        seconds=time.perf_counter() - start,
        summary=aggregate(entries),
        negative_control=questions,
        cases=entries,
    )


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Use python -B -m studies.hidden_rules")
    cfg = json.loads(PROTOCOL.read_text(encoding="utf8"))
    if fingerprint(HERE) != cfg["sha256"]:
        raise SystemExit("Frozen script changed")
    result = run(cfg)
    dest = HERE.with_suffix(".json")
    dest.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    print("Elapsed seconds", round(result["seconds"], 3))
    print("Arm    complete / n     calls    inside    probe-region    beyond")
    for key, summary in result["summary"]["all"].items():
        print(
            key,
            summary["completed"],
            "/",
            summary["n"],
            summary["calls"],
            *[round(summary["by_band"][b], 6) for b in BANDS],
        )
    for row in result["cases"]:
        for key, entry in row["arms"].items():
            if entry.get("error"):
                print(row["name"], row["epsilon"], key, entry["error"])
