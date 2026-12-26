"""External evaluator. No target labels, case names, or scoring in the worker protocol."""

from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from subprocess import Popen, PIPE, run
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile

import numpy as np

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
ARCHIVE = "2bab38361f2d2da6b156f3f0637e4a645684c9d2"
ARMS = ("archive", "no_evolution", "no_history", "default")
SEEDS = (902341, 243991, 178063)
BUDGET = 5
MODE = sys.argv[1] if len(sys.argv) > 1 else "repeat"
if MODE not in {"repeat", "fresh", "review", "final", "precision", "confirm"}:
    MODE = "repeat"
if MODE == "confirm":
    SEEDS = (120737, 550007, 987323)
if MODE in ("final", "precision"):
    SEEDS = (800393, 325033, 920371)
if MODE in ("fresh", "review"):
    SEEDS = (614213, 651211, 418059)


def encode(v):
    return json.dumps(
        v,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        default=lambda v: v.tolist(),
    )


def digest(v):
    return sha256(encode(v).encode()).hexdigest()


def cases(seed):
    """One independently generated source, plus unrelated and related target tasks."""
    r = np.random.default_rng(seed)

    def sample(n, d=3, w=1.6):
        return r.uniform(-w, w, (n, d))

    aa, bb = r.uniform(0.66, 1.29, 2)

    def response(x):
        a, b, c = x.T
        z = np.sin(a - b)
        return np.c_[aa * z + 0.3 * c - 0.14 * a * b, bb * z + 0.27 * b + 0.21 * a * b]

    source = sample(132)
    yield "source", source, response(source), None, None, None

    def issue(tag, func, d=3, broad=3.0, noise=0, alias=False):
        train = sample(104, d)
        clean = sample(128, d)
        challenge = sample(128, d, broad)
        if alias:
            for x in (train, clean):
                x[:, 2] = 0.52 * x[:, 0] - 0.87 * x[:, 1]
        y = func(train) + r.normal(0, noise, (len(train), 2))
        return tag, train, y, clean, challenge, func

    # The intercept and these slopes are recoverable in physical coordinates.
    ratio = (1.4, -1.25, 4 / 3)[SEEDS.index(seed)]

    def fixed(x):
        a, b = x.T
        return np.c_[aa * a + 0.171 * b + 0.073, ratio * aa * a - 0.373 * b - 0.257]

    def near(x):
        a, b = x.T
        return np.c_[
            aa * a + 0.171 * b + 0.073, (ratio + 0.0013) * aa * a - 0.373 * b - 0.257
        ]

    yield issue("noninteger", fixed, 2)
    yield issue("pseudo_ratio", near, 2)

    def weak(x):
        a, b = x.T
        return np.c_[0.31 * a - 0.29 * b + 0.00043 * b * b, 0.66 * a + 0.21 * b]

    yield issue("weak", weak, 2, broad=97.0)
    w = r.uniform(0.14, 0.98, (10, 2)) * r.choice([-1, 1], (10, 2))

    def dense(x):
        a, b, c = x.T
        return (
            np.c_[np.ones(len(a)), a, b, c, a * a, b * b, c * c, a * b, b * c, a * c]
            @ w
        )

    yield issue("dense", dense)

    def permutation(x):
        c, b, a = x.T
        z = np.sin(a - b)
        return np.c_[0.89 * z - 0.41 * b + 0.2 * a * b, -0.96 * z + aa * c]

    yield issue("permutation", permutation)
    yield issue(
        "alias",
        lambda x: np.c_[x[:, 0] + 0.46 * x[:, 1], x[:, 2] + 0.36 * x[:, 0]],
        alias=True,
    )

    def reuse(x):
        a, b, c = x.T
        z = np.sin(a - b)
        return np.c_[bb * z + 0.14 * a * b + 0.5 * a, -aa * z + 0.54 * b]

    yield issue("reuse", reuse)

    def unrelated(x):
        a, b, c = x.T
        return np.c_[0.41 * a + 0.34 * np.cos(c + b), 0.58 * b - 0.23 * np.tanh(c * a)]

    yield issue("decoy", unrelated, noise=0.036)

    def composition(x):
        a, b, c = x.T
        return np.c_[0.57 * np.cos(a * b) + 0.3 * c, aa * np.sin(a * b) - 0.18 * b]

    yield issue("new_composition", composition)


def send(obj):
    print(encode(obj), flush=True)


def worker(root, arm):
    sys.path.insert(0, root)
    from rinko import kernel, math_graph, math_options, residual_basis

    assert Path(kernel.__file__).resolve().parent == Path(root) / "rinko"
    send(dict(python=sys.version.split()[0], numpy=np.__version__))
    context = (
        math_options.switches(evolution=False)
        if arm == "no_evolution"
        else nullcontext()
    )
    with context:
        memory = []
        m = None
        for line in sys.stdin:
            op, row = json.loads(line)
            start = perf_counter()
            cpu = process_time()
            try:
                if op == "predict":
                    if m is None:
                        raise ValueError("no frozen executor")
                    q = np.asarray(row)
                    pred = math_graph.evaluate(m["graph"], q)
                    replay = residual_basis.predict(m, q)
                    out = dict(
                        rows=pred.tolist(), replay_max=float(np.max(abs(replay - pred)))
                    )
                else:
                    x, y = map(np.asarray, row)
                    source = op == "source"
                    if source:
                        memory = []
                    incoming = memory if arm != "no_history" else []
                    policy = dict(
                        scope="response:2" if source else "clock:2",
                        imports=incoming,
                        history=[],
                    )
                    m = kernel.construct(x, y, {"budget": BUDGET}, policy)
                    if source:
                        memory = [
                            dict(
                                scope="response:2",
                                method="residual",
                                lost=False,
                                token=digest(m["recipe"])[:12],
                                recipe=m["recipe"],
                            )
                        ]
                    out = {
                        key: m[key]
                        for key in (
                            "recipe",
                            "bindings",
                            "physical_readout",
                            "generated",
                            "parameters",
                            "transfer",
                            "verification",
                            "evolution",
                            "prior_reused",
                        )
                        if key in m
                    }
                    out.update(
                        model_id=digest(m),
                        storage_bytes=len(encode(m).encode()),
                        imports=len(incoming),
                    )
            except Exception as exc:
                out = dict(failure=f"{type(exc).__name__}: {exc}")
            out.update(wall=perf_counter() - start, cpu=process_time() - cpu)
            send(out)


def check_ratio(bindings, truth):
    # Physical rows are [intercept, x0, x1, ...]. Compare the declared relation,
    # not the numerical proximity of unconstrained fitted coefficients.
    for link in bindings:
        if link["dependent"] == [1, 1] and link["base"] == [1, 0]:
            return (
                "correct" if np.isclose(link["ratio"], truth, rtol=1e-10) else "false"
            )
        if link["dependent"] == [1, 0] and link["base"] == [1, 1]:
            return (
                "correct"
                if np.isclose(link["ratio"], 1 / truth, rtol=1e-10)
                else "false"
            )
    return "none"


def evaluate(request, seed):
    rows = {}
    for name, x, y, clean, challenge, func in cases(seed):
        source = name == "source"
        fit = request("source" if source else "fit", [x, y])
        record = rows[name] = dict(data=digest([x, y]), fit=fit)
        if source or "failure" in fit:
            continue
        query = np.vstack([clean, challenge])
        result = request("predict", query)
        p = result.pop("rows", None)
        record["inference"] = result
        if p is None:
            continue
        truth = func(query)
        record["test"] = digest([query, truth])
        scale = y.std(0)
        err = (np.asarray(p) - truth) / scale
        record["id"], record["shift"] = [
            float(np.sqrt(np.mean(z * z))) for z in np.split(err, 2)
        ]
        if name in ("noninteger", "pseudo_ratio"):
            ratio = func(np.eye(2)[:1]) - func(np.zeros((1, 2)))
            record["ratio"] = float(ratio[0, 1] / ratio[0, 0])
            record["declared"] = check_ratio(fit.get("bindings", []), record["ratio"])
        if name == "weak":
            ablated = truth[:, 0] - 0.00043 * query[:, 1] ** 2
            record["drop_reference"] = float(
                np.sqrt(np.mean((truth[len(clean) :, 0] - ablated[len(clean) :]) ** 2))
                / scale[0]
                / np.sqrt(2)
            )
    return rows


def experiment(root, arm, tmp):
    start = perf_counter()
    with Popen(
        [sys.executable, "-B", "-I", str(FILE), "--worker", str(root), arm],
        cwd=tmp,
        stdin=PIPE,
        stdout=PIPE,
        text=True,
        encoding="ascii",
    ) as proc:

        def request(op, inputs):
            proc.stdin.write(encode([op, inputs]) + "\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        info = json.loads(proc.stdout.readline())
        info["startup"] = perf_counter() - start
        trials = {}
        try:
            for seed in SEEDS:
                trials[seed] = evaluate(request, seed)
        finally:
            proc.stdin.close()
            proc.wait(timeout=20)
    return dict(environment=info, elapsed=perf_counter() - start, trials=trials)


def aggregate(data):
    rows = [
        r
        for cases in data["trials"].values()
        for k, r in cases.items()
        if k != "source"
    ]
    all_rows = [r for cases in data["trials"].values() for r in cases.values()]
    measured = [
        z for row in all_rows for z in (row["fit"], row.get("inference", {})) if z
    ]
    return dict(
        targets=len(rows),
        failures=sum("shift" not in row for row in rows),
        clock=sum(z["wall"] for z in measured),
        cpu=sum(z["cpu"] for z in measured),
        source_seconds=sum(c["source"]["fit"]["wall"] for c in data["trials"].values()),
        source_failures=sum(
            "failure" in c["source"]["fit"] for c in data["trials"].values()
        ),
        used=sum(bool(r["fit"].get("transfer", {}).get("used")) for r in rows),
        true_links=sum(
            c["noninteger"].get("declared") == "correct"
            for c in data["trials"].values()
        ),
        false_links=sum(
            c["pseudo_ratio"].get("declared") == "false"
            for c in data["trials"].values()
        ),
        mean_id=float(np.mean([min(10, r.get("id", 10)) for r in rows])),
        mean_shift=float(np.mean([min(10, r.get("shift", 10)) for r in rows])),
    )


def compare(a, b):
    buckets = {"win": [], "loss": [], "tie": [], "failure": []}
    for seed, cases in a["trials"].items():
        for name, row in cases.items():
            if name == "source":
                continue
            base = b["trials"][seed][name]
            assert row["data"] == base["data"]
            if "shift" not in row or "shift" not in base:
                key = "failure"
            else:
                assert row["test"] == base["test"]
                x, y = row["shift"], base["shift"]
                key = (
                    "win"
                    if x < y * 0.99 - 1e-9
                    else "loss"
                    if x > y * 1.01 + 1e-9
                    else "tie"
                )
            buckets[key].append([seed, name])
    return buckets


def main():
    out = dict(
        reference=ARCHIVE,
        code=sha256(FILE.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        seeds=SEEDS,
        budget=BUDGET,
        scope="One source recipe per seed. Each target is independent. Test inputs sent only after fitting. Shift NRMSE by training channel std, cap 10 for aggregate and failed trials. Win/loss tolerance 1% plus 1e-9. Timings include source in each arm.",
        arms={},
    )
    with TemporaryDirectory() as tmp:
        archive = Path(tmp) / "archive.zip"
        run(
            ["git", "archive", "--format=zip", "-o", str(archive), ARCHIVE, "rinko"],
            check=True,
            cwd=ROOT,
        )
        frozen = Path(tmp) / "ref"
        with ZipFile(archive) as z:
            z.extractall(frozen)
        for arm in ARMS:
            data = out["arms"][arm] = experiment(
                frozen if arm == "archive" else ROOT, arm, tmp
            )
            data["summary"] = aggregate(data)
            print(arm, data["summary"], flush=True)
    out["paired"] = {
        k: compare(out["arms"]["default"], out["arms"][k]) for k in ARMS[:-1]
    }
    for k, v in out["paired"].items():
        print(k, {a: len(b) for a, b in v.items()}, flush=True)
    FILE.with_name("evolution_" + MODE + ".json").write_text(
        json.dumps(out, ensure_ascii=False, allow_nan=False, indent=1) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
    else:
        main()
