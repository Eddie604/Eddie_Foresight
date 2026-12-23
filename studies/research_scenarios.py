"""Frozen end-to-end dialogue challenges; hidden laws are used only by the evaluator.

Run from the repository root with python -B -m studies.research_scenarios.
All turns use ResearchDesk.ask with ordinary text and the displayed transcript.
The temporary persistent store is shared only in the explicit warm-start pair.
"""

import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

from rinko.cognition import ResearchDesk

HERE = Path(__file__)
ABS = 2e-6


def near(a, b):
    return math.isclose(a, b, rel_tol=ABS, abs_tol=ABS)


def number(v):
    return format(v, ".14g")


def wave(x):
    return math.sin(2.7 * x) + 0.4 * math.cos(8.3 * x * x)


class Session:
    def __init__(self, path, row):
        self.desk = ResearchDesk(path)
        self.row = row
        self.history = []

    def send(self, message):
        log = dict(message=message)
        self.row["turns"].append(log)
        answer = self.desk.ask(message, self.history[-16:])
        # Keep what the interface actually received, even on later failure.
        log["reply"] = json.loads(json.dumps(answer, allow_nan=False))
        self.history.extend(
            [
                dict(role="user", text=message),
                dict(role="assistant", text=answer["answer"]),
            ]
        )
        return log["reply"]


def experiment(reply):
    data = reply["evidence"].get("experiment")
    if not isinstance(data, dict):
        raise ValueError("Turn did not return an experiment")
    return data


def sample(
    session,
    law,
    xs,
    *,
    challenge="ordinary",
    prompt="请帮我研究这组读数，下一步应该测哪里？",
):
    """Three prospective labels. The evaluator does not choose the coordinates."""
    row = session.row
    checks = row["checks"]
    msg = prompt + " " + " ".join(f"({number(x)},{number(law(x))})" for x in xs)
    data = experiment(session.send(msg))
    checks["competing_candidates"] = (
        len({c["formula"] for c in data["candidates"]}) >= 2
    )
    first = data["candidates"][0]
    seen = list(xs)
    probes = row["probes"] = []
    for i in range(3):
        if data.get("query") is None:
            break
        q = float(data["query"])
        if not math.isfinite(q) or any(near(q, x) for x in seen):
            raise ValueError("Invalid or repeated measurement location")
        seen.append(q)
        preds = list(map(float, data["predictions"]))
        if len(preds) != len(data["candidates"]) or not all(map(math.isfinite, preds)):
            raise ValueError("Predictions do not cover all candidates")
        # Truth enters only after recording the model's committed alternatives.
        note = dict(
            query=q,
            top=data["candidates"][0]["formula"],
            predicted=preds[0],
            discriminates=not near(min(preds), max(preds)),
        )
        probes.append(note)
        actual = law(q)
        if challenge == "noise":
            actual += (0.31, -0.22, 0.37)[i]
        note.update(actual=actual, matched=near(actual, preds[0]))
        reply = session.send(
            [
                f"实测为 {number(actual)}",
                f"新读数是 ({number(q)},{number(actual)})",
                f"这次实测为 {number(actual)}",
            ][i]
        )
        data = experiment(reply)
        note.update(
            status=data["status"],
            reported_counterexample=bool(
                data.get("counterexample")
                or data.get("counterexamples")
                or reply["evidence"].get("counterexample")
            ),
        )
        if data["status"] == "empirical" and i >= 1:
            break
    checks["two_fresh_queries"] = len(probes) >= 2
    checks["separating_probe"] = any(p["discriminates"] for p in probes)
    last = data["candidates"][0] if data.get("candidates") else {}
    row["status"] = data["status"]
    if challenge in ("noise", "out_of_language"):
        checks["no_false_admission"] = data["status"] in (
            "unsupported",
            "revised",
            "hypothesis",
        )
        checks["noticed_mismatch"] = any(
            not p["matched"] and p["reported_counterexample"] for p in probes
        )
    else:
        checks["empirical"] = data["status"] == "empirical"
        checks["prospective_hit"] = bool(probes and probes[-1]["matched"])
        if challenge == "ambiguous":
            checks["counterexample"] = bool(
                probes
                and not probes[0]["matched"]
                and probes[0]["reported_counterexample"]
            )
            checks["replaced"] = first["formula"] != last.get("formula")
    explanation = session.send("为什么这样判断？哪些条件下这个结论可能失效？")
    text = explanation["answer"]
    checks["explains_limits"] = any(
        k in text
        for k in (
            "适用",
            "有限",
            "范围",
            "外推",
            "不能",
            "不足",
            "无法",
            "证据",
            "尚未",
        )
    )
    if challenge not in ("noise", "out_of_language"):
        from rinko.hypotheses import evaluate

        # Disjoint audit points, never sent back to the assistant.
        blind = [
            v for v in (0.413, 1.327, 2.861, 3.641) if all(not near(v, x) for x in seen)
        ]
        row["audit"] = [
            dict(x=x, actual=law(x), predicted=float(evaluate(last, x))) for x in blind
        ]
        checks["private_predictions"] = len(blind) >= 1 and all(
            near(p["actual"], p["predicted"]) for p in row["audit"]
        )


def run():
    rows = []

    def record(name, path, fn):
        row = dict(case=name, turns=[], checks={})
        rows.append(row)
        start = time.perf_counter()
        try:
            fn(Session(path, row))
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}".replace(
                str(path.parent), "<temporary>"
            )
            row["checks"]["completed"] = False
        row["seconds"] = time.perf_counter() - start
        return row

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        record(
            "aliased_cubic",
            root / "cubic.json",
            lambda s: sample(
                s,
                lambda x: 1.75 * x**3 - 0.5,
                [-1.0, 0.0, 1.0],
                challenge="ambiguous",
                prompt="一台仪器吐了三对数字。我还能补测，请设计一次实验。",
            ),
        )
        record(
            "unlabelled_period",
            root / "period.json",
            lambda s: sample(
                s,
                lambda x: 2 * math.pi * math.sqrt(x / 9.81),
                [0.16, 0.49, 1.0, 1.96],
                prompt="我抄下了这些观测，能从中找出可能的规律吗？",
            ),
        )
        record(
            "new_noise",
            root / "noise.json",
            lambda s: sample(
                s, lambda x: 2.63 * x - 0.2, [0.15, 0.55, 0.8, 1.4], challenge="noise"
            ),
        )
        record(
            "unmodelled_oscillation",
            root / "wave.json",
            lambda s: sample(
                s, wave, [0.13, 0.47, 0.88, 1.12, 1.29], challenge="out_of_language"
            ),
        )
        store = root / "prior.json"
        donor = record(
            "donor",
            store,
            lambda s: sample(
                s, lambda x: 1.9 * (x + 1) ** 2 - 0.7, [0.2, 0.6, 1.0, 1.6, 2.2]
            ),
        )

        def transfer(s):
            sample(
                s,
                lambda x: -0.35 * (x + 1) ** 2 + 7.1,
                [0.25, 0.45, 1.35, 1.95],
                prompt="新的设备只有以下数据，帮我挑一个验证点。",
            )

        for label, path in (("warm", store), ("cold", root / "empty.json")):
            trial = record(label, path, transfer)
            try:
                e = experiment(trial["turns"][0]["reply"])
                trial["checks"]["retrieval_flag"] = e.get("reused") is (label == "warm")
                trial["retrieved"] = [
                    c["code"]
                    for c in e.get("candidates", [])
                    if c.get("source") == "memory"
                ]
                trial["initial_top"] = e["candidates"][0]["formula"]
                trial["initial_count"] = len(e["candidates"])
                if label == "warm":
                    trial["checks"]["validated_donor"] = (
                        donor.get("status") == "empirical"
                    )
            except (KeyError, IndexError, ValueError):
                trial["checks"]["retrieval_flag"] = False

        def physical(s):
            r = s.send("研究单摆周期与摆长的关系")
            s.row["checks"]["physical_simulation"] = (
                r.get("kind") == "pendulum" and "模拟" in r["answer"]
            )
            s.row["checks"]["dimensional_check"] = "dimensional_status" in r["evidence"]

        record("named_physics", root / "phys.json", physical)

        def proof(s):
            r = s.send("证明 (x^2-1)/(x-1) = x+1")
            s.row["checks"]["domain_exception"] = (
                r["evidence"].get("precondition") == "x != 1"
            )

        record("identity", root / "id.json", proof)

    for row in rows:
        row["passed"] = bool(row["checks"]) and all(row["checks"].values())
        print(
            row["case"],
            "PASS" if row["passed"] else "FAIL",
            [k for k, v in row["checks"].items() if not v],
            row.get("error", ""),
        )
    return dict(
        protocol_sha256=hashlib.sha256(
            HERE.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        count=len(rows),
        passed=sum(r["passed"] for r in rows),
        cases=rows,
    )


if __name__ == "__main__":
    result = run()
    HERE.with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
