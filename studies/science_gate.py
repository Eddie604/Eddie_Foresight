"""Prospective public API check. No holdout input or signal class supplied to Rinko."""

from pathlib import Path
import json
from time import perf_counter
import numpy as np
from rinko import Rinko
from rinko.science import DIMLESS, VarSpec


def run():
    # The original audit records are immutable, including every false positive.
    old = Path(__file__).parent / "law_audit/first/nulls.jsonl"
    archive = [json.loads(s) for s in old.read_text(encoding="utf8").splitlines()]
    baseline = {
        tag: sum(bool(r["claimed"]) for r in archive if r["engine"] == tag)
        for tag in ("ask", "theorize")
    }
    rows = []
    for name in ("replay", "independent", "shuffle", "weak", "known", "ordered"):
        for i in range(12):
            rng = np.random.default_rng([762 if name == "replay" else 231987, i])
            x = rng.uniform(0.1, 2, (128, 2))
            f = 1.5 * x[:, 0] * x[:, 1]
            y = rng.normal(4, 1, 128)
            if name == "shuffle":
                y = rng.permutation(4 + f)
            if name == "weak":
                y += 0.92 * (x[:, 0] - 1.0)
            if name == "known":
                y = f + rng.normal(0, 0.004, 128)
            if name == "ordered":
                for j in range(1, len(x)):
                    y[j] = 0.75 * y[j - 1] + 0.25 * y[j]
                    x[j] = 0.65 * x[j - 1] + 0.35 * x[j]
            specs = [
                VarSpec(n, DIMLESS, (float(c.min()), float(c.max())), True)
                for n, c in zip("xy", x.T)
            ]
            agent = Rinko()
            start = perf_counter()
            result = agent.theorize(
                x,
                y,
                specs,
                DIMLESS,
                task_name="anonymous",
                sampling="ordered" if name == "ordered" else "iid",
                record_to_library=True,
            )
            e = result.evidence
            assert (result.status == "DISCOVERED") == e["validated"]
            assert not agent.science.library.validated_laws
            rows.append(
                dict(
                    group=name,
                    index=i,
                    status=result.status,
                    formula=result.formula,
                    method=result.method,
                    evidence=e,
                    elapsed_ms=(perf_counter() - start) * 1000,
                )
            )
        print(name, sum(r["status"] == "DISCOVERED" for r in rows[-12:]), flush=True)
    summary = {}
    for key in dict.fromkeys(r["group"] for r in rows):
        batch = [r for r in rows if r["group"] == key]
        passed = sum(r["evidence"]["validated"] for r in batch)
        summary[key] = dict(
            total=len(batch),
            candidate=sum(r["evidence"]["candidate"] for r in batch),
            passed=passed,
            abstain=len(batch) - passed,
            abstain_rate=1 - passed / len(batch),
            rate=passed / len(batch),
        )
    return dict(archive_positives=baseline, summary=summary, rows=rows)


if __name__ == "__main__":
    report = run()
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
