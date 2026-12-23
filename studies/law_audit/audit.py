"""Verify stored records and write a one-row-per-run CSV (no solver calls)."""

import json, csv
from pathlib import Path
import numpy as np
from statistics import median

ROOT = Path(__file__).parent


def rows(name):
    return [
        json.loads(l)
        for l in (ROOT / "first" / (name + ".jsonl")).read_text().splitlines()
    ]


def count(seq, key):
    return sum((r.get(key) is not None and r[key] <= 0.05) for r in seq)


if __name__ == "__main__":
    report = []
    for tag, total in dict(
        ode=108,
        synthetic=222,
        observed=36,
        maps=18,
        density=48,
        calibration=120,
        nulls=24,
        desktop=12,
    ).items():
        a = rows(tag)
        assert len(a) == total and not any(
            "exception" in q or q.get("errors") for q in a
        )
        for idx, r in enumerate(a, 1):
            o = dict(
                source=tag,
                line=idx,
                system=r.get("system", r.get("name", "noise")),
                trial=r.get("trial", r.get("repeat", r.get("seed"))),
                engine=r.get("engine"),
                sigma=r.get("noise"),
                fit_ms=r.get("fit_ms", r.get("ms")),
                claimed=r.get("claimed"),
            )
            if tag in ("ode", "density", "desktop", "maps"):
                if tag == "desktop":
                    o.update(
                        two_turn_ms=r["total_ms"],
                        covered=r["checks"]["coverage"],
                        discrete_200=r["forecast"]["200"],
                    )
                    v = r["alternative"]
                else:
                    v = r["future"]
                    o.update(
                        transfer_200=r["transfer"]["200"],
                        transfer_steps=r["transfer"]["completed"],
                        field=r.get("field"),
                        coefficient_check=r.get("coeff", {}).get("passed"),
                    )
                o.update(
                    steps=v["completed"],
                    **{"future_" + k: v[k] for k in ("1", "10", "50", "200")},
                )
                if tag == "maps":
                    o.update(
                        single=r["one_step"],
                        prefix=r["transfer"]["prefix_ok"],
                        formula=" | ".join(m["formula"] for m in r["models"]),
                    )
                if tag == "ode":
                    o.update(
                        integrate_ms=r["forecast_ms"],
                        weak_ms=r.get("weak", {}).get("ms"),
                        weak_field=r.get("weak", {}).get("field"),
                        ar2_200=r["ar2"]["200"],
                        hold_200=r["hold"]["200"],
                        method=r["kind"],
                        order=r["order"],
                        true_order=r["true_order"],
                    )
                if tag == "density":
                    o.update(factor=r["density"], filtered=r["smoothed"])
            else:
                o.update(formula=r.get("formula"), training_r2=r.get("train_r2"))
                if tag in ("synthetic", "calibration"):
                    o.update(
                        structure=r["structure_pass"],
                        inside=r["inside"]["nrmse"],
                        outside=r["outside"]["nrmse"],
                        target=r["truth"],
                        changed=r.get("changed"),
                    )
                    if tag == "calibration":
                        o["sigma"] = 0.001
                if tag == "observed":
                    o.update(
                        test_split=r["split"],
                        heldout=r["test"]["nrmse"],
                        cubic=r["poly3"]["nrmse"],
                        linear=r["poly1"]["nrmse"],
                    )
                    data = next(
                        k
                        for k in json.loads((ROOT / "observed.json").read_text())
                        if k["name"] == r["name"]
                    )
                    X = np.array(data["rows"])
                    assert not set(X[r["train_ids"], 0]) & set(X[r["test_ids"], 0])
                    np.testing.assert_allclose(
                        np.sqrt(
                            np.mean(
                                (np.asarray(r["test"]["pred"]) - X[r["test_ids"], 1])
                                ** 2
                            )
                        )
                        / np.std(X[r["train_ids"], 1]),
                        o["heldout"],
                    )
            report.append(o)
    assert len(report) == 588
    for n in (0, 0.001, 0.01):
        s = [r for r in report if r["source"] == "ode" and r["sigma"] == n]
        print(
            n,
            [
                (k, count(s, k))
                for k in ("future_200", "transfer_200", "field", "ar2_200", "hold_200")
            ],
        )
    for k in ("ode", "synthetic", "maps", "observed", "desktop"):
        for engine in ["ask", "theorize"] if k in ("synthetic", "observed") else [None]:
            seq = [
                v.get("two_turn_ms", v["fit_ms"])
                for v in report
                if v["source"] == k and v["engine"] == engine
            ]
            print(k, engine, len(seq), np.round(np.percentile(seq, [50, 90]), 3))
    with (ROOT / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in report for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        for r in report:
            if str(r.get("formula", "")).startswith(("=", "+", "-", "@")):
                r["formula"] = "'" + r["formula"]
            w.writerow(r)
