"""External audit of every committed link, including non-targeted cases.
Anything outside the analytic checks below stays explicitly unresolved.
"""

import json
from pathlib import Path
from math import isclose


def classify(name, row, link):
    a, b = tuple(link["dependent"]), tuple(link["base"])
    ref = {}
    if name in ("noninteger", "pseudo_ratio"):
        ref = {(1, 0): 1.0, (1, 1): row["ratio"]}
    elif name == "new_composition":
        ref = {(3, 0): 0.3, (2, 1): -0.18}
    elif name == "decoy":
        ref = {(1, 0): 0.41, (2, 1): 0.58}
        for i, item in enumerate(row["fit"]["recipe"], 4):
            if item["expr"] == ["cos", ["add", ["raw", 1], ["raw", 2]]]:
                ref[i, 0] = 0.34
            if item["expr"] == ["tanh", ["mul", ["raw", 0], ["raw", 2]]]:
                ref[i, 1] = -0.23
    if a not in ref or b not in ref:
        return "unresolved"
    return (
        "true"
        if isclose(ref[a] / ref[b], link["ratio"], rel_tol=1e-10, abs_tol=1e-12)
        else "false"
    )


def audit(j):
    report = {}
    for arm, data in j["arms"].items():
        entries = []
        for seed, trial in data["trials"].items():
            for name, row in trial.items():
                if name == "source":
                    continue
                for link in row["fit"].get("bindings", []):
                    entries.append(
                        dict(
                            seed=seed,
                            case=name,
                            claim=link,
                            status=classify(name, row, link),
                        )
                    )
        report[arm] = dict(
            entries=entries,
            totals={
                key: sum(r["status"] == key for r in entries)
                for key in ("true", "false", "unresolved")
            },
        )
    return report


if __name__ == "__main__":
    p = Path(__file__)
    results = {}
    for tag in ("probe", "repeat", "fresh", "review", "final", "precision", "confirm"):
        results[tag] = audit(
            json.loads(p.with_name("evolution_" + tag + ".json").read_text("utf8"))
        )
        print(tag, results[tag]["default"]["totals"])
    p.with_suffix(".json").write_text(
        json.dumps(results, indent=1) + "\n", encoding="utf8"
    )
