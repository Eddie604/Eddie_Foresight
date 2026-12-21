from pathlib import Path
from statistics import mean, stdev
import json, gzip, math
from .study import ROOT


def stats(z):
    a = mean(z)
    d = 2.201 * stdev(z) / (12**0.5)
    return [round(v, 3) for v in (a, a - d, a + d)]


def main():
    out = {}
    for file, method, refs in [
        ("followup", "directed", ["uniform", "rebuild", "cold"]),
        ("inspection", "systematic", ["none", "random"]),
    ]:
        s = json.loads((ROOT / (file + ".json")).read_text())["summary"]
        data = json.load(gzip.open(ROOT / (file + ".json.gz"), "rt"))
        for g, group in s.items():
            d = out[file + "." + g] = {}
            live = group[method]
            for ref in refs:
                d[ref] = stats(
                    [a - b for a, b in zip(group[ref]["paths"], live["paths"])]
                )
            if file == "inspection":

                def bill(m):
                    rows = next(
                        a["rows"] for a in data if a["group"] == g and a["mode"] == m
                    )
                    fixed = sum(
                        sum(20 + len(w) for w, y, m in r["record"]["ledger"]) / 20
                        + 0.01 * r["bytes"] / 1024
                        + 0.01 * r["ms"]
                        for r in rows
                    )
                    return fixed, sum(r["errors"] for r in rows)

                cost, err = bill(method)
                c0, e0 = bill("none")
                d.update(
                    fee=round(cost, 3),
                    fee0=round(c0, 3),
                    threshold=round((cost - c0) / (e0 - err), 3) if e0 > err else None,
                )
            print(file, g, d)
    u = json.loads((ROOT / "results.json").read_bytes())
    print("CPU", u["cpu"])
    for g in ["novel", "python"]:
        print(g, "source", u["summary"][g]["transfer"]["source"]["cost"])
    (ROOT / "comparisons.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
