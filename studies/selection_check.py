"""Run python -m studies.selection_check. No equation metadata reaches discovery."""

import json
from pathlib import Path
from time import perf_counter
import numpy as np
from rinko import shared_dynamics as sd
from studies.law_audit.dynamics import SYSTEMS, N, H, solve, error

CASES = (
    "Thomas",
    "Rossler",
    "Lorenz63",
    "Chen",
    "Kepler",
    "Van_der_Pol",
    "Coupled_angles",
    "Hidden_Duffing",
)
LIMIT = 0.05


def run(name, trial, noise):
    f, h, first, other, _, hidden = SYSTEMS[name]
    if trial:
        first, other = other, first
    d = hidden or len(first)
    rows = solve(f, first, h, N + H)[:, :d]
    alternate = solve(f, other, h, H + 2)[:, :d]
    scale = rows[:N].std(0)
    rng = np.random.default_rng([881, list(SYSTEMS).index(name), trial])
    observed = rows[:N] + rng.normal(size=(N, d)) * noise * scale
    candidates = {}
    then = perf_counter()
    model = sd.discover(
        np.arange(N) * h, observed, [f"q{j}" for j in range(d)], finalists=candidates
    )
    fit_ms = 1000 * (perf_counter() - then)
    selection = model["diagnostics"]["selection"]
    chosen = selection["selected"]
    assert candidates[chosen] is model
    # All policies see the exact same two candidates. Lock decisions before testing.
    fixed = {key: key for key in ("legacy", "weak")}

    def first_error(key):
        value = selection["candidates"][key]["errors"][0]
        return np.inf if value is None else value

    decisions = {
        **fixed,
        "single": min(candidates, key=first_error),
        "selected": chosen,
    }
    timings = {}
    checks = {}
    for test, seed, truth in (
        ("continuation", observed[-2:], rows[N:]),
        ("transfer", alternate[:2], alternate[2:]),
    ):
        costs = {}
        timings[test] = {}
        for key, m in candidates.items():
            begin = perf_counter()
            result = sd.simulate(m, seed, np.full(H + 1, h))
            timings[test][key] = 1000 * (perf_counter() - begin)
            costs[key] = (
                error(result["rows"], truth, scale)
                if result["status"] == "complete"
                else None
            )
        viable = {k: v for k, v in costs.items() if v is not None}
        oracle = min(viable, key=viable.get) if viable else None
        scores = {k: costs.get(v) for k, v in {**decisions, "oracle": oracle}.items()}
        passed = {k: v is not None and v <= LIMIT for k, v in scores.items()}
        checks[test] = dict(
            scores=scores,
            passed=passed,
            oracle=oracle,
            diagnosis="pass"
            if passed["selected"]
            else ("selection" if passed["oracle"] else "pool"),
        )
    return dict(
        system=name,
        trial=trial,
        noise=noise,
        decisions=decisions,
        fit_ms=fit_ms,
        simulation_ms=timings,
        selection=selection,
        tests=checks,
    )


def main():
    rows = [
        run(name, trial, noise)
        for name in CASES
        for trial, noise in ((0, 0.0), (1, 0.01))
    ]
    summary = {}
    for test in ("continuation", "transfer"):
        records = [r["tests"][test] for r in rows]
        summary[test] = dict(
            passes={
                k: sum(s["passed"][k] for s in records) for k in records[0]["passed"]
            },
            failures={
                kind: sum(s["diagnosis"] == kind for s in records)
                for kind in ("selection", "pool")
            },
        )
    report = dict(
        protocol="开发集审计，沿用 law_audit 的外测定义。第一初态无噪、第二初态 1% 噪声配对，不能单独估算噪声效应。两路候选对所有策略共用，legacy 为旧选择器冠军，weak 为冻结前缀的弱形式，single 取首起点较低误差，selected 为三起点策略。oracle 仅事后在这两个终选结果中比较。pool 代表两路终选均未通过，可能含内部筛选失败，不能证明语言不可表达。停算记 null。计时含共享池生成、验证与诊断，另列两路推演，不含真值生成和评分。",
        rows=N,
        horizon=H,
        limit=LIMIT,
        count=len(rows),
        summary=summary,
        cases=rows,
    )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(summary)
    for r in rows:
        print(
            r["system"],
            r["trial"],
            r["decisions"]["selected"],
            [r["tests"][k]["scores"]["selected"] for k in r["tests"]],
        )


if __name__ == "__main__":
    main()
