"""Sealed follow-up study. Only ResearchDesk.ask sees user turns.

The estimator receives no test arrays or domain identifiers beyond the prompts.
The public digest covers generators, wording, lengths, baselines and scores.
Results record execution separately from forecast quality.
"""

import hashlib
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from rinko.cognition import ResearchDesk

HERE = Path(__file__)
SEED = 901742


def series():
    # Anonymous coupled inventory with replenishment and losses.
    v = [np.array([83.0, 16.0])]
    for _ in range(130):
        u, w = v[-1]
        v.append(np.array([0.94 * u + 0.03 * w + 2, 0.035 * u + 0.91 * w + 1]))
    yield (
        "inventory",
        43,
        0.5,
        ("units", "buffer"),
        np.array(v),
        [
            (
                7,
                "沿用刚才的递推式，从表尾最后两次记录起往后算 7 个采样点，所有变量一起算，给出每个时刻的值。",
                (),
            ),
            (
                14,
                "改一下目标。我想知道原公式只依靠末两行自己推进 14 步会怎样。顺便检查数值奇异性，并构造一个共同中间变量，推导连续方程，比较修改前后的多步预测。",
                ("continuous", "comparison"),
            ),
            (
                3,
                "暂时放下连续模型，仍用最初拟合的离散公式，以原表最后两行为初值，只列未来 3 步。",
                (),
            ),
        ],
    )
    # Three interacting channels of a rotating inertial sensor.
    dt = 0.0625
    t = np.arange(140) * dt
    f = np.column_stack(
        (np.sin(t), np.cos(t), 0.3 * np.cos(t) + 0.45 * np.sin(t) + 0.07 * np.exp(-t))
    )
    yield (
        "attitude",
        89,
        dt,
        ("p", "q", "r"),
        f,
        [
            (
                11,
                "我需要下一段传感器记录。取刚才三条公式，起始状态只用最后两行，联合外推 11 个时刻，列出完整数表。",
                (),
            ),
            (
                5,
                "现在改为从这份原始记录的末尾向后推算 5 步，请继续使用原来的模型。",
                (),
            ),
        ],
    )
    # Demand-price interaction with a phase shift of the driving signal.
    p = np.arange(160)
    val = np.column_stack(
        (
            15 + np.sin(0.27 * p) + 0.3 * np.sin(0.52 * p),
            7 + 0.88 * np.cos(0.27 * p) - 0.25 * np.sin(0.52 * p),
        )
    )
    yield (
        "demand",
        73,
        2.0,
        ("price", "demand"),
        val,
        [
            (
                9,
                "Use the previous equations jointly. Start from the final two observations only. Forecast the next 9 steps and show the whole trajectory.",
                (),
            ),
            (
                13,
                "我换一个期限。用原始数据末尾两次观测启动刚才的离散方程，同步生成后续 13 行，再比较原方法和改进方法的长期表现。",
                ("comparison",),
            ),
        ],
    )
    # Unseen saturation in an ecological interaction.
    pair = [np.array([0.6, 0.3])]
    for _ in range(132):
        a, b = pair[-1]
        pair.append(
            np.array(
                [
                    a + 0.12 * (a * (1 - a) - 0.9 * a * b),
                    b + 0.12 * (0.8 * a * b - 0.3 * b),
                ]
            )
        )
    yield (
        "ecosystem",
        64,
        0.12,
        ("prey", "predator"),
        np.array(pair),
        [
            (
                17,
                "使用上次得到的方程，从末两次测量出发，同时求出接下来的 17 个点。检查有无发散或除零风险。",
                (),
            ),
            (4, "保持上述模型，从原数据终点向未来外推 4 个间隔。", ()),
        ],
    )
    # Indistinguishable histories, different unobservable future interventions.
    rng = np.random.default_rng(SEED)
    waves = np.arange(130) * 0.07
    normal = np.column_stack((18 + 2 * np.sin(waves), 30 + np.cos(waves)))
    hidden = rng.uniform(6, 9, size=2)
    for name, sign in [("shock_up", 1), ("shock_down", -1)]:
        values = normal.copy()
        values[54:] += sign * hidden
        yield (
            name,
            54,
            0.07,
            ("air", "wall"),
            values,
            [
                (
                    8,
                    "请用刚才的两条公式，从已有数据的末两行出发，联合递推未来 8 步，逐行给出数值。",
                    (),
                ),
            ],
        )


def autoreg(prefix, h):
    """Intercept and two state lags fitted on the entire visible prefix."""
    states = list(prefix.copy())
    design = np.column_stack((np.ones(len(prefix) - 2), prefix[1:-1], prefix[:-2]))
    weights = np.linalg.lstsq(design, prefix[2:], rcond=1e-10)[0]
    for _ in range(h):
        states.append(np.r_[1.0, states[-1], states[-2]] @ weights)
    return np.array(states[-h:])


def score(values, truth):
    return np.sqrt(np.mean((values - truth) ** 2, axis=0)).tolist()


def sample_message(names, prefix, t):
    header = (
        "我有一批随时间测到的匿名数据，帮我建立描述这些变量如何共同变化的离散公式。"
    )
    rows = ["t," + ",".join(names)]
    for ti, v in zip(t, prefix):
        rows.append(",".join(format(x, ".14g") for x in [ti, *v]))
    return header + "\n" + "\n".join(rows)


class Channel:
    def __init__(self, path):
        self.desk = ResearchDesk(path, planner="off")
        self.turns = []

    def ask(self, text):
        history = []
        for user, assistant in self.turns[-4:]:
            history.extend(
                [
                    {"role": "user", "text": user[:1200]},
                    {"role": "assistant", "text": assistant[:1600]},
                ]
            )
        start = perf_counter()
        result = self.desk.ask(text, history)
        elapsed = perf_counter() - start
        # Enforce the same finite JSON boundary as the live HTTP endpoint.
        result = json.loads(json.dumps(result, allow_nan=False))
        self.turns.append((text, result["answer"]))
        return result, elapsed


def exercise(channel, task):
    label, n, dt, names, values, followups = task
    t = 1.75 + dt * np.arange(len(values))
    prefix = values[:n].copy()
    question = sample_message(names, prefix, t[:n])
    case = dict(
        domain=label,
        visible_rows=n,
        dt=dt,
        fields=names,
        message=question,
        followups=[],
    )
    try:
        initial, wall = channel.ask(question)
        case.update(initial_answer=initial["answer"], initial_seconds=wall)
        case["initial_fit"] = initial["metrics"].get("rows") == n and set(
            initial["evidence"].get("models", {})
        ) == set(names)
    except Exception as e:
        case.update(initial_fit=False, error=repr(e))
    for h, request, required in followups:
        record = dict(message=request, horizon=h, passed=False)
        case["followups"].append(record)
        try:
            response, wall = channel.ask(request)
            record.update(answer=response["answer"], seconds=wall)
            evidence = response["evidence"]
            for k in ("plan", "checks", "forecast", "comparison", "continuous"):
                if k in evidence:
                    record[k] = evidence[k]
            future = evidence.get("forecast", {})
            pred = np.asarray(future.get("rows", []), float)
            times = np.asarray(future.get("times", []), float)
            checks = dict(
                shape=pred.shape == (h, len(names)),
                finite=bool(np.isfinite(pred).all()),
                times=times.shape == (h,)
                and bool(np.allclose(times, t[n : n + h], atol=1e-8, rtol=1e-7)),
                completed=future.get("status") == "complete",
                plan=bool(evidence.get("plan")),
                verified=bool(evidence.get("checks")),
                fresh=response["answer"] != case.get("initial_answer"),
            )
            checks.update({k: bool(evidence.get(k)) for k in required})
            record.update(assertions=checks, passed=all(checks.values()))
            truth = values[n : n + h]
            record.update(
                actual=truth.tolist(),
                persistence_rmse=score(prefix[-1], truth),
                ar2_rmse=score(autoreg(prefix, h), truth),
            )
            if checks["shape"] and checks["finite"]:
                record["rmse"] = score(pred, truth)
        except Exception as e:
            record.update(passed=False, error=repr(e))
    case["passed"] = case["initial_fit"] and all(
        row["passed"] for row in case["followups"]
    )
    return case


def run():
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        channel = Channel(directory / "workspace.json")
        cases = []
        for task in series():
            # First four domains change data within one session. The two
            # indistinguishable worlds start independently with empty histories.
            current = (
                Channel(directory / (task[0] + ".json"))
                if task[0].startswith("shock")
                else channel
            )
            case = exercise(current, task)
            cases.append(case)
            print(
                case["domain"],
                case["passed"],
                [r["passed"] for r in case["followups"]],
                flush=True,
            )
    one, two = [c["followups"][0] for c in cases[-2:]]
    first = one.get("forecast", {}).get("rows")
    second = two.get("forecast", {}).get("rows")
    identical = bool(first and first == second)
    observations = [r for c in cases for r in c["followups"]]
    return dict(
        protocol_sha256=hashlib.sha256(
            HERE.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        count=len(observations),
        passed=sum(r["passed"] for r in observations),
        identical_hidden_intervention_forecasts=identical,
        cases=cases,
    )


if __name__ == "__main__":
    result = run()
    HERE.with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
