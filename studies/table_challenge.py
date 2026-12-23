"""Synthetic challenges for natural-language research routing. No private observations."""

import json
from pathlib import Path
import numpy as np
from rinko.cognition import ResearchDesk


def trajectory(n):
    t = np.arange(n) * 0.08
    return "t,A,B\n" + "\n".join(
        f"{u:.10f},{np.sin(u):.12f},{np.cos(u):.12f}" for u in t
    )


def run():
    desk = ResearchDesk()
    rng = np.random.default_rng(954001)
    x, z = rng.uniform(-2, 2, (2, 169))
    time = np.cumsum(rng.uniform(0.08, 0.12, 137))
    noise = rng.normal(size=(203, 3))
    cases = {
        "compact": (
            "能推断这段双变量时间序列的规律吗？\nt,x,y\n"
            + "\n".join(
                f"{i * 0.1:.1f},{i * 0.17:.3f},{i**2 * 0.012:.3f}" for i in range(61)
            ),
            61,
        ),
        "precision": ("我不知道这是什么系统。请研究一下。\n" + trajectory(61), 61),
        "unnamed": (
            "双变量时间序列，谁能预测下一步？\n"
            + "\n".join(f"({a}, {b})" for a, b in zip(x, z)),
            len(x),
        ),
        "irregular": (
            "请帮我研究一下这组物理数据\n|time|height|speed|\n|---|---|---|\n"
            + "\n".join(f"|{u}|{0.17 * u**2 + 2 * u}|{0.34 * u + 2}|" for u in time),
            len(time),
        ),
        "named_vectors": (
            "预测产量\n气温="
            + json.dumps(x.tolist())
            + "\n产量="
            + json.dumps((x * z + 2 * x).tolist())
            + "\n湿度="
            + json.dumps(z.tolist()),
            len(x),
        ),
        "noise": (
            "这段演化有没有规律？\n"
            + json.dumps(
                dict(
                    a=noise[:, 0].tolist(),
                    b=noise[:, 1].tolist(),
                    c=noise[:, 2].tolist(),
                )
            ),
            len(noise),
        ),
        "large": ("研究一下。\n" + trajectory(8000), 8000),
        "change": (
            "这段记录的时间关系能保持吗？\n时间,读数\n"
            + "\n".join(
                f"{i},{i * 0.01 if i < 160 else -i * 0.02}" for i in range(200)
            ),
            200,
        ),
    }
    results = {}
    for label, (msg, n) in cases.items():
        r = desk.ask(msg)
        print(label, r["metrics"], r["answer"][:54], flush=True)
        assert r["metrics"]["rows"] == n
        assert r["kind"] == "observations"
        assert r["evidence"]["models"]
        results[label] = r
    return results


if __name__ == "__main__":
    results = run()
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
