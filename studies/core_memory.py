"""Secondary ablation. Same held-out inputs, adaptive policy with no other tasks in memory."""

from tempfile import TemporaryDirectory
from pathlib import Path
import json
import numpy as np
from rinko.cognition import ResearchDesk
from . import core_transfer as suite


def main():
    prior = json.loads(suite.HERE.with_suffix(".json").read_text(encoding="utf8"))
    results = {}
    for key, train, truth in suite.cases():
        with TemporaryDirectory() as d:
            r = suite.request(ResearchDesk, Path(d) / "bank.json", {}, train)
        sample = np.array(train["train"])[:, 1:]
        quality = suite.score(r, truth, sample)
        given = prior["arms"]["default"]["results"][key]
        results[key] = dict(
            cold=quality,
            method=r["method"],
            warm_method=given["method"],
            difference=given["quality"]["penalized"] - quality["penalized"],
            same_values=bool(
                np.allclose(given["rows"], r["rows"], rtol=1e-10, atol=1e-12)
            ),
        )
    report = dict(
        protocol=prior["protocol"],
        scope="Warm minus cold normalized error. Replay uses a new persistent desk for each task.",
        results=results,
    )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(
        "same",
        sum(r["same_values"] for r in results.values()),
        "delta",
        np.mean([r["difference"] for r in results.values()]),
    )


if __name__ == "__main__":
    main()
