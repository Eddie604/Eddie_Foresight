"""Offline scoring only. No import of the learner or access from the server."""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np

HERE = Path(__file__).parent


def export(artifact):
    wake = artifact["wake"]["turns"][1]["evidence"]
    static = artifact["threshold"]["turns"][1]["evidence"]["static_query"]
    f = wake["forecast"]
    raw = artifact["raw_signal"]["turns"][1]["evidence"]
    old = raw["original_forecast"]
    assert np.allclose(f["rows"], raw["forecast"]["rows"])
    assert f["times"] == old["times"]
    with (HERE / "forecast_public.csv").open("w", encoding="utf8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["t", "A", "B", "original_A", "original_B"])
        for t, row, base in zip(f["times"], f["rows"], old["rows"], strict=True):
            writer.writerow([t, *row, *base])
    with (HERE / "query_public.csv").open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(static["rows"][0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(static["rows"])
    return wake, static


def rmse(values, truth):
    arr = np.asarray(values, float)
    assert arr.shape == truth.shape
    return np.sqrt(np.mean((arr - truth) ** 2, axis=0)).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels",
        type=Path,
        help="External evaluator directory, never copied to the workspace",
    )
    args = parser.parse_args()
    artifact = HERE / "representation_browser.json"
    wake, static = export(json.loads(artifact.read_text("utf8")))
    if not args.labels:
        return
    w = np.loadtxt(args.labels / "answer-wake.csv", delimiter=",", skiprows=1)
    s = np.loadtxt(args.labels / "answer-threshold.csv", delimiter=",", skiprows=1)
    train = np.loadtxt(
        HERE / "public_observations" / "wake.csv", delimiter=",", skiprows=1
    )
    lag = wake["horizon"]["trials"]["lag"]["model"]["lag"]
    assert np.allclose(w[:, 0], wake["forecast"]["times"], rtol=0, atol=1e-10)
    assert np.allclose(s[:, 0], [r["x"] for r in static["rows"]], rtol=0, atol=1e-10)
    before = json.loads((HERE / "representation_before.json").read_text("utf8"))
    old = before["wake"]["turns"][1]["evidence"]["forecast"]
    assert np.allclose(w[:, 0], old["times"], rtol=0, atol=1e-10)
    raw = json.loads(artifact.read_text("utf8"))["raw_signal"]["turns"][1]["evidence"]
    oldraw = before["raw_signal"]["turns"][1]["evidence"]["forecast"]
    assert np.array_equal(raw["original_forecast"]["rows"], oldraw["rows"])
    assert np.allclose(w[:, 0], raw["forecast"]["times"], rtol=0, atol=1e-10)
    scores = dict(
        raw_signal=dict(
            original=rmse(oldraw["rows"], w[:, 1:]),
            selected=rmse(raw["forecast"]["rows"], w[:, 1:]),
        ),
        artifact_sha256_lf=hashlib.sha256(
            artifact.read_text("utf8").encode()
        ).hexdigest(),
        wake=dict(
            before=rmse(old["rows"], w[:, 1:]),
            original=rmse(wake["original_forecast"]["rows"], w[:, 1:]),
            lag=lag,
            lag_error=rmse(train[np.arange(len(w)) % lag - lag, 1:], w[:, 1:]),
            selected=rmse(wake["forecast"]["rows"], w[:, 1:]),
        ),
        threshold={
            key: rmse([r[key] for r in static["rows"]], s[:, 1])
            for key in ("y", "original_y")
        },
    )
    print(scores)
    (HERE / "representation_scores.json").write_text(
        json.dumps(scores, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
