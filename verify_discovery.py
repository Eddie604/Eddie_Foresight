"""Run one known regression and perturb the fitted projection without refitting."""
from pathlib import Path
from copy import deepcopy

from rinko.shared_dynamics import discover, simulate
import numpy as np


def read(name):
    return np.loadtxt(Path(__file__).resolve().parent / "studies" / name,
                      skiprows=1, delimiter=",", encoding="utf-8-sig")


def main():
    sample = read("public61.csv")
    series = sample[:, 1:]
    model = discover(sample[:, 0], series, ["p", "q"])
    print("Shared variable:", model["object"]["expression"])
    print("Coordinates:", model["object"]["coordinates"])
    print("Clock:", model["object"]["clock"])
    for left, right in model["equations"].items():
        print(left, "=", right)
    dt = np.full(21, np.median(np.diff(sample[:, 0])))
    paths = {"selected": simulate(model, series[-2:], dt)}
    if model.get("kind") == "modal":
        altered = deepcopy(model)
        altered["ridge"]["weights"][1] *= -1
        paths["flip second projection weight only"] = simulate(altered, series[-2:], dt)
    # Read test labels only after all forecasts have been made.
    future = read("oscillator_future20.csv")
    np.testing.assert_allclose(future[:, 0], sample[-1, 0] + np.cumsum(dt[1:]))
    for name, result in paths.items():
        if result["status"] != "complete":
            print(name, result["diagnostics"])
            continue
        error = np.asarray(result["rows"]) - future[:, 1:]
        print(name, "20-step RMSE:", np.sqrt(np.mean(error ** 2, axis=0)))


if __name__ == "__main__":
    main()
