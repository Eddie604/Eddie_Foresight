"""Prospective checks after model commitment, independent of candidate generation."""

from time import perf_counter
import numpy as np
from .response_rules import predict
from .records import fingerprint


def review(model, x, y):
    start = perf_counter()
    if not model.get("rule") or "baseline_coefficients" not in model:
        raise ValueError("没有待复核的已采纳规则。")
    # Neither branch may refit. The new batch can reverse a decision only.
    base = dict(rule=None, coefficients=model["baseline_coefficients"])
    y = np.asarray(y, float)
    old = predict(base, x)
    new = predict(model, x)
    if not len(y) or y.shape != old.shape or not np.isfinite(y).all():
        raise ValueError("新实测必须与当前输入和响应一一对应。")
    prior = float(np.sqrt(np.mean((old - y) ** 2)))
    loss = float(np.sqrt(np.mean((new - y) ** 2)))
    verdict = "withdrawn" if loss > prior else "retained"
    audit = dict(
        rule_id=fingerprint(model["rule"]),
        samples=len(y),
        candidate_rmse=loss,
        baseline_rmse=prior,
        decision=verdict,
        worst_row=int(np.argmax(np.linalg.norm(new - y, axis=1))) + 1,
        elapsed_ms=(perf_counter() - start) * 1000,
    )
    selected = dict(model, review=audit)
    if verdict == "withdrawn":
        selected.update(base, decision=verdict, retired=model["rule"])
        selected.pop("generator", None)
    return selected
