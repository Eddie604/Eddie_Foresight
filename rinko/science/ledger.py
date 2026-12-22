"""Unified scientific resource accounting and multi-pricing ledger."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


PRICING_SCHEDULES: dict[str, dict[str, float]] = {
    "balanced_scientific": {
        "sample": 0.25,
        "candidate_eval": 0.005,
        "model_selection": 0.0005,
        "consolidation_op": 0.002,
        "remediation_op": 0.005,
        "proof_obligation": 0.05,
        "failure_penalty": 20.0,
    },
    "compute_dominant": {
        "sample": 0.05,
        "candidate_eval": 0.01,
        "model_selection": 0.001,
        "consolidation_op": 0.002,
        "remediation_op": 0.005,
        "proof_obligation": 0.05,
        "failure_penalty": 0.0,
    },
    "experiment_dominant": {
        "sample": 1.0,
        "candidate_eval": 0.002,
        "model_selection": 0.0002,
        "consolidation_op": 0.001,
        "remediation_op": 0.005,
        "proof_obligation": 0.05,
        "failure_penalty": 25.0,
    },
}


@dataclass
class ResourceAccount:
    """Raw resource consumption across all phases of discovery, proof, consolidation, and repair."""

    wall_time_ms: float = 0.0
    candidate_evals: int = 0
    experiment_samples: int = 0
    formal_proof_obligations: int = 0
    model_selection_evals: int = 0
    consolidation_ops: int = 0
    remediation_ops: int = 0
    unsolved_tasks: int = 0

    def add(self, other: "ResourceAccount") -> "ResourceAccount":
        return ResourceAccount(
            wall_time_ms=self.wall_time_ms + other.wall_time_ms,
            candidate_evals=self.candidate_evals + other.candidate_evals,
            experiment_samples=self.experiment_samples + other.experiment_samples,
            formal_proof_obligations=self.formal_proof_obligations + other.formal_proof_obligations,
            model_selection_evals=self.model_selection_evals + other.model_selection_evals,
            consolidation_ops=self.consolidation_ops + other.consolidation_ops,
            remediation_ops=self.remediation_ops + other.remediation_ops,
            unsolved_tasks=self.unsolved_tasks + other.unsolved_tasks,
        )

    def __add__(self, other: "ResourceAccount") -> "ResourceAccount":
        return self.add(other)

    def to_dict(self) -> dict[str, Any]:
        return {
            "wall_time_ms": round(float(self.wall_time_ms), 2),
            "candidate_evals": int(self.candidate_evals),
            "experiment_samples": int(self.experiment_samples),
            "formal_proof_obligations": int(self.formal_proof_obligations),
            "model_selection_evals": int(self.model_selection_evals),
            "consolidation_ops": int(self.consolidation_ops),
            "remediation_ops": int(self.remediation_ops),
            "unsolved_tasks": int(self.unsolved_tasks),
        }


def score_account(account: ResourceAccount, schedule_name: str = "balanced_scientific") -> float:
    """Compute scalar cost of a ResourceAccount under a named pricing schedule."""
    if schedule_name not in PRICING_SCHEDULES:
        raise ValueError(f"Unknown pricing schedule: {schedule_name!r}")
    p = PRICING_SCHEDULES[schedule_name]
    return (
        account.experiment_samples * p["sample"]
        + account.candidate_evals * p["candidate_eval"]
        + account.model_selection_evals * p["model_selection"]
        + account.consolidation_ops * p["consolidation_op"]
        + account.remediation_ops * p["remediation_op"]
        + account.formal_proof_obligations * p["proof_obligation"]
        + account.unsolved_tasks * p["failure_penalty"]
    )


def compare_ledgers_multi_pricing(
    baseline_acc: ResourceAccount,
    transfer_overhead_acc: ResourceAccount,
    transfer_target_acc: ResourceAccount,
    n_targets: int,
) -> dict[str, Any]:
    """Compare baseline vs full-lifecycle transfer across raw resources and 3 pricing schedules."""
    transfer_total = transfer_overhead_acc + transfer_target_acc
    n_t = max(1, int(n_targets))
    pricing_summary: dict[str, dict[str, Any]] = {}

    for name in PRICING_SCHEDULES:
        b_cost = score_account(baseline_acc, name)
        ov_cost = score_account(transfer_overhead_acc, name)
        t_tgt_cost = score_account(transfer_target_acc, name)
        t_total_cost = ov_cost + t_tgt_cost
        gross_gain = b_cost - t_tgt_cost
        per_target_gain = gross_gain / n_t
        net_savings = b_cost - t_total_cost
        k_star = math.ceil(ov_cost / per_target_gain) if per_target_gain > 1e-6 else None
        pricing_summary[name] = {
            "baseline_cost": round(b_cost, 3),
            "overhead_cost": round(ov_cost, 3),
            "transfer_target_cost": round(t_tgt_cost, 3),
            "transfer_total_cost": round(t_total_cost, 3),
            "per_target_gain": round(per_target_gain, 3),
            "net_savings": round(net_savings, 3),
            "break_even_horizon_k": k_star,
        }

    return {
        "raw_resources": {
            "baseline": baseline_acc.to_dict(),
            "transfer_overhead": transfer_overhead_acc.to_dict(),
            "transfer_targets": transfer_target_acc.to_dict(),
            "transfer_total": transfer_total.to_dict(),
            "target_eval_compression_ratio": round(
                transfer_target_acc.candidate_evals / max(1, baseline_acc.candidate_evals), 4
            ),
        },
        "pricing_schedules": pricing_summary,
    }
