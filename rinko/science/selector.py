"""Autonomous concept selection, counterfactual causal attribution, and self-modifying policy."""

from __future__ import annotations

import math
from time import perf_counter
from typing import Any, Callable, Sequence

import numpy as np

from .ast_dsl import ConceptCall, eval_expr
from .library import LearnedConcept, ScienceLibrary


def _safe_lstsq_rss(A: np.ndarray, y: np.ndarray) -> float:
    try:
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ coef
        rss = float(np.dot(res, res))
        return rss if math.isfinite(rss) else float("inf")
    except Exception:
        return float("inf")


def _safe_transforms(z: np.ndarray, u0: np.ndarray | None = None) -> list[np.ndarray]:
    """Generate elementary 1-column probe transforms of concept output z."""
    out: list[np.ndarray] = []
    if np.all(np.isfinite(z)):
        out.append(z)
        out.append(z * z)
        if np.all(z >= 0.0):
            out.append(np.sqrt(z))
        if np.all(np.abs(z) > 1e-12):
            inv_z = 1.0 / z
            out.append(inv_z)
            out.append(inv_z * inv_z)
        if np.all(z > 1e-12):
            out.append(1.0 / np.sqrt(z))
        if u0 is not None:
            out.append(u0 * z)
            if np.all(z >= 0.0):
                out.append(u0 * np.sqrt(z))
            if np.all(np.abs(z) > 1e-12):
                out.append(u0 / (z * z))
            if np.all(z > 1e-12):
                out.append((u0 * u0) / np.sqrt(z))
    return [col for col in out if np.all(np.isfinite(col)) and float(np.std(col)) > 1e-12]


class ConceptSelector:
    """Select relevant learned concepts using ONLY training (Pi, y_tilde) via BIC probe gain."""

    def __init__(self, *, bic_threshold_bits: float = 12.0, max_selected: int = 2) -> None:
        self.bic_threshold_bits = float(bic_threshold_bits)
        self.max_selected = int(max_selected)

    def select(
        self,
        Pi: np.ndarray,
        y_tilde: np.ndarray,
        concepts: Sequence[LearnedConcept],
        *,
        max_evals: int | None = None,
        deadline: float | None = None,
    ) -> tuple[tuple[ConceptCall, ...], int, dict[str, Any]]:
        """Return (selected_ConceptCalls, probe_evals_charged, diagnostics)."""
        active = [c for c in concepts if c.active]
        if Pi.ndim != 2 or Pi.shape[1] == 0 or not active:
            return (), 0, {"reason": "no_pi_or_active_concepts", "scores": {}}

        n = len(y_tilde)
        if n < 6 or float(np.std(y_tilde)) < 1e-12:
            return (), 0, {"reason": "flat_target", "scores": {}}

        # Baseline primitive basis Psi_0 over Pi
        cols_0: list[np.ndarray] = [np.ones(n, dtype=float)]
        for j in range(Pi.shape[1]):
            u = Pi[:, j]
            cols_0.append(u)
            cols_0.append(u * u)
            if np.all(u >= 0.0):
                cols_0.append(np.sqrt(u))
            if np.all(np.abs(u) > 1e-12):
                cols_0.append(1.0 / u)
        Psi_0 = np.column_stack(cols_0)
        rss_0 = max(1e-18, _safe_lstsq_rss(Psi_0, y_tilde))

        probe_evals = 0

        def exhausted() -> bool:
            return (max_evals is not None and probe_evals >= max_evals) or (
                deadline is not None and perf_counter() >= deadline
            )

        u0 = Pi[:, 0]
        unary_concepts = [c for c in active if c.arity == 1 and c.arg_dims[0].is_dimensionless]

        single_scores: dict[str, float] = {}
        single_rss: dict[str, float] = {}
        single_z: dict[str, np.ndarray] = {}

        for c in unary_concepts:
            if exhausted():
                return (), probe_evals, {"reason": "probe_budget_exhausted"}
            z = np.asarray(eval_expr(c.body, Pi[:, 0:1]), dtype=float)
            probe_evals += 1
            if not np.all(np.isfinite(z)):
                single_scores[c.name] = -100.0
                single_rss[c.name] = rss_0
                continue
            single_z[c.name] = z
            best_rss = rss_0
            for col in _safe_transforms(z, u0 if Pi.shape[1] == 1 else None):
                if exhausted():
                    return (), probe_evals, {"reason": "probe_budget_exhausted"}
                probe_evals += 1
                A = np.column_stack([Psi_0, col])
                r = _safe_lstsq_rss(A, y_tilde)
                if r < best_rss:
                    best_rss = r
            bic_gain = 0.5 * n * math.log2(rss_0 / max(1e-18, best_rss)) - 6.0
            single_scores[c.name] = bic_gain
            single_rss[c.name] = best_rss

        # Check ordered pairwise concept compositions ONLY if no single concept already gives a near-exact fit
        best_pair: tuple[str, str] | None = None
        best_pair_gain = 0.0
        rss_floor = max(1e-12 * rss_0, 1e-20)
        best_single_rss = max(rss_floor, min(single_rss.values(), default=rss_0))

        if best_single_rss > 1e-9 * rss_0:
            for cj in unary_concepts[:4]:
                for ck in unary_concepts[:4]:
                    if cj.name == ck.name or ck.name not in single_z:
                        continue
                    zk = single_z[ck.name]
                    candidates_in = [zk]
                    if np.all(zk >= 0.0):
                        candidates_in.append(np.sqrt(zk))
                    for z_in in candidates_in:
                        if exhausted():
                            return (), probe_evals, {"reason": "probe_budget_exhausted"}
                        z_comp = np.asarray(eval_expr(cj.body, z_in[:, None]), dtype=float)
                        probe_evals += 1
                        for col in _safe_transforms(z_comp, None)[:4]:
                            if exhausted():
                                return (), probe_evals, {"reason": "probe_budget_exhausted"}
                            probe_evals += 1
                            A = np.column_stack([Psi_0, col])
                            r = max(rss_floor, _safe_lstsq_rss(A, y_tilde))
                            pair_gain = 0.5 * n * math.log2(best_single_rss / r) - 8.0
                            if pair_gain > best_pair_gain:
                                best_pair_gain = pair_gain
                                best_pair = (cj.name, ck.name)

        chosen_names: list[str] = []
        if best_pair is not None and best_pair_gain > self.bic_threshold_bits:
            chosen_names = [best_pair[0], best_pair[1]]
        else:
            ranked = sorted(
                ((sc, name) for name, sc in single_scores.items() if sc > self.bic_threshold_bits),
                reverse=True,
            )
            chosen_names = [name for _, name in ranked[: self.max_selected]]

        name_map = {c.name: c for c in active}
        chosen_calls = tuple(name_map[nm].to_call() for nm in chosen_names if nm in name_map)
        return chosen_calls, probe_evals, {
            "single_scores": {k: round(v, 3) for k, v in single_scores.items()},
            "best_pair": best_pair,
            "best_pair_gain": round(best_pair_gain, 3),
            "selected": chosen_names,
        }


def evaluate_concept_causal_contributions(
    concepts: Sequence[LearnedConcept],
    tasks: Sequence[Any],
    solve_group_fn: Callable[[Sequence[LearnedConcept]], dict[str, Any]],
) -> dict[str, Any]:
    """Measure counterfactual solo, dropout, and synergy causal utility for each learned concept."""
    _ = tasks
    base_res = solve_group_fn(())
    full_res = solve_group_fn(concepts)

    per_concept: list[dict[str, Any]] = []
    solo_sum = 0
    for c in concepts:
        solo_res = solve_group_fn((c,))
        without_res = solve_group_fn(tuple(other for other in concepts if other.name != c.name))

        solo_gain = int(solo_res["solved"]) - int(base_res["solved"])
        dropout_loss = int(full_res["solved"]) - int(without_res["solved"])
        eval_delta = int(solo_res["evals"]) - int(base_res["evals"])
        solo_sum += max(0, solo_gain)

        has_value = bool(
            solo_gain > 0
            or dropout_loss > 0
            or (solo_gain == 0 and eval_delta < -50)
        )
        per_concept.append(
            {
                "name": c.name,
                "formula": c.formula,
                "solo_solved": int(solo_res["solved"]),
                "solo_solved_gain": solo_gain,
                "marginal_dropout_loss": dropout_loss,
                "eval_delta": eval_delta,
                "has_positive_causal_value": has_value,
            }
        )

    synergy_gain = (int(full_res["solved"]) - int(base_res["solved"])) - solo_sum
    useful_count = sum(1 for item in per_concept if item["has_positive_causal_value"])
    precision = useful_count / len(concepts) if concepts else 0.0

    return {
        "baseline_solved": int(base_res["solved"]),
        "baseline_evals": int(base_res["evals"]),
        "full_solved": int(full_res["solved"]),
        "full_evals": int(full_res["evals"]),
        "synergy_solved_gain": synergy_gain,
        "concept_discovery_precision": round(precision, 4),
        "per_concept": per_concept,
    }


def apply_self_modification(
    library: ScienceLibrary,
    causal_report: dict[str, Any],
) -> dict[str, Any]:
    """Autonomously prune/deactivate zero-utility concepts and tighten future admission threshold."""
    rep_map = {item["name"]: item for item in causal_report.get("per_concept", [])}
    deactivated: list[str] = []
    updated_concepts: list[LearnedConcept] = []

    for c in library.concepts:
        info = rep_map.get(c.name)
        if info is None:
            updated_concepts.append(c)
            continue
        useful = bool(info["has_positive_causal_value"])
        gain = float(info["solo_solved_gain"] * 20.0 + info["marginal_dropout_loss"] * 20.0 - info["eval_delta"] * 0.005)
        if not useful:
            deactivated.append(c.name)
        updated_concepts.append(
            LearnedConcept(
                name=c.name,
                body=c.body,
                arg_dims=c.arg_dims,
                out_dim=c.out_dim,
                source_tasks=c.source_tasks,
                dl_bits=c.dl_bits,
                net_gain_bits=c.net_gain_bits,
                preconditions=c.preconditions,
                depends_on=c.depends_on,
                active=useful,
                causal_net_gain=gain,
                tasks_evaluated=max(c.tasks_evaluated, 1),
            )
        )

    library.concepts = updated_concepts
    precision_before = float(causal_report.get("concept_discovery_precision", 0.0))
    active_after = sum(1 for c in library.concepts if c.active)
    precision_after = None  # No future evidence at the point of modification.
    recommended_min_mdl = 6.0 if precision_before < 1.0 else 3.0

    return {
        "deactivated_concepts": deactivated,
        "active_concepts_remaining": active_after,
        "precision_before": precision_before,
        "precision_after": precision_after,
        "recommended_min_net_gain_bits": recommended_min_mdl,
    }
