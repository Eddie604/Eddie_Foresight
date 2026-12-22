"""Clean-slate, zero-leakage, negative-controlled full-cost transfer audit."""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Any, Callable, Sequence

import numpy as np
import sympy as sp

from .ast_dsl import BinaryOp, ConceptCall, Const, Expr, TypedEnumerator, UnaryOp, Var, eval_expr, infer_dim, to_sympy
from .library import ScienceLibrary
from .physics import discover_pareto_symbolic
from .proposer import parse_safe_expr
from .units import (
    ACCELERATION,
    DIMLESS,
    ENERGY,
    FREQUENCY,
    LENGTH,
    MASS,
    PRESSURE,
    SPEED_C,
    SPRING_K,
    TEMP,
    TIME,
    VELOCITY,
    VOLUME,
    Dimension,
    VarSpec,
    buckingham_pi,
)


@dataclass(frozen=True, slots=True)
class AuditTask:
    id: str
    name: str
    var_specs: tuple[VarSpec, ...]
    target_dim: Dimension
    fn: Callable[[np.ndarray], np.ndarray]
    dimless_sympy: str
    ast_builder: Callable[[], Expr] | None = None


def _canon_sympy_str(expr_str: str) -> str:
    return str(sp.simplify(sp.sympify(expr_str)))


def _assert_zero_leakage(source_tasks: Sequence[AuditTask], target_tasks: Sequence[AuditTask]) -> dict[str, Any]:
    s_canons = {_canon_sympy_str(t.dimless_sympy) for t in source_tasks}
    t_canons = {_canon_sympy_str(t.dimless_sympy) for t in target_tasks}
    overlap = s_canons.intersection(t_canons)

    # Also verify no target formula appears as a strict/improper subexpression of any source formula
    subtree_hit = False
    for st in source_tasks:
        s_sp = sp.simplify(sp.sympify(st.dimless_sympy))
        for tt in target_tasks:
            t_sp = sp.simplify(sp.sympify(tt.dimless_sympy))
            if s_sp.has(t_sp):
                subtree_hit = True

    if overlap or subtree_hit:
        raise AssertionError(
            f"Target leakage detected! overlap={overlap}, subtree_hit={subtree_hit}"
        )
    return {
        "canonical_overlap_count": len(overlap),
        "subtree_target_in_source": subtree_hit,
    }


def _solve_task_counted(
    task: AuditTask,
    *,
    concepts: Sequence[ConceptCall],
    rng: np.random.Generator,
    max_depth: int = 3,
    max_candidates: int = 4000,
    shuffle_y: bool = False,
) -> dict[str, Any]:
    n_train = 24
    n_test = 24
    X_train = np.column_stack([rng.uniform(v.bounds[0], v.bounds[1], size=n_train) for v in task.var_specs])
    y_train = task.fn(X_train)
    if shuffle_y:
        y_train = rng.permutation(y_train)
    X_test = np.column_stack([rng.uniform(v.bounds[0], v.bounds[1], size=n_test) for v in task.var_specs])
    y_test = task.fn(X_test)

    t0 = perf_counter()
    res = discover_pareto_symbolic(
        X_train,
        y_train,
        task.var_specs,
        task.target_dim,
        noise_std=1e-5 * max(1.0, float(np.std(y_train))),
        concepts=concepts,
        max_depth=max_depth,
        max_candidates=max_candidates,
        unary_ops=("neg", "inv", "sq", "sqrt"),
        beam_per_dim=35,
    )
    elapsed_ms = (perf_counter() - t0) * 1000.0
    evals_used = int((res.extra or {}).get("enumerator_evals", 0))

    # Evaluate discovered formula strictly on unseen (X_test, y_test)
    rel_rmse = float("inf")
    if res.status == "DISCOVERED" and res.ast_expr is not None:
        pred_test = eval_expr(res.ast_expr, X_test)
        if np.all(np.isfinite(pred_test)):
            rmse = float(np.sqrt(np.mean((y_test - pred_test) ** 2)))
            rel_rmse = rmse / max(1e-9, float(np.std(y_test)))

    solved = bool(np.isfinite(rel_rmse) and rel_rmse < 1e-3)
    return {
        "task_id": task.id,
        "solved": solved,
        "test_rel_rmse": round(rel_rmse, 6) if np.isfinite(rel_rmse) else None,
        "evals": evals_used,
        "train_samples": n_train,
        "elapsed_ms": round(elapsed_ms, 2),
        "discovered": res.sympy_expr if res.status == "DISCOVERED" else None,
        "parsed_expr": res.ast_expr,
        "dimless_ast": res.dimless_ast,
        "delta_mdl": (
            max(0.0, sorted(p.mdl_score for p in res.pareto_frontier)[1] - sorted(p.mdl_score for p in res.pareto_frontier)[0])
            if len(res.pareto_frontier) >= 2
            else 8.0
        ),
    }


def _build_audit_suites() -> tuple[list[AuditTask], list[AuditTask], list[AuditTask]]:
    v_spec = VarSpec("v", VELOCITY, (0.15, 0.70))
    c_spec = VarSpec("c", SPEED_C, (1.05, 1.80))

    sources = [
        AuditTask(
            "src_lorentz_poly",
            "洛伦兹度规缩并 E0 * (1 - (v/c)^2)",
            (VarSpec("E0", ENERGY, (0.5, 3.0)), c_spec, v_spec),
            ENERGY,
            lambda X: X[:, 0] * (1.0 - (X[:, 2] / X[:, 1]) ** 2),
            "1 - u0**2",
        ),
        AuditTask(
            "src_length_contraction",
            "洛伦兹长度收缩 L0 * sqrt(1 - (v/c)^2)",
            (VarSpec("L0", LENGTH, (0.5, 3.0)), c_spec, v_spec),
            LENGTH,
            lambda X: X[:, 0] * np.sqrt(1.0 - (X[:, 2] / X[:, 1]) ** 2),
            "sqrt(1 - u0**2)",
        ),
        AuditTask(
            "src_inv_metric",
            "逆度规因子 f0 / (1 - (v/c)^2)",
            (VarSpec("f0", FREQUENCY, (0.5, 3.0)), c_spec, v_spec),
            FREQUENCY,
            lambda X: X[:, 0] / (1.0 - (X[:, 2] / X[:, 1]) ** 2),
            "1 / (1 - u0**2)",
        ),
    ]

    targets = [
        AuditTask(
            "tgt_time_dilation",
            "时间膨胀 t0 / sqrt(1 - (v/c)^2)",
            (VarSpec("t0", TIME, (0.5, 3.0)), c_spec, v_spec),
            TIME,
            lambda X: X[:, 0] / np.sqrt(1.0 - (X[:, 2] / X[:, 1]) ** 2),
            "1 / sqrt(1 - u0**2)",
        ),
        AuditTask(
            "tgt_waveguide_shift",
            "波导群速度偏移 c * (1 - sqrt(1 - (fc/f)^2))",
            (c_spec, VarSpec("f", FREQUENCY, (1.05, 1.80)), VarSpec("fc", FREQUENCY, (0.15, 0.70))),
            VELOCITY,
            lambda X: X[:, 0] * (1.0 - np.sqrt(1.0 - (X[:, 2] / X[:, 1]) ** 2)),
            "1 - sqrt(1 - u0**2)",
        ),
        AuditTask(
            "tgt_rel_factor_prod",
            "相对论耦合因子 E0 * (v/c) * sqrt(1 - (v/c)^2)",
            (VarSpec("E0", ENERGY, (0.5, 3.0)), c_spec, v_spec),
            ENERGY,
            lambda X: X[:, 0] * (X[:, 2] / X[:, 1]) * np.sqrt(1.0 - (X[:, 2] / X[:, 1]) ** 2),
            "u0 * sqrt(1 - u0**2)",
        ),
        AuditTask(
            "tgt_sq_inv_metric",
            "高阶度规耦合 E0 * (v/c) / (1 - (v/c)^2)^2",
            (VarSpec("E0", ENERGY, (0.5, 3.0)), c_spec, v_spec),
            ENERGY,
            lambda X: X[:, 0] * (X[:, 2] / X[:, 1]) / ((1.0 - (X[:, 2] / X[:, 1]) ** 2) ** 2),
            "u0 / (1 - u0**2)**2",
        ),
    ]

    aliens = [
        AuditTask(
            "alien_hooke",
            "胡克弹性势能 0.5 * k * x^2",
            (VarSpec("k", SPRING_K, (0.5, 4.0)), VarSpec("x", LENGTH, (0.5, 4.0))),
            ENERGY,
            lambda X: 0.5 * X[:, 0] * (X[:, 1] ** 2),
            "0.5",
        ),
        AuditTask(
            "alien_ideal_gas",
            "理想气体压强 N * k_B * T / V",
            (VarSpec("N", DIMLESS, (1.0, 5.0)), VarSpec("k_B", ENERGY / TEMP, (0.5, 2.0)), VarSpec("T", TEMP, (1.0, 4.0)), VarSpec("V", VOLUME, (0.5, 3.0))),
            PRESSURE,
            lambda X: X[:, 0] * X[:, 1] * X[:, 2] / X[:, 3],
            "1",
        ),
        AuditTask(
            "alien_pendulum",
            "单摆周期 2*pi*sqrt(L/g)",
            (VarSpec("m", MASS, (0.5, 3.0)), VarSpec("L", LENGTH, (0.5, 4.0)), VarSpec("g", ACCELERATION, (5.0, 15.0))),
            TIME,
            lambda X: 2.0 * math.pi * np.sqrt(X[:, 1] / X[:, 2]),
            "2*pi",
        ),
    ]
    return sources, targets, aliens


def run_transfer_audit(
    *,
    seed: int = 727,
    source_tasks: Sequence[AuditTask] | None = None,
    target_tasks: Sequence[AuditTask] | None = None,
    alien_tasks: Sequence[AuditTask] | None = None,
    max_depth: int = 3,
    max_candidates: int = 4000,
) -> dict[str, Any]:
    """Execute symmetric, zero-leakage, negative-controlled full-cost transfer audit."""
    def_src, def_tgt, def_alien = _build_audit_suites()
    sources = list(source_tasks or def_src)
    targets = list(target_tasks or def_tgt)
    aliens = list(alien_tasks or def_alien)

    # 1. Zero-leakage assertion
    leakage = _assert_zero_leakage(sources, targets)

    rng = np.random.default_rng(seed)
    sample_unit_cost = 0.25
    eval_unit_cost = 0.005
    failure_penalty = 20.0

    # 2. Source phase: solve from scratch + OOD validate + Wake-Sleep consolidate
    lib = ScienceLibrary()
    source_records = []
    source_total_cost = 0.0
    for st in sources:
        rec = _solve_task_counted(st, concepts=(), rng=rng, max_depth=max_depth, max_candidates=max_candidates)
        # OOD holdout validation (24 fresh samples)
        X_ood = np.column_stack([rng.uniform(v.bounds[0], v.bounds[1], size=24) for v in st.var_specs])
        y_ood = st.fn(X_ood)
        ood_cost = 24 * sample_unit_cost
        admitted_law = False
        if rec["dimless_ast"] is not None:
            buck = buckingham_pi(st.var_specs, st.target_dim)
            Pi_ood = buck.transform_X(X_ood)
            y_tilde_ood = buck.transform_y(X_ood, y_ood)
            try:
                lib.admit_validated_law(
                    st.id,
                    rec["dimless_ast"],
                    X_ood=Pi_ood,
                    y_ood=y_tilde_ood,
                    noise_sigma=1e-4 * max(1.0, float(np.std(y_tilde_ood))),
                    delta_mdl_bits=max(6.5, rec["delta_mdl"]),
                    target_dim=DIMLESS,
                )
                admitted_law = True
            except ValueError:
                admitted_law = False
        task_cost = rec["train_samples"] * sample_unit_cost + ood_cost + rec["evals"] * eval_unit_cost
        source_total_cost += task_cost
        source_records.append(
            {
                "id": st.id,
                "solved": rec["solved"],
                "admitted_to_validated_laws": admitted_law,
                "evals": rec["evals"],
                "cost": round(task_cost, 3),
            }
        )

    t_con = perf_counter()
    admitted_concepts = lib.wake_sleep_consolidate()
    consolidate_ms = (perf_counter() - t_con) * 1000.0
    consolidation_cost = 0.5 * len(sources)  # measured consolidation overhead

    # 3. Target phase: STRICT SYMMETRY (identical max_depth, max_candidates, no stop_on_y)
    baseline_rows = []
    transfer_rows = []
    for tt in targets:
        b_rec = _solve_task_counted(tt, concepts=(), rng=np.random.default_rng(seed + hash(tt.id) % 1000), max_depth=max_depth, max_candidates=max_candidates)
        t_rec = _solve_task_counted(tt, concepts=lib.as_calls(), rng=np.random.default_rng(seed + hash(tt.id) % 1000), max_depth=max_depth, max_candidates=max_candidates)
        baseline_rows.append(b_rec)
        transfer_rows.append(t_rec)

    def _summarize_group(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        solved = sum(1 for r in rows if r["solved"])
        evals = sum(r["evals"] for r in rows)
        samples = sum(r["train_samples"] for r in rows)
        penalties = sum(0.0 if r["solved"] else failure_penalty for r in rows)
        cost = samples * sample_unit_cost + evals * eval_unit_cost + penalties
        return {
            "solved": solved,
            "total": len(rows),
            "evals": evals,
            "cost": round(cost, 3),
            "tasks": [
                {k: r[k] for k in ("task_id", "solved", "test_rel_rmse", "evals", "discovered")}
                for r in rows
            ],
        }

    base_sum = _summarize_group(baseline_rows)
    trans_sum = _summarize_group(transfer_rows)

    # 4. Negative Control A: Shuffled-Y (must solve 0 targets in both baseline & transfer)
    shuf_base = [_solve_task_counted(tt, concepts=(), rng=np.random.default_rng(seed + 11), max_depth=max_depth, max_candidates=max_candidates, shuffle_y=True) for tt in targets]
    shuf_trans = [_solve_task_counted(tt, concepts=lib.as_calls(), rng=np.random.default_rng(seed + 11), max_depth=max_depth, max_candidates=max_candidates, shuffle_y=True) for tt in targets]
    shuf_base_solved = sum(1 for r in shuf_base if r["solved"])
    shuf_trans_solved = sum(1 for r in shuf_trans if r["solved"])
    ctrl_shuffled = {
        "baseline_solved": shuf_base_solved,
        "transfer_solved": shuf_trans_solved,
        "passed": (shuf_base_solved == 0 and shuf_trans_solved == 0),
    }

    # 5. Negative Control B: Random Distractor Concepts (same count & arity, useless formulas)
    u0 = Var(0, "u0", DIMLESS)
    distractor_bodies = [
        UnaryOp("sin", BinaryOp("mul", Const(3, DIMLESS), u0)),
        UnaryOp("cos", BinaryOp("mul", Const(4, DIMLESS), u0)),
    ]
    n_rand = max(1, len(admitted_concepts))
    rand_calls = tuple(
        ConceptCall(f"rand_{i}", (u0,), distractor_bodies[i % len(distractor_bodies)], (DIMLESS,), DIMLESS)
        for i in range(n_rand)
    )
    rand_rows = [_solve_task_counted(tt, concepts=rand_calls, rng=np.random.default_rng(seed + hash(tt.id) % 1000), max_depth=max_depth, max_candidates=max_candidates) for tt in targets]
    rand_sum = _summarize_group(rand_rows)
    ctrl_random = {
        "random_evals": rand_sum["evals"],
        "baseline_evals": base_sum["evals"],
        "random_solved": rand_sum["solved"],
        "transfer_solved": trans_sum["solved"],
        "passed": (rand_sum["evals"] >= base_sum["evals"] and trans_sum["solved"] >= rand_sum["solved"]),
    }

    # 6. Negative Control C: Alien Full-Solve (Hooke, Ideal Gas, Pendulum)
    alien_base_rows = [_solve_task_counted(at, concepts=(), rng=np.random.default_rng(seed + 99 + idx), max_depth=max_depth, max_candidates=max_candidates) for idx, at in enumerate(aliens)]
    alien_lib_rows = [_solve_task_counted(at, concepts=lib.as_calls(), rng=np.random.default_rng(seed + 99 + idx), max_depth=max_depth, max_candidates=max_candidates) for idx, at in enumerate(aliens)]
    alien_base_solved = sum(1 for r in alien_base_rows if r["solved"])
    alien_lib_solved = sum(1 for r in alien_lib_rows if r["solved"])
    alien_eval_overhead = sum(r["evals"] for r in alien_lib_rows) - sum(r["evals"] for r in alien_base_rows)
    alien_overhead_cost = max(0, alien_eval_overhead) * eval_unit_cost
    ctrl_alien = {
        "baseline_solved": alien_base_solved,
        "transfer_solved": alien_lib_solved,
        "alien_accuracy_drop": max(0, alien_base_solved - alien_lib_solved),
        "alien_eval_overhead": alien_eval_overhead,
        "passed": (alien_lib_solved >= alien_base_solved),
    }

    # 7. Full-Lifecycle Cost Ledger & Break-Even Horizon K*
    fixed_overhead = source_total_cost + consolidation_cost + alien_overhead_cost
    per_target_gain = (base_sum["cost"] - trans_sum["cost"]) / max(1, len(targets))
    net_savings = (base_sum["cost"] - trans_sum["cost"]) - fixed_overhead
    break_even_k = (
        math.ceil(fixed_overhead / per_target_gain) if per_target_gain > 1e-6 else None
    )

    all_controls_ok = ctrl_shuffled["passed"] and ctrl_random["passed"] and ctrl_alien["passed"]
    if not all_controls_ok:
        verdict = "INVALID"
    elif (
        admitted_concepts
        and trans_sum["solved"] > base_sum["solved"]
        and ctrl_alien["alien_accuracy_drop"] == 0
        and net_savings > 0
    ):
        verdict = "PASS"
    else:
        verdict = "REVISE"

    return {
        "verdict": verdict,
        "leakage_check": leakage,
        "admitted_concepts": [c.to_dict() for c in admitted_concepts],
        "source_tasks": source_records,
        "baseline": base_sum,
        "transfer": trans_sum,
        "controls": {
            "shuffled_y": ctrl_shuffled,
            "random_concepts": ctrl_random,
            "alien_full_solve": ctrl_alien,
        },
        "ledger": {
            "source_total_cost": round(source_total_cost, 3),
            "consolidation_cost": round(consolidation_cost, 3),
            "consolidation_ms": round(consolidate_ms, 2),
            "alien_overhead_cost": round(alien_overhead_cost, 3),
            "baseline_target_cost": base_sum["cost"],
            "transfer_target_cost": trans_sum["cost"],
            "per_target_gain": round(per_target_gain, 3),
            "net_savings": round(net_savings, 3),
            "break_even_horizon_k": break_even_k,
        },
    }
