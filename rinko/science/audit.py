"""Clean-slate, deterministic, zero-leakage, multi-pricing transfer & external blind audit."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from time import perf_counter
from typing import Any, Callable, Sequence

import numpy as np
import sympy as sp

from .ast_dsl import BinaryOp, ConceptCall, Const, Expr, UnaryOp, Var, eval_expr
from .ledger import ResourceAccount, compare_ledgers_multi_pricing, score_account
from .library import LearnedConcept, ScienceLibrary
from .math_engine import prove_algebraic_identity
from .physics import discover_pareto_symbolic
from .selector import evaluate_concept_causal_contributions
from .units import (
    ACCELERATION,
    CHARGE,
    COULOMB_K,
    DIMLESS,
    ENERGY,
    FORCE,
    FREQUENCY,
    LENGTH,
    MASS,
    PRESSURE,
    RESISTANCE,
    SPEED_C,
    SPRING_K,
    TEMP,
    TIME,
    VELOCITY,
    VOLTAGE,
    VOLUME,
    Dimension,
    VarSpec,
    buckingham_pi,
)


def stable_seed(base_seed: int, tag: str) -> int:
    """Process-independent deterministic 32-bit seed derived via SHA-256 (immune to PYTHONHASHSEED)."""
    digest = hashlib.sha256(f"{int(base_seed)}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def dataset_fingerprint(X: np.ndarray, y: np.ndarray) -> str:
    """Deterministic SHA-256 fingerprint of sampled (X, y) arrays."""
    Xa = np.round(np.asarray(X, dtype=np.float64), 10)
    ya = np.round(np.asarray(y, dtype=np.float64), 10)
    h = hashlib.sha256()
    h.update(Xa.tobytes())
    h.update(ya.tobytes())
    return h.hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class AuditTask:
    id: str
    name: str
    var_specs: tuple[VarSpec, ...]
    target_dim: Dimension
    fn: Callable[[np.ndarray], np.ndarray]
    dimless_sympy: str
    ood_bounds: tuple[tuple[float, float], ...] | None = None
    family: str = "general"


def _canon_sympy_str(expr_str: str) -> str:
    return str(sp.simplify(sp.sympify(expr_str)))


def _assert_zero_leakage(source_tasks: Sequence[AuditTask], target_tasks: Sequence[AuditTask]) -> dict[str, Any]:
    s_canons = {_canon_sympy_str(t.dimless_sympy) for t in source_tasks}
    t_canons = {_canon_sympy_str(t.dimless_sympy) for t in target_tasks}
    overlap = s_canons.intersection(t_canons)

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


def _sample_from_bounds(
    rng: np.random.Generator,
    bounds_list: Sequence[tuple[float, float]],
    n_samples: int,
) -> np.ndarray:
    return np.column_stack([rng.uniform(lo, hi, size=n_samples) for lo, hi in bounds_list])


def _solve_task_counted(
    task: AuditTask,
    *,
    concepts: Sequence[ConceptCall] = (),
    learned_concepts: Sequence[LearnedConcept] = (),
    selective_concepts: bool = True,
    base_seed: int,
    seed_tag: str,
    max_depth: int = 3,
    max_candidates: int = 4000,
    beam_per_dim: int = 35,
    max_evals: int | None = None,
    timeout_ms: float | None = None,
    mdl_early_stop: bool = True,
    shuffle_y: bool = False,
) -> dict[str, Any]:
    task_seed = stable_seed(base_seed, seed_tag)
    rng = np.random.default_rng(task_seed)

    n_train = 24
    n_test = 24
    train_bounds = [v.bounds for v in task.var_specs]
    test_bounds = list(task.ood_bounds) if task.ood_bounds is not None else train_bounds

    X_train = _sample_from_bounds(rng, train_bounds, n_train)
    y_train = task.fn(X_train)
    if shuffle_y:
        y_train = rng.permutation(y_train)

    X_test = _sample_from_bounds(rng, test_bounds, n_test)
    y_test = task.fn(X_test)

    t0 = perf_counter()
    res = discover_pareto_symbolic(
        X_train,
        y_train,
        task.var_specs,
        task.target_dim,
        noise_std=1e-5 * max(1.0, float(np.std(y_train))),
        concepts=concepts,
        learned_concepts=learned_concepts,
        selective_concepts=selective_concepts,
        max_depth=max_depth,
        max_candidates=max_candidates,
        max_evals=max_evals,
        timeout_ms=timeout_ms,
        mdl_early_stop=mdl_early_stop,
        unary_ops=("neg", "inv", "sq", "sqrt"),
        beam_per_dim=beam_per_dim,
    )
    elapsed_ms = (perf_counter() - t0) * 1000.0
    extra = res.extra or {}
    evals_used = int(extra.get("enumerator_evals", 0))
    model_sel_evals = int(extra.get("model_selection_evals", 0))
    selected_concepts = list(extra.get("selected_concepts", []))

    rel_rmse = float("inf")
    if res.status == "DISCOVERED" and res.ast_expr is not None:
        pred_test = eval_expr(res.ast_expr, X_test)
        if np.all(np.isfinite(pred_test)):
            rmse = float(np.sqrt(np.mean((y_test - pred_test) ** 2)))
            rel_rmse = rmse / max(1e-9, float(np.std(y_test)))

    solved = bool(np.isfinite(rel_rmse) and rel_rmse < 1e-3)
    account = ResourceAccount(
        wall_time_ms=elapsed_ms,
        candidate_evals=evals_used,
        experiment_samples=n_train,
        model_selection_evals=model_sel_evals,
        unsolved_tasks=0 if solved else 1,
    )
    return {
        "task_id": task.id,
        "family": task.family,
        "seed_used": task_seed,
        "train_sha256": dataset_fingerprint(X_train, y_train),
        "test_sha256": dataset_fingerprint(X_test, y_test),
        "solved": solved,
        "test_rel_rmse": round(rel_rmse, 6) if np.isfinite(rel_rmse) else None,
        "evals": evals_used,
        "model_selection_evals": model_sel_evals,
        "selected_concepts": selected_concepts,
        "train_samples": n_train,
        "elapsed_ms": round(elapsed_ms, 2),
        "account": account,
        "discovered": res.sympy_expr if res.status == "DISCOVERED" else None,
        "parsed_expr": res.ast_expr,
        "dimless_ast": res.dimless_ast,
        "delta_mdl": float(res.delta_mdl_bits),
    }


def _build_audit_suites() -> tuple[list[AuditTask], list[AuditTask], list[AuditTask]]:
    v_train = VarSpec("v", VELOCITY, (0.15, 0.55))
    c_train = VarSpec("c", SPEED_C, (1.15, 1.85))
    v_ood = (0.58, 0.85)
    c_ood = (1.02, 1.25)

    r1_train = VarSpec("R1", RESISTANCE, (1.0, 3.0))
    r2_train = VarSpec("R2", RESISTANCE, (0.25, 1.20))
    r1_ood = (0.6, 1.2)
    r2_ood = (1.6, 4.2)

    m1_train = VarSpec("m1", MASS, (1.0, 3.0))
    m2_train = VarSpec("m2", MASS, (0.25, 1.20))
    m1_ood = (0.6, 1.2)
    m2_ood = (1.6, 4.2)

    sources = [
        AuditTask(
            "src_lorentz_poly",
            "洛伦兹度规缩并 E0 * (1 - (v/c)^2)",
            (VarSpec("E0", ENERGY, (0.5, 2.5)), c_train, v_train),
            ENERGY,
            lambda X: X[:, 0] * (1.0 - (X[:, 2] / X[:, 1]) ** 2),
            "1 - u0**2",
            ood_bounds=((2.6, 4.5), c_ood, v_ood),
            family="lorentz_metric",
        ),
        AuditTask(
            "src_length_contraction",
            "洛伦兹长度收缩 L0 * sqrt(1 - (v/c)^2)",
            (VarSpec("L0", LENGTH, (0.5, 2.5)), c_train, v_train),
            LENGTH,
            lambda X: X[:, 0] * np.sqrt(1.0 - (X[:, 2] / X[:, 1]) ** 2),
            "sqrt(1 - u0**2)",
            ood_bounds=((2.6, 4.5), c_ood, v_ood),
            family="lorentz_metric",
        ),
        AuditTask(
            "src_inv_metric",
            "逆度规因子 f0 / (1 - (v/c)^2)",
            (VarSpec("f0", FREQUENCY, (0.5, 2.5)), c_train, v_train),
            FREQUENCY,
            lambda X: X[:, 0] / (1.0 - (X[:, 2] / X[:, 1]) ** 2),
            "1 / (1 - u0**2)",
            ood_bounds=((2.6, 4.5), c_ood, v_ood),
            family="lorentz_metric",
        ),
        AuditTask(
            "src_voltage_divider",
            "分压传输比 V0 * R2 / (R1 + R2)",
            (VarSpec("V0", VOLTAGE, (0.5, 2.5)), r1_train, r2_train),
            VOLTAGE,
            lambda X: X[:, 0] * (X[:, 2] / X[:, 1]) / (1.0 + (X[:, 2] / X[:, 1])),
            "u0 / (1 + u0)",
            ood_bounds=((2.6, 4.5), r1_ood, r2_ood),
            family="harmonic_saturation",
        ),
        AuditTask(
            "src_divider_sq",
            "分压功率耦合 E0 * (R2 / (R1 + R2))^2",
            (VarSpec("E0", ENERGY, (0.5, 2.5)), r1_train, r2_train),
            ENERGY,
            lambda X: X[:, 0] * ((X[:, 2] / X[:, 1]) / (1.0 + (X[:, 2] / X[:, 1]))) ** 2,
            "(u0 / (1 + u0))**2",
            ood_bounds=((2.6, 4.5), r1_ood, r2_ood),
            family="harmonic_saturation",
        ),
        AuditTask(
            "src_inertial_saturation",
            "惯性饱和平方根 L0 * sqrt(m2 / (m1 + m2))",
            (VarSpec("L0", LENGTH, (0.5, 2.5)), m1_train, m2_train),
            LENGTH,
            lambda X: X[:, 0] * np.sqrt((X[:, 2] / X[:, 1]) / (1.0 + (X[:, 2] / X[:, 1]))),
            "sqrt(u0 / (1 + u0))",
            ood_bounds=((2.6, 4.5), m1_ood, m2_ood),
            family="harmonic_saturation",
        ),
    ]

    targets = [
        AuditTask(
            "tgt_time_dilation",
            "时间膨胀 t0 / sqrt(1 - (v/c)^2)",
            (VarSpec("t0", TIME, (0.5, 2.5)), c_train, v_train),
            TIME,
            lambda X: X[:, 0] / np.sqrt(1.0 - (X[:, 2] / X[:, 1]) ** 2),
            "1 / sqrt(1 - u0**2)",
            ood_bounds=((2.6, 4.5), c_ood, v_ood),
            family="lorentz_metric",
        ),
        AuditTask(
            "tgt_waveguide_shift",
            "波导群速度偏移 c * (1 - sqrt(1 - (fc/f)^2))",
            (c_train, VarSpec("f", FREQUENCY, (1.15, 1.85)), VarSpec("fc", FREQUENCY, (0.15, 0.55))),
            VELOCITY,
            lambda X: X[:, 0] * (1.0 - np.sqrt(1.0 - (X[:, 2] / X[:, 1]) ** 2)),
            "1 - sqrt(1 - u0**2)",
            ood_bounds=(c_ood, (1.02, 1.25), (0.58, 0.85)),
            family="lorentz_metric",
        ),
        AuditTask(
            "tgt_rel_factor_prod",
            "相对论耦合因子 E0 * (v/c) * sqrt(1 - (v/c)^2)",
            (VarSpec("E0", ENERGY, (0.5, 2.5)), c_train, v_train),
            ENERGY,
            lambda X: X[:, 0] * (X[:, 2] / X[:, 1]) * np.sqrt(1.0 - (X[:, 2] / X[:, 1]) ** 2),
            "u0 * sqrt(1 - u0**2)",
            ood_bounds=((2.6, 4.5), c_ood, v_ood),
            family="lorentz_metric",
        ),
        AuditTask(
            "tgt_sq_inv_metric",
            "高阶度规耦合 E0 * (v/c) / (1 - (v/c)^2)^2",
            (VarSpec("E0", ENERGY, (0.5, 2.5)), c_train, v_train),
            ENERGY,
            lambda X: X[:, 0] * (X[:, 2] / X[:, 1]) / ((1.0 - (X[:, 2] / X[:, 1]) ** 2) ** 2),
            "u0 / (1 - u0**2)**2",
            ood_bounds=((2.6, 4.5), c_ood, v_ood),
            family="lorentz_metric",
        ),
        AuditTask(
            "tgt_plasma_dispersion",
            "等离子体色散耦合 c * (fc/f)^2 / sqrt(1 - (fc/f)^2)",
            (c_train, VarSpec("f", FREQUENCY, (1.15, 1.85)), VarSpec("fc", FREQUENCY, (0.15, 0.55))),
            VELOCITY,
            lambda X: X[:, 0] * ((X[:, 2] / X[:, 1]) ** 2) / np.sqrt(1.0 - (X[:, 2] / X[:, 1]) ** 2),
            "u0**2 / sqrt(1 - u0**2)",
            ood_bounds=(c_ood, (1.02, 1.25), (0.58, 0.85)),
            family="lorentz_metric",
        ),
        AuditTask(
            "tgt_harmonic_complement_sqrt",
            "补余饱和平方根 L0 * (1 - sqrt(m2 / (m1 + m2)))",
            (VarSpec("L0", LENGTH, (0.5, 2.5)), m1_train, m2_train),
            LENGTH,
            lambda X: X[:, 0] * (1.0 - np.sqrt((X[:, 2] / X[:, 1]) / (1.0 + (X[:, 2] / X[:, 1])))),
            "1 - sqrt(u0 / (1 + u0))",
            ood_bounds=((2.6, 4.5), m1_ood, m2_ood),
            family="harmonic_saturation",
        ),
        AuditTask(
            "tgt_harmonic_offset_sq",
            "偏置饱和功率 E0 * (1 + (R2 / (R1 + R2))^2)",
            (VarSpec("E0", ENERGY, (0.5, 2.5)), r1_train, r2_train),
            ENERGY,
            lambda X: X[:, 0] * (1.0 + ((X[:, 2] / X[:, 1]) / (1.0 + (X[:, 2] / X[:, 1]))) ** 2),
            "1 + (u0 / (1 + u0))**2",
            ood_bounds=((2.6, 4.5), r1_ood, r2_ood),
            family="harmonic_saturation",
        ),
        AuditTask(
            "tgt_harmonic_linear_plus_sq",
            "线性与平方饱和叠加 E0 * (R2/R1 + (R2 / (R1 + R2))^2)",
            (VarSpec("E0", ENERGY, (0.5, 2.5)), r1_train, r2_train),
            ENERGY,
            lambda X: X[:, 0] * ((X[:, 2] / X[:, 1]) + ((X[:, 2] / X[:, 1]) / (1.0 + (X[:, 2] / X[:, 1]))) ** 2),
            "u0 + (u0 / (1 + u0))**2",
            ood_bounds=((2.6, 4.5), r1_ood, r2_ood),
            family="harmonic_saturation",
        ),
        AuditTask(
            "tgt_harmonic_root_plus_sq",
            "根号与平方饱和叠加 E0 * (sqrt(R2/R1) + (R2 / (R1 + R2))^2)",
            (VarSpec("E0", ENERGY, (0.5, 2.5)), r1_train, r2_train),
            ENERGY,
            lambda X: X[:, 0] * (np.sqrt(X[:, 2] / X[:, 1]) + ((X[:, 2] / X[:, 1]) / (1.0 + (X[:, 2] / X[:, 1]))) ** 2),
            "sqrt(u0) + (u0 / (1 + u0))**2",
            ood_bounds=((2.6, 4.5), r1_ood, r2_ood),
            family="harmonic_saturation",
        ),
        AuditTask(
            "tgt_harmonic_mixed_sum",
            "饱和混合和 V0 * (R2/(R1+R2) + sqrt(R2/(R1+R2)))",
            (VarSpec("V0", VOLTAGE, (0.5, 2.5)), r1_train, r2_train),
            VOLTAGE,
            lambda X: X[:, 0] * ((X[:, 2] / X[:, 1]) / (1.0 + (X[:, 2] / X[:, 1])) + np.sqrt((X[:, 2] / X[:, 1]) / (1.0 + (X[:, 2] / X[:, 1])))),
            "u0 / (1 + u0) + sqrt(u0 / (1 + u0))",
            ood_bounds=((2.6, 4.5), r1_ood, r2_ood),
            family="harmonic_saturation",
        ),
        AuditTask(
            "tgt_comp_lorentz_of_harmonic",
            "跨结构复合 E0 * sqrt(1 - (R2 / (R1 + R2))^2)",
            (VarSpec("E0", ENERGY, (0.5, 2.5)), r1_train, r2_train),
            ENERGY,
            lambda X: X[:, 0] * np.sqrt(1.0 - ((X[:, 2] / X[:, 1]) / (1.0 + (X[:, 2] / X[:, 1]))) ** 2),
            "sqrt(1 - (u0 / (1 + u0))**2)",
            ood_bounds=((2.6, 4.5), r1_ood, r2_ood),
            family="cross_family_composition",
        ),
        AuditTask(
            "tgt_comp_harmonic_of_lorentz",
            "跨结构复合 E0 * sqrt(1-(v/c)^2) / (1 + sqrt(1-(v/c)^2))",
            (VarSpec("E0", ENERGY, (0.5, 2.5)), c_train, v_train),
            ENERGY,
            lambda X: X[:, 0] * np.sqrt(1.0 - (X[:, 2] / X[:, 1]) ** 2) / (1.0 + np.sqrt(1.0 - (X[:, 2] / X[:, 1]) ** 2)),
            "sqrt(1 - u0**2) / (1 + sqrt(1 - u0**2))",
            ood_bounds=((2.6, 4.5), c_ood, v_ood),
            family="cross_family_composition",
        ),
    ]

    aliens = [
        AuditTask(
            "alien_hooke",
            "胡克弹性势能 0.5 * k * x^2",
            (VarSpec("k", SPRING_K, (0.5, 3.0)), VarSpec("x", LENGTH, (0.5, 3.0))),
            ENERGY,
            lambda X: 0.5 * X[:, 0] * (X[:, 1] ** 2),
            "0.5",
            ood_bounds=((3.5, 6.0), (3.5, 6.0)),
            family="alien_mechanics",
        ),
        AuditTask(
            "alien_ideal_gas",
            "理想气体压强 N * k_B * T / V",
            (VarSpec("N", DIMLESS, (1.0, 4.0)), VarSpec("k_B", ENERGY / TEMP, (0.5, 1.5)), VarSpec("T", TEMP, (1.0, 3.0)), VarSpec("V", VOLUME, (0.8, 2.5))),
            PRESSURE,
            lambda X: X[:, 0] * X[:, 1] * X[:, 2] / X[:, 3],
            "1",
            ood_bounds=((4.5, 8.0), (1.6, 3.0), (3.5, 6.0), (2.6, 5.0)),
            family="alien_thermo",
        ),
        AuditTask(
            "alien_pendulum",
            "单摆周期 2*pi*sqrt(L/g)",
            (VarSpec("m", MASS, (0.5, 2.5)), VarSpec("L", LENGTH, (0.5, 3.0)), VarSpec("g", ACCELERATION, (5.0, 12.0))),
            TIME,
            lambda X: 2.0 * math.pi * np.sqrt(X[:, 1] / X[:, 2]),
            "2*pi",
            ood_bounds=((2.8, 5.0), (3.5, 7.0), (13.0, 22.0)),
            family="alien_mechanics",
        ),
        AuditTask(
            "alien_coulomb",
            "库仑静电力 k_e * q1 * q2 / r^2",
            (VarSpec("k_e", COULOMB_K, (1.0, 3.0)), VarSpec("q1", CHARGE, (0.5, 2.0)), VarSpec("q2", CHARGE, (0.5, 2.0)), VarSpec("r", LENGTH, (1.0, 3.0))),
            FORCE,
            lambda X: X[:, 0] * X[:, 1] * X[:, 2] / (X[:, 3] ** 2),
            "1",
            ood_bounds=((3.5, 6.0), (2.5, 5.0), (2.5, 5.0), (3.5, 7.0)),
            family="alien_em",
        ),
    ]
    return sources, targets, aliens


def _run_ood_regime_breakdown_control(seed: int) -> dict[str, Any]:
    """Negative Control D: Verify low-velocity Taylor law passes IID holdout yet FAILS extrapolated OOD."""
    rng = np.random.default_rng(stable_seed(seed, "ctrl_ood_breakdown"))
    specs = (VarSpec("E0", ENERGY, (0.5, 2.5)), VarSpec("c", SPEED_C, (1.2, 1.8)), VarSpec("v", VELOCITY, (0.02, 0.12)))

    def true_fn(X: np.ndarray) -> np.ndarray:
        return X[:, 0] * np.sqrt(1.0 - (X[:, 2] / X[:, 1]) ** 2)

    u0 = Var(0, "u0", DIMLESS)
    taylor_dimless = BinaryOp("sub", Const(1, DIMLESS), BinaryOp("mul", Const(0.5, DIMLESS), UnaryOp("sq", u0)))
    buck = buckingham_pi(specs, ENERGY)

    X_iid = _sample_from_bounds(rng, [v.bounds for v in specs], 24)
    y_iid = true_fn(X_iid)
    Pi_iid = buck.transform_X(X_iid)
    yt_iid = buck.transform_y(X_iid, y_iid)
    pred_iid = eval_expr(taylor_dimless, Pi_iid)
    mse_iid = float(np.mean((yt_iid - pred_iid) ** 2))

    X_extrap = _sample_from_bounds(rng, [(2.5, 4.5), (1.02, 1.25), (0.65, 0.86)], 24)
    y_extrap = true_fn(X_extrap)
    Pi_extrap = buck.transform_X(X_extrap)
    yt_extrap = buck.transform_y(X_extrap, y_extrap)

    lib_test = ScienceLibrary()
    rejected_extrap = False
    try:
        lib_test.admit_validated_law(
            "taylor_approx",
            taylor_dimless,
            X_ood=Pi_extrap,
            y_ood=yt_extrap,
            noise_sigma=1e-3,
            delta_mdl_bits=10.0,
            target_dim=DIMLESS,
        )
    except ValueError:
        rejected_extrap = True

    return {
        "iid_mse": round(mse_iid, 9),
        "extrapolated_ood_rejected": rejected_extrap,
        "passed": bool(mse_iid < 1e-4 and rejected_extrap and len(lib_test.validated_laws) == 0),
    }


def _aggregate_account(rows: Sequence[dict[str, Any]]) -> ResourceAccount:
    acc = ResourceAccount()
    for r in rows:
        acc = acc + r["account"]
    return acc


def run_external_blind_benchmark(*, seed: int = 1024, library: ScienceLibrary | None = None) -> dict[str, Any]:
    """Frozen external scientific & mathematical benchmark suite (zero hyperparameter tuning)."""
    # Use a library consolidated from the default source suite if none provided
    if library is None:
        sources, _, _ = _build_audit_suites()
        library = ScienceLibrary()
        for st in sources:
            rec = _solve_task_counted(st, base_seed=seed, seed_tag=f"ext_src:{st.id}")
            ood_rng = np.random.default_rng(stable_seed(seed, f"ext_ood:{st.id}"))
            ood_b = list(st.ood_bounds) if st.ood_bounds else [v.bounds for v in st.var_specs]
            X_ood = _sample_from_bounds(ood_rng, ood_b, 24)
            y_ood = st.fn(X_ood)
            if rec["dimless_ast"] is not None:
                buck = buckingham_pi(st.var_specs, st.target_dim)
                try:
                    library.admit_validated_law(
                        st.id,
                        rec["dimless_ast"],
                        X_ood=buck.transform_X(X_ood),
                        y_ood=buck.transform_y(X_ood, y_ood),
                        noise_sigma=1e-4 * max(1.0, float(np.std(buck.transform_y(X_ood, y_ood)))),
                        delta_mdl_bits=rec["delta_mdl"],
                        target_dim=DIMLESS,
                    )
                except ValueError:
                    pass
        library.wake_sleep_consolidate()

    ext_tasks = [
        AuditTask(
            "ext_acoustic_mach",
            "声学马赫锥因子 L0 * sqrt(1 - (cs / v)^2)",
            (VarSpec("L0", LENGTH, (0.5, 2.5)), VarSpec("v", VELOCITY, (1.2, 1.9)), VarSpec("cs", VELOCITY, (0.2, 0.6))),
            LENGTH,
            lambda X: X[:, 0] * np.sqrt(1.0 - (X[:, 2] / X[:, 1]) ** 2),
            "sqrt(1 - u0**2)",
            ood_bounds=((2.6, 4.0), (1.05, 1.25), (0.60, 0.85)),
            family="external_acoustics",
        ),
        AuditTask(
            "ext_langmuir_adsorption",
            "Langmuir 等温吸附互补率 E0 * (1 - p / (p0 + p))",
            (VarSpec("E0", ENERGY, (0.5, 2.5)), VarSpec("p0", PRESSURE, (1.0, 2.5)), VarSpec("p", PRESSURE, (0.3, 1.2))),
            ENERGY,
            lambda X: X[:, 0] * (1.0 - (X[:, 2] / X[:, 1]) / (1.0 + (X[:, 2] / X[:, 1]))),
            "1 - u0 / (1 + u0)",
            ood_bounds=((2.6, 4.0), (0.6, 1.1), (1.5, 3.8)),
            family="external_chemistry",
        ),
        AuditTask(
            "ext_waveguide_impedance",
            "波导阻抗 E0 / sqrt(1 - (fc / f)^2)",
            (VarSpec("E0", ENERGY, (0.5, 2.5)), VarSpec("f", FREQUENCY, (1.2, 1.9)), VarSpec("fc", FREQUENCY, (0.2, 0.6))),
            ENERGY,
            lambda X: X[:, 0] / np.sqrt(1.0 - (X[:, 2] / X[:, 1]) ** 2),
            "1 / sqrt(1 - u0**2)",
            ood_bounds=((2.6, 4.0), (1.05, 1.25), (0.60, 0.85)),
            family="external_em",
        ),
        AuditTask(
            "ext_michaelis_hill2",
            "Hill-2 酶动力学饱和 V0 * S^2 / (K^2 + S^2)",
            (VarSpec("V0", VOLTAGE, (0.5, 2.5)), VarSpec("K", MASS, (1.0, 2.5)), VarSpec("S", MASS, (0.3, 1.2))),
            VOLTAGE,
            lambda X: X[:, 0] * ((X[:, 2] / X[:, 1]) ** 2) / (1.0 + (X[:, 2] / X[:, 1]) ** 2),
            "u0**2 / (1 + u0**2)",
            ood_bounds=((2.6, 4.0), (0.6, 1.1), (1.5, 3.8)),
            family="external_biochemistry",
        ),
    ]

    rows = [
        _solve_task_counted(
            et,
            learned_concepts=library.concepts,
            selective_concepts=True,
            base_seed=seed,
            seed_tag=f"ext_eval:{et.id}",
        )
        for et in ext_tasks
    ]
    math_check = prove_algebraic_identity("(x**2 - 4)/(x - 2)", "x + 2")
    return {
        "seed": seed,
        "physics_solved": sum(1 for r in rows if r["solved"]),
        "physics_total": len(rows),
        "tasks": [{k: r[k] for k in ("task_id", "family", "solved", "evals", "selected_concepts")} for r in rows],
        "math_tcc_status": math_check.status,
        "math_tcc_precondition": math_check.precondition,
    }


def run_transfer_audit(
    *,
    seed: int = 727,
    source_tasks: Sequence[AuditTask] | None = None,
    target_tasks: Sequence[AuditTask] | None = None,
    alien_tasks: Sequence[AuditTask] | None = None,
    max_depth: int = 3,
    max_candidates: int = 4000,
    beam_per_dim: int = 35,
    include_ablations: bool = True,
) -> dict[str, Any]:
    """Execute deterministic, equal-budget, multi-pricing, negative-controlled transfer audit."""
    def_src, def_tgt, def_alien = _build_audit_suites()
    sources = list(source_tasks or def_src)
    targets = list(target_tasks or def_tgt)
    aliens = list(alien_tasks or def_alien)

    leakage = _assert_zero_leakage(sources, targets)

    # 1. Source phase: solve from scratch + extrapolated OOD validate + Wake-Sleep consolidate
    lib = ScienceLibrary()
    source_records = []
    rejected_laws = []
    source_acc = ResourceAccount()

    for st in sources:
        rec = _solve_task_counted(
            st,
            concepts=(),
            base_seed=seed,
            seed_tag=f"src:{st.id}",
            max_depth=max_depth,
            max_candidates=max_candidates,
            beam_per_dim=beam_per_dim,
        )
        ood_rng = np.random.default_rng(stable_seed(seed, f"src_ood:{st.id}"))
        ood_bounds = list(st.ood_bounds) if st.ood_bounds is not None else [v.bounds for v in st.var_specs]
        X_ood = _sample_from_bounds(ood_rng, ood_bounds, 24)
        y_clean = st.fn(X_ood)
        ood_noise_scale = 2e-4 * max(1.0, float(np.std(y_clean)))
        y_ood = y_clean + ood_rng.normal(0.0, ood_noise_scale, size=len(y_clean))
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
                    noise_sigma=max(1e-4, 2e-4 * max(1.0, float(np.std(y_tilde_ood)))),
                    delta_mdl_bits=rec["delta_mdl"],
                    target_dim=DIMLESS,
                )
                admitted_law = True
            except ValueError as exc:
                admitted_law = False
                rejected_laws.append({"id": st.id, "delta_mdl": round(rec["delta_mdl"], 3), "reason": str(exc)})
        row_acc = rec["account"] + ResourceAccount(experiment_samples=24)
        source_acc = source_acc + row_acc
        source_records.append(
            {
                "id": st.id,
                "family": st.family,
                "seed_used": rec["seed_used"],
                "train_sha256": rec["train_sha256"],
                "ood_sha256": dataset_fingerprint(X_ood, y_ood),
                "solved": rec["solved"],
                "delta_mdl_bits": round(rec["delta_mdl"], 3),
                "admitted_to_validated_laws": admitted_law,
                "evals": rec["evals"],
                "cost": round(score_account(row_acc, "balanced_scientific"), 3),
            }
        )

    admitted_concepts = lib.wake_sleep_consolidate()
    con_stats = lib.last_consolidation_stats
    consolidation_acc = ResourceAccount(
        wall_time_ms=float(con_stats.get("elapsed_ms", 0.0)),
        consolidation_ops=int(con_stats.get("subtrees_inspected", 0)) + int(con_stats.get("rewrite_ops", 0)),
    )

    # 2. Target phase: STRICT SYMMETRY + Selective Concept Activation
    def _run_target_pool(
        pool_concepts: Sequence[LearnedConcept] = (),
        *,
        forced_calls: Sequence[ConceptCall] = (),
        selective: bool = True,
        d_max: int = max_depth,
        c_max: int = max_candidates,
        b_dim: int = beam_per_dim,
        max_evals: int | None = None,
        timeout_ms: float | None = None,
        tag_prefix: str = "tgt",
        shuffle_y: bool = False,
    ) -> list[dict[str, Any]]:
        return [
            _solve_task_counted(
                tt,
                concepts=forced_calls,
                learned_concepts=pool_concepts,
                selective_concepts=selective,
                base_seed=seed,
                seed_tag=f"{tag_prefix}:{tt.id}",
                max_depth=d_max,
                max_candidates=c_max,
                beam_per_dim=b_dim,
                max_evals=max_evals,
                timeout_ms=timeout_ms,
                shuffle_y=shuffle_y,
            )
            for tt in targets
        ]

    baseline_rows = _run_target_pool()
    transfer_rows = _run_target_pool(pool_concepts=lib.concepts, selective=True)

    def _summarize_group(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        acc = _aggregate_account(rows)
        solved = sum(1 for r in rows if r["solved"])
        return {
            "solved": solved,
            "total": len(rows),
            "evals": acc.candidate_evals,
            "wall_time_ms": round(acc.wall_time_ms, 2),
            "cost": round(score_account(acc, "balanced_scientific"), 3),
            "account": acc.to_dict(),
            "tasks": [
                {
                    k: r[k]
                    for k in (
                        "task_id",
                        "family",
                        "seed_used",
                        "train_sha256",
                        "test_sha256",
                        "solved",
                        "test_rel_rmse",
                        "evals",
                        "selected_concepts",
                        "discovered",
                    )
                }
                for r in rows
            ],
        }

    base_sum = _summarize_group(baseline_rows)
    trans_sum = _summarize_group(transfer_rows)

    # 3. Negative Controls A-D
    shuf_base = _run_target_pool(tag_prefix="shuf", shuffle_y=True)
    shuf_trans = _run_target_pool(pool_concepts=lib.concepts, selective=True, tag_prefix="shuf", shuffle_y=True)
    shuf_base_solved = sum(1 for r in shuf_base if r["solved"])
    shuf_trans_solved = sum(1 for r in shuf_trans if r["solved"])
    ctrl_shuffled = {
        "baseline_solved": shuf_base_solved,
        "transfer_solved": shuf_trans_solved,
        "passed": (shuf_base_solved == 0 and shuf_trans_solved == 0),
    }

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
    rand_rows = _run_target_pool(forced_calls=rand_calls, selective=False)
    rand_sum = _summarize_group(rand_rows)
    ctrl_random = {
        "random_evals": rand_sum["evals"],
        "baseline_evals": base_sum["evals"],
        "random_solved": rand_sum["solved"],
        "transfer_solved": trans_sum["solved"],
        "passed": (rand_sum["solved"] <= trans_sum["solved"] and trans_sum["solved"] > rand_sum["solved"]),
    }

    alien_base_rows = [
        _solve_task_counted(at, base_seed=seed, seed_tag=f"alien:{at.id}", max_depth=max_depth, max_candidates=max_candidates, beam_per_dim=beam_per_dim)
        for at in aliens
    ]
    alien_lib_rows = [
        _solve_task_counted(at, learned_concepts=lib.concepts, selective_concepts=True, base_seed=seed, seed_tag=f"alien:{at.id}", max_depth=max_depth, max_candidates=max_candidates, beam_per_dim=beam_per_dim)
        for at in aliens
    ]
    alien_base_solved = sum(1 for r in alien_base_rows if r["solved"])
    alien_lib_solved = sum(1 for r in alien_lib_rows if r["solved"])
    alien_overhead_acc = ResourceAccount(
        candidate_evals=max(0, sum(r["evals"] for r in alien_lib_rows) - sum(r["evals"] for r in alien_base_rows))
    )
    ctrl_alien = {
        "baseline_solved": alien_base_solved,
        "transfer_solved": alien_lib_solved,
        "alien_accuracy_drop": max(0, alien_base_solved - alien_lib_solved),
        "alien_eval_overhead": alien_overhead_acc.candidate_evals,
        "passed": (alien_lib_solved >= alien_base_solved),
    }

    ctrl_ood_breakdown = _run_ood_regime_breakdown_control(seed)

    # 4. Controlled Equal-Budget & Causal Concept Ablations (7 checks)
    ablations: dict[str, Any] = {}
    causal_report: dict[str, Any] = {}
    if include_ablations:
        eq_eval_base = _summarize_group(_run_target_pool(max_evals=2500))
        eq_eval_trans = _summarize_group(_run_target_pool(pool_concepts=lib.concepts, selective=True, max_evals=2500))
        eq_time_base = _summarize_group(_run_target_pool(timeout_ms=1500.0))
        eq_time_trans = _summarize_group(_run_target_pool(pool_concepts=lib.concepts, selective=True, timeout_ms=1500.0))
        expanded_base = _summarize_group(_run_target_pool(c_max=8000, b_dim=60))

        def _solve_for_causal(c_subset: Sequence[LearnedConcept]) -> dict[str, Any]:
            rws = _run_target_pool(pool_concepts=c_subset, selective=True)
            return {"solved": sum(1 for r in rws if r["solved"]), "evals": sum(r["evals"] for r in rws)}

        causal_report = evaluate_concept_causal_contributions(lib.concepts, targets, _solve_for_causal)
        ablations = {
            "equal_evals_budget": {"cap": 2500, "baseline_solved": eq_eval_base["solved"], "transfer_solved": eq_eval_trans["solved"]},
            "equal_time_budget": {"timeout_ms": 1500.0, "baseline_solved": eq_time_base["solved"], "transfer_solved": eq_time_trans["solved"]},
            "equal_sample_budget": {"n_train": 24, "baseline_solved": base_sum["solved"], "transfer_solved": trans_sum["solved"]},
            "expanded_no_knowledge_baseline": {"max_candidates": 8000, "beam_per_dim": 60, "solved": expanded_base["solved"], "evals": expanded_base["evals"]},
            "causal_concept_attribution": causal_report,
        }

    # 5. Unified Multi-Pricing Ledger & Cumulative Curve
    overhead_acc = source_acc + consolidation_acc + alien_overhead_acc
    base_acc = _aggregate_account(baseline_rows)
    trans_tgt_acc = _aggregate_account(transfer_rows)
    multi_ledger = compare_ledgers_multi_pricing(base_acc, overhead_acc, trans_tgt_acc, len(targets))

    fixed_overhead_cost = score_account(overhead_acc, "balanced_scientific")
    cumulative_net_curve: list[dict[str, Any]] = []
    cum_gross_gain = 0.0
    empirical_break_even_k: int | None = None
    for idx, (b_r, t_r) in enumerate(zip(baseline_rows, transfer_rows), start=1):
        cum_gross_gain += score_account(b_r["account"], "balanced_scientific") - score_account(t_r["account"], "balanced_scientific")
        net_at_k = cum_gross_gain - fixed_overhead_cost
        if empirical_break_even_k is None and net_at_k > 0:
            empirical_break_even_k = idx
        cumulative_net_curve.append(
            {
                "k_targets": idx,
                "task_id": b_r["task_id"],
                "family": b_r["family"],
                "cumulative_gross_gain": round(cum_gross_gain, 3),
                "net_savings": round(net_at_k, 3),
            }
        )

    bal = multi_ledger["pricing_schedules"]["balanced_scientific"]
    all_fps = [
        *[f"{r['id']}:{r['train_sha256']}:{r['ood_sha256']}" for r in source_records],
        *[f"{r['task_id']}:{r['train_sha256']}:{r['test_sha256']}" for r in baseline_rows],
    ]
    repro_digest = hashlib.sha256("|".join(all_fps).encode("utf-8")).hexdigest()[:24]

    all_controls_ok = (
        ctrl_shuffled["passed"]
        and ctrl_random["passed"]
        and ctrl_alien["passed"]
        and ctrl_ood_breakdown["passed"]
    )
    if not all_controls_ok:
        verdict = "INVALID"
    elif (
        admitted_concepts
        and trans_sum["solved"] > base_sum["solved"]
        and ctrl_alien["alien_accuracy_drop"] == 0
        and bal["net_savings"] > 0
        and multi_ledger["pricing_schedules"]["compute_dominant"]["net_savings"] > 0
    ):
        verdict = "PASS"
    else:
        verdict = "REVISE"

    return {
        "verdict": verdict,
        "seed": seed,
        "reproducibility_digest": repro_digest,
        "leakage_check": leakage,
        "admitted_concepts": [c.to_dict() for c in admitted_concepts],
        "rejected_concepts": list(lib.rejected_concepts_log),
        "rejected_laws": rejected_laws,
        "source_tasks": source_records,
        "baseline": base_sum,
        "transfer": trans_sum,
        "controls": {
            "shuffled_y": ctrl_shuffled,
            "random_concepts": ctrl_random,
            "alien_full_solve": ctrl_alien,
            "ood_regime_breakdown": ctrl_ood_breakdown,
        },
        "ablations_and_equal_budget": ablations,
        "unified_ledger": multi_ledger,
        "ledger": {
            "source_total_cost": round(score_account(source_acc, "balanced_scientific"), 3),
            "consolidation_cost": round(score_account(consolidation_acc, "balanced_scientific"), 3),
            "consolidation_ms": round(float(con_stats.get("elapsed_ms", 0.0)), 2),
            "alien_overhead_cost": round(score_account(alien_overhead_acc, "balanced_scientific"), 3),
            "baseline_target_cost": bal["baseline_cost"],
            "transfer_target_cost": bal["transfer_target_cost"],
            "per_target_gain": bal["per_target_gain"],
            "net_savings": bal["net_savings"],
            "break_even_horizon_k": empirical_break_even_k or bal["break_even_horizon_k"],
        },
        "cumulative_net_curve": cumulative_net_curve,
    }
