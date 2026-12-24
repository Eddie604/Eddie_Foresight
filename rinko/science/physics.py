"""Noisy continuous physics discovery: power-law lock, Pareto-MDL, Weak-SINDy, and SVD conservation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
import math
from time import perf_counter
from typing import Any, Callable, Sequence

import numpy as np
from scipy import integrate, linalg, optimize
import sympy as sp

from .ast_dsl import (
    BinaryOp,
    ConceptCall,
    Const,
    Expr,
    Pow,
    TypedEnumerator,
    UnaryOp,
    Var,
    description_length,
    eval_expr,
    expr_to_str,
    infer_dim,
    to_sympy,
)
from .selector import ConceptSelector
from .units import (
    ACCELERATION,
    AREA,
    CAPACITANCE,
    CHARGE,
    COULOMB_K,
    CURRENT,
    DENSITY,
    DIMLESS,
    Dimension,
    ENERGY,
    FORCE,
    FREQUENCY,
    GRAV_G,
    LENGTH,
    MASS,
    MOMENTUM,
    PRESSURE,
    RESISTANCE,
    SPEED_C,
    SPRING_K,
    TEMP,
    TIME,
    VELOCITY,
    VOLTAGE,
    VOLUME,
    BuckinghamResult,
    MissingConstantWitness,
    VarSpec,
    buckingham_pi,
)


@dataclass(frozen=True, slots=True)
class ParetoPoint:
    formula: str
    dl: float
    mse: float
    mdl_score: float
    r2: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "formula": self.formula,
            "dl": round(self.dl, 3),
            "mse": float(self.mse) if math.isfinite(self.mse) else None,
            "mdl_score": round(self.mdl_score, 3) if math.isfinite(self.mdl_score) else None,
            "r2": round(self.r2, 6),
        }


@dataclass(frozen=True, slots=True)
class PhysicsDiscoveryResult:
    status: str  # Search result internally, independently assessed by ScienceEngine.theorize
    formula: str
    sympy_expr: str
    method: str
    mse: float
    r2: float
    mdl_score: float
    dl: float
    noise_sigma_est: float
    buckingham: BuckinghamResult | None = None
    witness: MissingConstantWitness | None = None
    pareto_frontier: tuple[ParetoPoint, ...] = ()
    extra: dict[str, Any] | None = None
    ast_expr: Expr | None = None
    dimless_ast: Expr | None = None
    delta_mdl_bits: float = 0.0
    evidence: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "evidence": self.evidence or {},
            "formula": self.formula,
            "sympy_expr": self.sympy_expr,
            "method": self.method,
            "mse": float(self.mse) if math.isfinite(self.mse) else None,
            "r2": round(float(self.r2), 6),
            "mdl_score": round(float(self.mdl_score), 3),
            "dl": round(float(self.dl), 3),
            "delta_mdl_bits": round(float(self.delta_mdl_bits), 3),
            "noise_sigma_est": float(self.noise_sigma_est),
            "buckingham": self.buckingham.to_dict() if self.buckingham else None,
            "witness": self.witness.to_dict() if self.witness else None,
            "pareto_frontier": [p.to_dict() for p in self.pareto_frontier],
            "extra": self.extra or {},
        }


def estimate_noise_variance(
    X: np.ndarray, y: np.ndarray, noise_std: float | None = None
) -> float:
    """Estimate irreducible noise variance sigma^2 via nearest-neighbor residuals."""
    if noise_std is not None and noise_std > 0:
        return float(noise_std) ** 2
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    n = len(y_arr)
    if n < 6:
        return max(1e-10, float(np.var(y_arr)) * 1e-4)
    # Normalize columns for distance calculation
    std_x = np.std(X_arr, axis=0)
    std_x = np.where(std_x > 1e-12, std_x, 1.0)
    Xn = X_arr / std_x
    diffs = Xn[:, None, :] - Xn[None, :, :]
    dists = np.sum(diffs * diffs, axis=2)
    np.fill_diagonal(dists, np.inf)
    nn_idx = np.argmin(dists, axis=1)
    # Median absolute nearest-neighbor difference / sqrt(2) * 1.4826
    dy = np.abs(y_arr - y_arr[nn_idx])
    mad = float(np.median(dy)) / math.sqrt(2.0) * 1.4826
    y_var = float(np.var(y_arr))
    return max(1e-10, min(y_var * 0.25, mad * mad))


def mdl_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dl_bits: float,
    sigma2_noise: float,
) -> float:
    """Noise-aware Minimum Description Length score."""
    n = max(1, len(y_true))
    mse = float(np.mean((y_true - y_pred) ** 2))
    eff_mse = max(mse, max(1e-12, sigma2_noise))
    return 0.5 * n * math.log(eff_mse) + math.log(2.0) * dl_bits


def _snap_multiplier(val: float, rel_tol: float = 0.03) -> tuple[float, str, Fraction | None]:
    """Snap dimensionless prefactor to clean rational or pi-multiple if close."""
    if abs(val) < 1e-12:
        return 0.0, "0", Fraction(0)
    sign = -1.0 if val < 0 else 1.0
    av = abs(val)
    # Check small rationals p/q with q <= 8
    f = Fraction(av).limit_denominator(8)
    if abs(float(f) - av) <= rel_tol * max(1.0, av):
        snapped = sign * float(f)
        sf = -f if sign < 0 else f
        lbl = str(sf.numerator) if sf.denominator == 1 else f"({sf})"
        return snapped, lbl, sf
    # Check pi multiples (pi, 2*pi, 4*pi, 1/(2*pi), 1/(4*pi), pi/2, 4*pi/3)
    pi_candidates = [
        (math.pi, "pi"),
        (2.0 * math.pi, "2*pi"),
        (4.0 * math.pi, "4*pi"),
        (0.5 * math.pi, "pi/2"),
        (4.0 * math.pi / 3.0, "4*pi/3"),
        (1.0 / (2.0 * math.pi), "1/(2*pi)"),
        (1.0 / (4.0 * math.pi), "1/(4*pi)"),
        (math.sqrt(2.0), "sqrt(2)"),
    ]
    for pval, plbl in pi_candidates:
        if abs(pval - av) <= rel_tol * pval:
            return sign * pval, ("-" + plbl if sign < 0 else plbl), None
    return val, f"{val:.5g}", None


def _build_power_expr(
    var_specs: Sequence[VarSpec],
    exps: Sequence[Fraction],
    coeff_val: float,
    coeff_sym: str,
    coeff_frac: Fraction | None,
) -> Expr:
    factors: list[Expr] = []
    if coeff_frac is not None:
        if coeff_frac != 1:
            factors.append(Const(coeff_frac, DIMLESS))
    else:
        factors.append(Const(coeff_val, DIMLESS, symbol="pi" if coeff_sym == "pi" else ""))
    for idx, (vs, e) in enumerate(zip(var_specs, exps)):
        if e == 0:
            continue
        v = Var(idx, vs.name, vs.dim)
        if e == 1:
            factors.append(v)
        else:
            factors.append(Pow(v, e))
    if not factors:
        return Const(Fraction(1), DIMLESS)
    cur = factors[0]
    for f in factors[1:]:
        cur = BinaryOp("mul", cur, f)
    return cur


def discover_power_law(
    X: np.ndarray,
    y: np.ndarray,
    var_specs: Sequence[VarSpec],
    target_dim: Dimension,
    *,
    noise_std: float | None = None,
    max_denom: int = 6,
) -> PhysicsDiscoveryResult:
    """Fast log-rational power-law discovery in Buckingham Pi dimensionless coordinates."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    specs = tuple(var_specs)
    buck = buckingham_pi(specs, target_dim)
    sigma2 = estimate_noise_variance(X_arr, y_arr, noise_std)
    sigma = math.sqrt(sigma2)

    if not buck.reachable:
        return PhysicsDiscoveryResult(
            status="MISSING_CONSTANT",
            formula="unreachable",
            sympy_expr="unreachable",
            method="buckingham-pi",
            mse=float("inf"),
            r2=0.0,
            mdl_score=float("inf"),
            dl=0.0,
            noise_sigma_est=sigma,
            buckingham=buck,
            witness=buck.witness,
        )

    Pi = buck.transform_X(X_arr)
    y_tilde = buck.transform_y(X_arr, y_arr)
    scale_vec = buck.scale_factor(X_arr)
    y_var = max(1e-12, float(np.var(y_arr)))
    y_null = np.full_like(y_arr, float(np.mean(y_arr)))
    null_score = mdl_score(y_arr, y_null, dl_bits=2.0, sigma2_noise=sigma2)

    # Case 1: Zero dimensionless Pi coordinates -> y_tilde is constant!
    if buck.n_pi == 0:
        c_raw = float(np.median(y_tilde))
        c_snap, c_lbl, c_frac = _snap_multiplier(c_raw, rel_tol=max(0.025, 3.0 * sigma / max(1e-9, abs(float(np.mean(y_arr))))))
        y_pred_snap = c_snap * scale_vec
        y_pred_raw = c_raw * scale_vec
        mse_snap = float(np.mean((y_arr - y_pred_snap) ** 2))
        mse_raw = float(np.mean((y_arr - y_pred_raw) ** 2))
        use_snap = mse_snap <= max(mse_raw * 1.5, 4.0 * sigma2)
        c_use = c_snap if use_snap else c_raw
        c_sym_use = c_lbl if use_snap else f"{c_raw:.5g}"
        c_frac_use = c_frac if use_snap else None
        y_pred = y_pred_snap if use_snap else y_pred_raw
        mse = mse_snap if use_snap else mse_raw
        r2 = 1.0 - mse / y_var
        if r2 > 0.90 or mse <= 9.0 * sigma2:
            expr = _build_power_expr(specs, buck.particular_u, c_use, c_sym_use, c_frac_use)
            dl = description_length(expr, n_samples=len(y_arr))
            score = mdl_score(y_arr, y_pred, dl, sigma2)
            vnames = [v.name for v in specs]
            sym_s = str(sp.simplify(to_sympy(expr, vnames)))
            return PhysicsDiscoveryResult(
                status="DISCOVERED",
                formula=expr_to_str(expr, vnames),
                sympy_expr=sym_s,
                method="buckingham-pi-constant",
                mse=mse,
                r2=r2,
                mdl_score=score,
                dl=dl,
                noise_sigma_est=sigma,
                buckingham=buck,
                ast_expr=expr,
                dimless_ast=Const(c_frac_use if c_frac_use is not None else c_use, DIMLESS),
                delta_mdl_bits=max(0.0, (null_score - score) / math.log(2.0)),
            )

    # Case 2: Log-linear rational power law on positive Pi & y_tilde
    mask = np.all(Pi > 1e-12, axis=1) & (np.abs(y_tilde) > 1e-12)
    if np.sum(mask) >= max(4, buck.n_pi + 2):
        # Check consistent sign of y_tilde on mask
        signs = np.sign(y_tilde[mask])
        if np.all(signs == signs[0]):
            sign_y = float(signs[0])
            log_pi = np.log(Pi[mask])
            log_y = np.log(np.abs(y_tilde[mask]))
            A = np.column_stack([np.ones(len(log_y)), log_pi])
            beta, *_ = np.linalg.lstsq(A, log_y, rcond=None)
            alphas_raw = beta[1:]
            # Snap exponents to small rationals via continued fractions
            alphas_frac = [Fraction(float(a)).limit_denominator(max_denom) for a in alphas_raw]
            # Snap near-zero exponents to 0
            alphas_frac = [
                Fraction(0) if abs(float(a)) < 0.08 else a for a in alphas_frac
            ]
            # Compute fitted dimensionless monomial
            mon = np.ones(len(y_arr), dtype=float)
            for j, af in enumerate(alphas_frac):
                if af != 0:
                    mon = mon * np.power(np.maximum(Pi[:, j], 1e-15), float(af))
            ratio = y_tilde / np.where(np.abs(mon) > 1e-15, mon, 1.0)
            c_raw = float(np.median(ratio[mask]))
            c_snap, c_lbl, c_frac = _snap_multiplier(
                c_raw, rel_tol=max(0.03, 3.0 * sigma / max(1e-9, float(np.mean(np.abs(y_arr)))))
            )
            y_pred_snap = c_snap * mon * scale_vec
            y_pred_raw = c_raw * mon * scale_vec
            mse_snap = float(np.mean((y_arr - y_pred_snap) ** 2))
            mse_raw = float(np.mean((y_arr - y_pred_raw) ** 2))
            use_snap = mse_snap <= max(mse_raw * 1.5, 4.0 * sigma2)
            y_pred = y_pred_snap if use_snap else y_pred_raw
            mse = mse_snap if use_snap else mse_raw
            r2 = 1.0 - mse / y_var
            if r2 > 0.96 or mse <= 9.0 * sigma2:
                # Lift exponents back to physical variables: u + sum alpha_j * v^(j)
                phys_exps = [u for u in buck.particular_u]
                for af, basis_vec in zip(alphas_frac, buck.nullspace_basis):
                    for i, b in enumerate(basis_vec):
                        phys_exps[i] += af * b
                c_use = c_snap if use_snap else c_raw
                c_sym_use = c_lbl if use_snap else f"{c_raw:.5g}"
                c_frac_use = c_frac if use_snap else None
                expr = _build_power_expr(specs, phys_exps, c_use, c_sym_use, c_frac_use)
                dl = description_length(expr, n_samples=len(y_arr))
                score = mdl_score(y_arr, y_pred, dl, sigma2)
                vnames = [v.name for v in specs]
                return PhysicsDiscoveryResult(
                    status="DISCOVERED",
                    formula=expr_to_str(expr, vnames),
                    sympy_expr=str(sp.simplify(to_sympy(expr, vnames))),
                    method="log-rational-power-law",
                    mse=mse,
                    r2=r2,
                    mdl_score=score,
                    dl=dl,
                    noise_sigma_est=sigma,
                    buckingham=buck,
                    ast_expr=expr,
                    delta_mdl_bits=max(0.0, (null_score - score) / math.log(2.0)),
                )

    return PhysicsDiscoveryResult(
        status="FAILED",
        formula="",
        sympy_expr="",
        method="log-rational-power-law",
        mse=float("inf"),
        r2=0.0,
        mdl_score=float("inf"),
        dl=0.0,
        noise_sigma_est=sigma,
        buckingham=buck,
    )


def _lift_dimless_expr(expr: Expr, buck: BuckinghamResult) -> Expr:
    """Lift a dimensionless AST over Pi_0..Pi_{k-1} back into physical variables."""
    specs = buck.var_specs

    def _pi_expr(j: int) -> Expr:
        vec = buck.nullspace_basis[j]
        parts: list[Expr] = []
        for idx, exp in enumerate(vec):
            if exp == 0:
                continue
            v = Var(idx, specs[idx].name, specs[idx].dim)
            parts.append(v if exp == 1 else Pow(v, Fraction(exp)))
        if not parts:
            return Const(Fraction(1), DIMLESS)
        cur = parts[0]
        for p in parts[1:]:
            cur = BinaryOp("mul", cur, p)
        return cur

    def _sub(node: Expr) -> Expr:
        if isinstance(node, Var):
            return _pi_expr(node.index)
        if isinstance(node, Const):
            return node
        if isinstance(node, UnaryOp):
            return UnaryOp(node.op, _sub(node.child))
        if isinstance(node, BinaryOp):
            return BinaryOp(node.op, _sub(node.left), _sub(node.right))
        if isinstance(node, Pow):
            return Pow(_sub(node.base), node.exponent)
        if isinstance(node, ConceptCall):
            return ConceptCall(
                node.name,
                tuple(_sub(a) for a in node.args),
                node.body,
                node.arg_dims,
                node.out_dim,
            )
        return node

    lifted_dimless = _sub(expr)
    scale_parts: list[Expr] = []
    for idx, exp in enumerate(buck.particular_u):
        if exp == 0:
            continue
        v = Var(idx, specs[idx].name, specs[idx].dim)
        scale_parts.append(v if exp == 1 else Pow(v, exp))
    if not scale_parts:
        return lifted_dimless
    scale_expr = scale_parts[0]
    for p in scale_parts[1:]:
        scale_expr = BinaryOp("mul", scale_expr, p)
    return BinaryOp("mul", scale_expr, lifted_dimless)


def discover_pareto_symbolic(
    X: np.ndarray,
    y: np.ndarray,
    var_specs: Sequence[VarSpec],
    target_dim: Dimension,
    *,
    noise_std: float | None = None,
    concepts: Sequence[ConceptCall] = (),
    learned_concepts: Sequence[Any] = (),
    selective_concepts: bool = True,
    extra_candidates: Sequence[Expr] = (),
    max_depth: int = 3,
    max_candidates: int = 900,
    max_evals: int | None = None,
    timeout_ms: float | None = None,
    mdl_early_stop: bool = True,
    unary_ops: Sequence[str] = ("neg", "inv", "sq", "sqrt", "sin", "cos", "exp", "log"),
    beam_per_dim: int | None = None,
) -> PhysicsDiscoveryResult:
    """Fit models under one evaluation cap and one cooperative wall-clock deadline.

    One power-law proposal, selector probes, extra proposals and both enumerators
    share max_evals. Scoring variants are tracked separately. Native calls in
    progress cannot be interrupted. Never issue a successful result after expiry.
    """
    t_start = perf_counter()
    if max_evals is not None and (isinstance(max_evals, bool) or not isinstance(max_evals, int) or max_evals < 0):
        raise ValueError("max_evals must be a non-negative integer")
    if timeout_ms is not None and (not math.isfinite(timeout_ms) or timeout_ms < 0):
        raise ValueError("timeout_ms must be finite and non-negative")
    deadline = None if timeout_ms is None else t_start + timeout_ms / 1000.0
    # Leave a small finalization window for formatting the best result.
    search_end = None if deadline is None else deadline - min(0.180, timeout_ms / 10000.0)
    power_evals = proposal_evals = enum_evals = probe_evals = model_sel_evals = 0

    def expired() -> bool:
        return search_end is not None and perf_counter() >= search_end

    def remaining() -> int | None:
        if max_evals is None:
            return None
        return max_evals - power_evals - proposal_evals - enum_evals - probe_evals

    def finish(result: PhysicsDiscoveryResult | None = None) -> PhysicsDiscoveryResult:
        now = perf_counter()
        late = deadline is not None and now >= deadline
        extra = {
            **(result.extra if result and result.extra else {}),
            "enumerator_evals": power_evals + probe_evals + proposal_evals + enum_evals,
            "power_law_evals": power_evals,
            "selector_probe_evals": probe_evals,
            "extra_proposal_evals": proposal_evals,
            "model_selection_evals": model_sel_evals,
            "wall_time_ms": round((now - t_start) * 1000, 3),
            "timed_out": late,
        }
        if result is None or late:
            return PhysicsDiscoveryResult(
                status="FAILED", formula="", sympy_expr="",
                method="deadline" if late else "evaluation-budget",
                mse=float("inf"), r2=0.0, mdl_score=float("inf"), dl=0.0,
                noise_sigma_est=0.0, extra=extra,
            )
        return replace(result, extra=extra)

    if max_evals == 0 or expired():
        return finish()
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    specs = tuple(var_specs)
    sigma2 = estimate_noise_variance(X_arr, y_arr, noise_std)
    sigma = math.sqrt(sigma2)
    y_var = max(1e-12, float(np.var(y_arr)))

    # 1. Fast path: power-law lock (also handles MissingConstantWitness)
    if expired():
        return finish()
    power_evals = 1
    fast = discover_power_law(X_arr, y_arr, specs, target_dim, noise_std=noise_std)
    if fast.status == "MISSING_CONSTANT" or expired() or remaining() == 0:
        return finish(fast)
    if fast.status == "DISCOVERED" and fast.mse <= 4.0 * sigma2:
        return finish(fast)

    buck = fast.buckingham or buckingham_pi(specs, target_dim)
    Pi = buck.transform_X(X_arr)
    y_tilde = buck.transform_y(X_arr, y_arr)
    scale_vec = buck.scale_factor(X_arr)
    vnames = [v.name for v in specs]

    # Select only training-relevant concepts when learned_concepts are provided
    probe_evals = 0
    selector_info: dict[str, Any] = {}
    active_calls: tuple[ConceptCall, ...] = tuple(concepts)
    if learned_concepts and selective_concepts and not active_calls and not expired():
        selector = ConceptSelector()
        active_calls, probe_evals, selector_info = selector.select(
            Pi, y_tilde, learned_concepts, max_evals=remaining(), deadline=search_end
        )

    candidates_eval: list[tuple[Expr, bool, float, float, float, float]] = []
    model_sel_evals = 0

    def score_prediction(
        node_expr: Expr, is_pi: bool, pred: np.ndarray, *, allow_scale: bool = True
    ) -> None:
        nonlocal model_sel_evals
        if not np.all(np.isfinite(pred)):
            return
        model_sel_evals += 1
        mse_direct = float(np.mean((y_arr - pred) ** 2))
        dl_base = description_length(node_expr, library_size=len(active_calls), n_samples=len(y_arr))
        s_direct = mdl_score(y_arr, pred, dl_base, sigma2)
        r2_direct = 1.0 - mse_direct / y_var
        candidates_eval.append((node_expr, is_pi, dl_base, mse_direct, s_direct, r2_direct))

        if allow_scale and np.std(pred) > 1e-12:
            denom = float(np.dot(pred, pred))
            if denom > 1e-15:
                c_opt = float(np.dot(pred, y_arr) / denom)
                c_snap, c_lbl, c_frac = _snap_multiplier(c_opt, rel_tol=0.02)
                for c_try, c_sym, c_fr in ((c_snap, c_lbl, c_frac), (c_opt, f"{c_opt:.5g}", None)):
                    if abs(c_try - 1.0) < 1e-6:
                        continue
                    model_sel_evals += 1
                    c_node = Const(c_fr, DIMLESS) if c_fr is not None else Const(c_try, DIMLESS, symbol="pi" if c_sym == "pi" else "")
                    scaled = BinaryOp("mul", c_node, node_expr)
                    pred_s = c_try * pred
                    mse_s = float(np.mean((y_arr - pred_s) ** 2))
                    dl_s = description_length(scaled, library_size=len(active_calls), n_samples=len(y_arr))
                    candidates_eval.append((scaled, is_pi, dl_s, mse_s, mdl_score(y_arr, pred_s, dl_s, sigma2), 1.0 - mse_s / y_var))

    # Score extra proposer candidates directly in physical space
    for ex in extra_candidates:
        if expired() or remaining() == 0:
            break
        try:
            if infer_dim(ex) == target_dim:
                proposal_evals += 1
                score_prediction(ex, False, eval_expr(ex, X_arr), allow_scale=True)
        except Exception:
            pass

    # Enumerate in dimensionless Pi space if n_pi >= 1
    if buck.n_pi >= 1 and not expired() and remaining() != 0:
        pi_dims = [DIMLESS] * buck.n_pi
        pi_enum = TypedEnumerator(
            pi_dims,
            buck.pi_names,
            unary_ops=unary_ops,
            binary_ops=("add", "sub", "mul", "div"),
            constants=(Fraction(1), Fraction(2)),
            concepts=active_calls,
            beam_per_dim=beam_per_dim,
        )

        hit_grace = 0
        found_exact = False

        def _mdl_stop_cb(pe: Expr, val_pi: np.ndarray, _cnt: int) -> bool:
            nonlocal hit_grace, found_exact, model_sel_evals
            # With a deadline, score in the enumeration loop. Otherwise the
            # enumerator could consume the entire deadline ahead of scoring.
            if search_end is not None:
                if expired():
                    return True
                score_prediction(pe, True, val_pi * scale_vec)
            if not mdl_early_stop or not np.all(np.isfinite(val_pi)):
                return False
            pred = val_pi * scale_vec
            model_sel_evals += 1
            mse = float(np.mean((y_arr - pred) ** 2))
            if mse <= max(1e-10, 1.5 * sigma2) and (1.0 - mse / y_var) >= 0.99999:
                found_exact = True
            if found_exact:
                hit_grace += 1
                if hit_grace >= 16:
                    return True
            return False

        pi_exprs, pi_stats, pi_vecs = pi_enum.enumerate(
            Pi,
            target_dim=DIMLESS,
            max_depth=max_depth,
            max_candidates=max_candidates,
            max_evals=remaining(),
            deadline=search_end,
            stop_callback=_mdl_stop_cb if mdl_early_stop or search_end is not None else None,
            return_vectors=True,
        )
        enum_evals += pi_stats.evaluated_count
        for pe in (pi_exprs if search_end is None else ()):
            val_pi = pi_vecs[id(pe)]
            if not np.all(np.isfinite(val_pi)):
                continue
            score_prediction(pe, True, val_pi * scale_vec, allow_scale=True)

    # Also run direct physical enumerator when Buckingham Pi did not reduce dimension
    if (len(specs) <= 4 and not (1 <= buck.n_pi < len(specs))
            and not expired() and remaining() != 0):
        def score_direct(node: Expr, vec: np.ndarray, _count: int) -> bool:
            if expired():
                return True
            score_prediction(node, False, vec)
            return False

        phys_enum = TypedEnumerator(
            [v.dim for v in specs],
            vnames,
            unary_ops=("neg", "inv", "sq", "sqrt", "sin", "cos", "exp"),
            binary_ops=("add", "sub", "mul", "div"),
            constants=(Fraction(1), Fraction(2)),
            concepts=active_calls,
        )
        p_exprs, p_stats, p_vecs = phys_enum.enumerate(
            X_arr,
            target_dim=target_dim,
            max_depth=min(max_depth, 3),
            max_candidates=min(max_candidates, 600),
            max_evals=remaining(),
            deadline=search_end,
            stop_callback=score_direct if search_end is not None else None,
            return_vectors=True,
        )
        enum_evals += p_stats.evaluated_count
        for pe in (p_exprs if search_end is None else ()):
            score_prediction(pe, False, p_vecs[id(pe)], allow_scale=True)

    extra_payload = {
        "selected_concepts": [c.name for c in active_calls],
        "selector_info": selector_info,
    }

    if not candidates_eval:
        return finish(replace(fast, extra=extra_payload))

    bucket_best: dict[int, tuple[Expr, bool, float, float, float, float]] = {}
    for item in candidates_eval:
        b = int(math.ceil(item[2]))
        if b not in bucket_best or item[3] < bucket_best[b][3]:
            bucket_best[b] = item

    def _to_phys_and_dimless(node_e: Expr, is_pi: bool) -> tuple[Expr, Expr | None]:
        if is_pi:
            return _lift_dimless_expr(node_e, buck), node_e
        return node_e, None

    frontier_raw: list[tuple[Expr, float, float, float, float]] = []
    best_mse_so_far = float("inf")
    for b in sorted(bucket_best):
        item = bucket_best[b]
        if item[3] < best_mse_so_far * 0.999:
            phys_e, _ = _to_phys_and_dimless(item[0], item[1])
            frontier_raw.append((phys_e, item[2], item[3], item[4], item[5]))
            best_mse_so_far = item[3]

    pareto_pts = tuple(
        ParetoPoint(
            formula=expr_to_str(it[0], vnames),
            dl=it[1],
            mse=it[2],
            mdl_score=it[3],
            r2=it[4],
        )
        for it in frontier_raw
    )

    winner = min(candidates_eval, key=lambda it: it[4])
    w_raw, w_is_pi, w_dl, w_mse, w_score, w_r2 = winner
    w_expr, w_dimless = _to_phys_and_dimless(w_raw, w_is_pi)
    w_dl_phys = description_length(w_expr, library_size=len(active_calls), n_samples=len(y_arr))
    y_null = np.full_like(y_arr, float(np.mean(y_arr)))
    null_score = mdl_score(y_arr, y_null, dl_bits=2.0, sigma2_noise=sigma2)
    simpler_scores = [it[4] for it in candidates_eval if it[2] < w_dl - 1e-6]
    best_simpler_score = min([*simpler_scores, null_score])
    delta_mdl_bits = max(0.0, (best_simpler_score - w_score) / math.log(2.0))

    if fast.status == "DISCOVERED" and fast.mdl_score <= w_score:
        return finish(replace(fast, pareto_frontier=pareto_pts, extra=extra_payload))

    symbolic = to_sympy(w_expr, vnames)
    return finish(PhysicsDiscoveryResult(
        status="DISCOVERED" if w_r2 > 0.85 or w_mse <= 9.0 * sigma2 else "FAILED",
        formula=expr_to_str(w_expr, vnames),
        sympy_expr=str(symbolic if deadline is not None else sp.simplify(symbolic)),
        method="pareto-mdl-symbolic",
        mse=w_mse,
        r2=w_r2,
        mdl_score=w_score,
        dl=w_dl_phys,
        noise_sigma_est=sigma,
        buckingham=buck,
        pareto_frontier=pareto_pts,
        extra=extra_payload,
        ast_expr=w_expr,
        dimless_ast=w_dimless,
        delta_mdl_bits=delta_mdl_bits,
    ))


# ---------------------------------------------------------------------------
# Weak-SINDy ODE Discovery (No Numerical State Differentiation)
# ---------------------------------------------------------------------------

def _build_ode_library(
    X: np.ndarray, var_names: Sequence[str], *, poly_order: int = 2, include_trig: bool = True
) -> tuple[np.ndarray, list[str]]:
    n, d = X.shape
    cols: list[np.ndarray] = [np.ones(n, dtype=float)]
    names: list[str] = ["1"]

    for i in range(d):
        cols.append(X[:, i])
        names.append(var_names[i])
    if poly_order >= 2:
        for i in range(d):
            for j in range(i, d):
                cols.append(X[:, i] * X[:, j])
                names.append(f"{var_names[i]}^2" if i == j else f"{var_names[i]}*{var_names[j]}")
    if include_trig:
        for i in range(d):
            cols.append(np.sin(X[:, i]))
            names.append(f"sin({var_names[i]})")
            cols.append(np.cos(X[:, i]))
            names.append(f"cos({var_names[i]})")
    return np.column_stack(cols), names


def _stlsq(A: np.ndarray, b: np.ndarray, threshold: float, n_iter: int = 8) -> np.ndarray:
    """Normalized Sequential Thresholded Least Squares."""
    col_norms = np.linalg.norm(A, axis=0)
    col_norms = np.where(col_norms > 1e-12, col_norms, 1.0)
    An = A / col_norms
    xi_n, *_ = np.linalg.lstsq(An, b, rcond=None)
    for _ in range(n_iter):
        small = np.abs(xi_n) < threshold
        xi_n[small] = 0.0
        big = ~small
        if not np.any(big):
            break
        xi_n[big], *_ = np.linalg.lstsq(An[:, big], b, rcond=None)
    return xi_n / col_norms


def discover_ode_weak_sindy(
    t: np.ndarray,
    X: np.ndarray,
    var_names: Sequence[str],
    *,
    poly_order: int = 2,
    include_trig: bool = True,
    n_windows: int = 24,
) -> dict[str, Any]:
    """Identify nonlinear ODE dx/dt = f(x) from noisy trajectories via Weak-SINDy."""
    t_arr = np.asarray(t, dtype=float)
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    n_pts, dim = X_arr.shape
    Theta, lib_names = _build_ode_library(X_arr, var_names, poly_order=poly_order, include_trig=include_trig)

    t0, t1 = float(t_arr[0]), float(t_arr[-1])
    span = t1 - t0
    win_width = max(span * 0.22, (t1 - t0) / max(4, n_windows // 2))
    centers = np.linspace(t0 + 0.5 * win_width, t1 - 0.5 * win_width, n_windows)

    A_rows: list[np.ndarray] = []
    B_rows: list[np.ndarray] = []
    for c in centers:
        a = max(t0, c - 0.5 * win_width)
        b = min(t1, c + 0.5 * win_width)
        mask = (t_arr >= a) & (t_arr <= b)
        if np.sum(mask) < 8:
            continue
        tw = t_arr[mask]
        mid = 0.5 * (a + b)
        half = max(1e-9, 0.5 * (b - a))
        u = (tw - mid) / half  # in [-1, 1]
        # C^3 compactly supported bump phi(u) = (1 - u^2)^4, dphi/dt = (1/half) * (-8*u*(1 - u^2)^3)
        phi = (1.0 - u * u) ** 4
        dphi = (-8.0 * u * ((1.0 - u * u) ** 3)) / half

        # Weak form: -int x(t) * dphi(t) dt = sum xi_j * int theta_j(x(t)) * phi(t) dt
        lhs = -integrate.trapezoid(X_arr[mask] * dphi[:, None], tw, axis=0)
        rhs = integrate.trapezoid(Theta[mask] * phi[:, None], tw, axis=0)
        B_rows.append(lhs)
        A_rows.append(rhs)

    A_weak = np.asarray(A_rows, dtype=float)
    B_weak = np.asarray(B_rows, dtype=float)

    equations: dict[str, dict[str, Any]] = {}
    for d in range(dim):
        b_vec = B_weak[:, d]
        b_norm = max(1e-12, float(np.linalg.norm(b_vec)))
        best_xi = None
        best_bic = float("inf")
        for thr_rel in (0.01, 0.03, 0.05, 0.08, 0.12, 0.18):
            xi = _stlsq(A_weak, b_vec, threshold=thr_rel * b_norm)
            res = b_vec - A_weak @ xi
            mse = max(1e-18, float(np.mean(res * res)))
            k_nnz = int(np.sum(np.abs(xi) > 1e-9))
            bic = len(b_vec) * math.log(mse) + k_nnz * math.log(max(2, len(b_vec))) * 1.5
            if k_nnz > 0 and bic < best_bic:
                best_bic = bic
                best_xi = xi
        if best_xi is None:
            best_xi = _stlsq(A_weak, b_vec, threshold=0.02 * b_norm)

        terms = []
        coeffs_dict = {}
        for j, coef in enumerate(best_xi):
            if abs(coef) > 1e-6:
                coeffs_dict[lib_names[j]] = round(float(coef), 5)
                terms.append(f"{coef:.4g}*{lib_names[j]}")
        eq_str = f"d({var_names[d]})/dt = " + (" + ".join(terms) if terms else "0")
        equations[var_names[d]] = {
            "equation": eq_str,
            "coefficients": coeffs_dict,
            "weak_r2": round(
                1.0 - float(np.sum((b_vec - A_weak @ best_xi) ** 2)) / max(1e-12, float(np.sum((b_vec - np.mean(b_vec)) ** 2))),
                6,
            ),
        }

    return {
        "method": "weak-sindy",
        "n_windows": len(A_rows),
        "equations": equations,
    }


# ---------------------------------------------------------------------------
# SVD Conservation Law (Invariant) Invention
# ---------------------------------------------------------------------------

def discover_conservation_laws(
    X: np.ndarray,
    X_dot: np.ndarray,
    var_names: Sequence[str],
    *,
    poly_order: int = 2,
    include_trig: bool = True,
    svd_tol: float = 0.05,
) -> dict[str, Any]:
    """Invent conserved quantities C(x) with grad(C).x_dot == 0 via Jacobian-flow SVD."""
    X_arr = np.asarray(X, dtype=float)
    Xd_arr = np.asarray(X_dot, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if Xd_arr.ndim == 1:
        Xd_arr = Xd_arr[:, None]
    n, dim = X_arr.shape

    syms = [sp.Symbol(vn, real=True) for vn in var_names]
    basis_sp: list[sp.Expr] = []
    for i in range(dim):
        basis_sp.append(syms[i])
    if poly_order >= 2:
        for i in range(dim):
            for j in range(i, dim):
                basis_sp.append(syms[i] * syms[j])
    if include_trig:
        for i in range(dim):
            basis_sp.append(sp.cos(syms[i]))
            basis_sp.append(sp.sin(syms[i]))

    # Compute exact symbolic gradients d(theta_j)/d(x_k)
    G_cols: list[np.ndarray] = []
    theta_vals: list[np.ndarray] = []
    col_scales: list[float] = []
    for expr in basis_sp:
        fn_val = sp.lambdify(syms, expr, modules=["numpy"])
        args = [X_arr[:, k] for k in range(dim)]
        tv = np.asarray(fn_val(*args), dtype=float)
        if tv.ndim == 0:
            tv = np.full(n, float(tv))
        theta_vals.append(tv)

        flow = np.zeros(n, dtype=float)
        grad_norm_sq = 0.0
        for k in range(dim):
            d_expr = sp.diff(expr, syms[k])
            if d_expr == 0:
                continue
            fn_d = sp.lambdify(syms, d_expr, modules=["numpy"])
            dv = np.asarray(fn_d(*args), dtype=float)
            if dv.ndim == 0:
                dv = np.full(n, float(dv))
            flow += dv * Xd_arr[:, k]
            grad_norm_sq += float(np.mean(dv * dv))
        scale = max(1e-9, math.sqrt(grad_norm_sq))
        col_scales.append(scale)
        G_cols.append(flow / scale)

    G = np.column_stack(G_cols)
    _, svals, Vt = linalg.svd(G, full_matrices=False)
    s_max = max(1e-12, float(svals[0]))

    invariants: list[dict[str, Any]] = []
    Theta_mat = np.column_stack(theta_vals)
    for idx in range(len(svals) - 1, -1, -1):
        ratio = float(svals[idx]) / s_max
        if ratio > svd_tol:
            continue
        w_scaled = Vt[idx]
        w = w_scaled / np.asarray(col_scales)
        # Normalize largest weight to 1.0
        max_j = int(np.argmax(np.abs(w)))
        if abs(w[max_j]) < 1e-9:
            continue
        w = w / w[max_j]
        w = np.where(np.abs(w) < 0.02, 0.0, w)
        C_vals = Theta_mat @ w
        # Must be non-constant across states or non-trivial
        drift = float(np.std(C_vals))
        terms = []
        coeffs = {}
        for j, c in enumerate(w):
            if abs(c) > 1e-6:
                cf = Fraction(float(c)).limit_denominator(12)
                c_use = float(cf) if abs(float(cf) - c) < 0.03 else float(c)
                c_lbl = str(cf) if abs(float(cf) - c) < 0.03 else f"{c:.4g}"
                coeffs[str(basis_sp[j])] = c_use
                terms.append(f"({c_lbl})*{basis_sp[j]}")
        if terms:
            invariants.append(
                {
                    "formula": " + ".join(terms),
                    "singular_ratio": round(ratio, 6),
                    "std_along_trajectory": round(drift, 6),
                    "coefficients": coeffs,
                }
            )

    return {
        "method": "jacobian-flow-svd",
        "singular_values": [round(float(s), 6) for s in svals],
        "invariants": invariants,
    }


# ---------------------------------------------------------------------------
# 22 Feynman Physics Benchmarks & Presets
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class PhysicsBenchmark:
    id: str
    name: str
    var_specs: tuple[VarSpec, ...]
    target_dim: Dimension
    fn: Callable[[np.ndarray], np.ndarray]
    true_formula: str
    kind: str = "algebraic"  # "algebraic" | "missing_constant" | "ode" | "conservation"


def _make_feynman_benchmarks() -> list[PhysicsBenchmark]:
    return [
        PhysicsBenchmark("newton_f", "牛顿第二定律 F = m*a", (VarSpec("m", MASS), VarSpec("a", ACCELERATION)), FORCE, lambda X: X[:, 0] * X[:, 1], "m * a"),
        PhysicsBenchmark("kinetic_e", "经典动能 E = 1/2 * m * v^2", (VarSpec("m", MASS), VarSpec("v", VELOCITY)), ENERGY, lambda X: 0.5 * X[:, 0] * (X[:, 1] ** 2), "(1/2) * m * v^2"),
        PhysicsBenchmark("grav_pe", "重力势能 U = m * g * h", (VarSpec("m", MASS), VarSpec("g", ACCELERATION, (8.0, 12.0)), VarSpec("h", LENGTH)), ENERGY, lambda X: X[:, 0] * X[:, 1] * X[:, 2], "m * g * h"),
        PhysicsBenchmark("hooke_pe", "弹性势能 U = 1/2 * k * x^2", (VarSpec("k", SPRING_K), VarSpec("x", LENGTH)), ENERGY, lambda X: 0.5 * X[:, 0] * (X[:, 1] ** 2), "(1/2) * k * x^2"),
        PhysicsBenchmark("centripetal", "向心力 F = m * v^2 / r", (VarSpec("m", MASS), VarSpec("v", VELOCITY), VarSpec("r", LENGTH)), FORCE, lambda X: X[:, 0] * (X[:, 1] ** 2) / X[:, 2], "m * v^2 / r"),
        PhysicsBenchmark("pendulum_t", "单摆小角度周期 T = 2*pi*sqrt(L/g)", (VarSpec("m", MASS), VarSpec("L", LENGTH), VarSpec("g", ACCELERATION, (5.0, 15.0))), TIME, lambda X: 2.0 * math.pi * np.sqrt(X[:, 1] / X[:, 2]), "2*pi * sqrt(L / g)"),
        PhysicsBenchmark("spring_t", "弹簧振子周期 T = 2*pi*sqrt(m/k)", (VarSpec("m", MASS), VarSpec("k", SPRING_K)), TIME, lambda X: 2.0 * math.pi * np.sqrt(X[:, 0] / X[:, 1]), "2*pi * sqrt(m / k)"),
        PhysicsBenchmark("grav_force", "万有引力 F = G*m1*m2/r^2", (VarSpec("G", GRAV_G, (1.0, 2.0)), VarSpec("m1", MASS), VarSpec("m2", MASS), VarSpec("r", LENGTH)), FORCE, lambda X: X[:, 0] * X[:, 1] * X[:, 2] / (X[:, 3] ** 2), "G * m1 * m2 / r^2"),
        PhysicsBenchmark("escape_v", "逃逸速度 v = sqrt(2*G*M/r)", (VarSpec("G", GRAV_G, (1.0, 2.0)), VarSpec("M", MASS), VarSpec("r", LENGTH)), VELOCITY, lambda X: np.sqrt(2.0 * X[:, 0] * X[:, 1] / X[:, 2]), "sqrt(2 * G * M / r)"),
        PhysicsBenchmark("kepler_t", "开普勒第三定律 T = 2*pi*sqrt(r^3/(G*M))", (VarSpec("G", GRAV_G, (1.0, 2.0)), VarSpec("M", MASS), VarSpec("r", LENGTH)), TIME, lambda X: 2.0 * math.pi * np.sqrt((X[:, 2] ** 3) / (X[:, 0] * X[:, 1])), "2*pi * r^(3/2) / sqrt(G * M)"),
        PhysicsBenchmark("hydrostatic", "流体静压强 P = rho * g * h", (VarSpec("rho", DENSITY), VarSpec("g", ACCELERATION, (8.0, 12.0)), VarSpec("h", LENGTH)), PRESSURE, lambda X: X[:, 0] * X[:, 1] * X[:, 2], "rho * g * h"),
        PhysicsBenchmark("ohm_power", "焦耳热功率 P = I^2 * R", (VarSpec("I", CURRENT), VarSpec("R", RESISTANCE)), ENERGY / TIME, lambda X: (X[:, 0] ** 2) * X[:, 1], "I^2 * R"),
        PhysicsBenchmark("cap_energy", "电容储能 E = 1/2 * C * V^2", (VarSpec("C", CAPACITANCE), VarSpec("V", VOLTAGE)), ENERGY, lambda X: 0.5 * X[:, 0] * (X[:, 1] ** 2), "(1/2) * C * V^2"),
        PhysicsBenchmark("coulomb_f", "库仑力 F = k_e * q1 * q2 / r^2", (VarSpec("k_e", COULOMB_K, (1.0, 2.0)), VarSpec("q1", CHARGE), VarSpec("q2", CHARGE), VarSpec("r", LENGTH)), FORCE, lambda X: X[:, 0] * X[:, 1] * X[:, 2] / (X[:, 3] ** 2), "k_e * q1 * q2 / r^2"),
        PhysicsBenchmark("doppler_shift", "相对论/声学频率比 f = f0 / (1 - v/c)", (VarSpec("f0", FREQUENCY), VarSpec("v", VELOCITY, (0.1, 0.6)), VarSpec("c", SPEED_C, (1.0, 1.5))), FREQUENCY, lambda X: X[:, 0] / (1.0 - X[:, 1] / X[:, 2]), "f0 / (1 - v/c)"),
        PhysicsBenchmark("lorentz_ke", "相对论动能 K = m*c^2*(1/sqrt(1-(v/c)^2)-1)", (VarSpec("m", MASS), VarSpec("v", VELOCITY, (0.1, 0.8)), VarSpec("c", SPEED_C, (1.0, 1.5))), ENERGY, lambda X: X[:, 0] * (X[:, 2] ** 2) * (1.0 / np.sqrt(1.0 - (X[:, 1] / X[:, 2]) ** 2) - 1.0), "m*c^2*(gamma - 1)"),
        PhysicsBenchmark("ideal_gas_p", "理想气体压强 P = n*k_B*T/V", (VarSpec("N", DIMLESS, (1.0, 5.0)), VarSpec("k_B", ENERGY / TEMP, (1.0, 2.0)), VarSpec("T", TEMP), VarSpec("V", VOLUME)), PRESSURE, lambda X: X[:, 0] * X[:, 1] * X[:, 2] / X[:, 3], "N * k_B * T / V"),
        PhysicsBenchmark("wave_speed", "弦波速度 v = sqrt(T_tension / mu)", (VarSpec("F", FORCE), VarSpec("mu", MASS / LENGTH)), VELOCITY, lambda X: np.sqrt(X[:, 0] / X[:, 1]), "sqrt(F / mu)"),
        PhysicsBenchmark("reynolds", "管道压降标度 dP ~ rho * v^2", (VarSpec("rho", DENSITY), VarSpec("v", VELOCITY)), PRESSURE, lambda X: 0.5 * X[:, 0] * (X[:, 1] ** 2), "(1/2) * rho * v^2"),
        PhysicsBenchmark("momentum", "线性动量 p = m * v", (VarSpec("m", MASS), VarSpec("v", VELOCITY)), MOMENTUM, lambda X: X[:, 0] * X[:, 1], "m * v"),
        PhysicsBenchmark("sphere_area", "球表面积 A = 4*pi*r^2", (VarSpec("r", LENGTH),), AREA, lambda X: 4.0 * math.pi * (X[:, 0] ** 2), "4*pi * r^2"),
        PhysicsBenchmark("sphere_vol", "球体积 V = 4/3 * pi * r^3", (VarSpec("r", LENGTH),), VOLUME, lambda X: (4.0 / 3.0) * math.pi * (X[:, 0] ** 3), "(4*pi/3) * r^3"),
    ]


FEYNMAN_BENCHMARKS: list[PhysicsBenchmark] = _make_feynman_benchmarks()
FEYNMAN_MAP: dict[str, PhysicsBenchmark] = {b.id: b for b in FEYNMAN_BENCHMARKS}


def sample_benchmark_data(
    bench: PhysicsBenchmark, n_samples: int = 32, noise_std: float = 0.01, seed: int = 727
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cols = [rng.uniform(vs.bounds[0], vs.bounds[1], size=n_samples) for vs in bench.var_specs]
    X = np.column_stack(cols)
    y_clean = bench.fn(X)
    scale = max(1e-6, float(np.std(y_clean)))
    y = y_clean + rng.normal(0.0, noise_std * scale, size=n_samples)
    return X, y


def run_pendulum_ode_demo(noise_std: float = 0.01, seed: int = 727) -> dict[str, Any]:
    """Simulate noisy large-angle pendulum and recover d(theta)/dt=omega, d(omega)/dt=-(g/L)sin(theta) + energy."""
    g_over_L = 9.81 / 1.5
    t_eval = np.linspace(0.0, 6.0, 240)

    def rhs(_t: float, state: Sequence[float]) -> list[float]:
        th, om = state
        return [om, -g_over_L * math.sin(th)]

    sol = integrate.solve_ivp(rhs, (0.0, 6.0), [1.1, 0.0], t_eval=t_eval, rtol=1e-9, atol=1e-11)
    rng = np.random.default_rng(seed)
    X_clean = sol.y.T
    X_noisy = X_clean + rng.normal(0.0, noise_std, size=X_clean.shape)
    ode_res = discover_ode_weak_sindy(t_eval, X_noisy, ["theta", "omega"], poly_order=2, include_trig=True)

    # Also test SVD conservation law on clean/lightly smoothed flow
    X_dot = np.column_stack([X_clean[:, 1], -g_over_L * np.sin(X_clean[:, 0])])
    cons_res = discover_conservation_laws(X_clean, X_dot, ["theta", "omega"], poly_order=2, include_trig=True)
    return {
        "true_ode": {"theta": "omega", "omega": f"-{g_over_L:.4f}*sin(theta)"},
        "weak_sindy": ode_res,
        "conservation": cons_res,
    }


def run_missing_constant_demo() -> dict[str, Any]:
    """Demonstrate MissingConstantWitness when G is omitted from orbital period variables."""
    specs = (VarSpec("M", MASS), VarSpec("r", LENGTH))
    X = np.array([[1.0, 1.0], [2.0, 2.0]])
    y = np.array([1.0, 2.0])
    res = discover_power_law(X, y, specs, TIME)
    return res.to_dict()
