"""Wake-Sleep anti-unification concept library with epistemic firewall, lifecycle invariant, and validation replay."""

from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from functools import wraps
from graphlib import TopologicalSorter, CycleError
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np
import sympy as sp

from .ast_dsl import (
    BinaryOp,
    ConceptCall,
    Const,
    Expr,
    Pow,
    UnaryOp,
    Var,
    ast_depth,
    ast_size,
    description_length,
    eval_expr,
    expr_from_dict,
    expr_to_dict,
    expr_to_str,
    has_var,
    infer_dim,
    substitute_concept,
    to_sympy,
    used_var_indices,
)
from .math_engine import VALID_STATUSES, Certificate, compute_proof_digest
from .units import DIMLESS, Dimension


MAX_CONCEPTS = 64
MAX_ENTRIES = 256
MAX_AST_DEPTH = 12
MAX_AST_SIZE = 128
MAX_IMPORT_BYTES = 262144


def _validate_ast_bounds(expr: Expr) -> Dimension:
    if ast_depth(expr) > MAX_AST_DEPTH:
        raise ValueError(f"AST depth exceeds MAX_AST_DEPTH ({MAX_AST_DEPTH})")
    if ast_size(expr) > MAX_AST_SIZE:
        raise ValueError(f"AST size exceeds MAX_AST_SIZE ({MAX_AST_SIZE})")
    return infer_dim(expr)


def _unfold_concepts(expr: Expr) -> Expr:
    """Recursively expand all ConceptCall nodes back to primitive AST nodes."""
    if isinstance(expr, ConceptCall):
        return _unfold_concepts(substitute_concept(expr))
    if isinstance(expr, UnaryOp):
        return UnaryOp(expr.op, _unfold_concepts(expr.child))
    if isinstance(expr, BinaryOp):
        return BinaryOp(expr.op, _unfold_concepts(expr.left), _unfold_concepts(expr.right))
    if isinstance(expr, Pow):
        return Pow(_unfold_concepts(expr.base), expr.exponent)
    return expr


def _collect_used_concepts(expr: Expr) -> tuple[str, ...]:
    used: list[str] = []

    def _walk(node: Expr) -> None:
        if isinstance(node, ConceptCall):
            if node.name not in used:
                used.append(node.name)
            for a in node.args:
                _walk(a)
        elif isinstance(node, UnaryOp):
            _walk(node.child)
        elif isinstance(node, BinaryOp):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, Pow):
            _walk(node.base)

    _walk(expr)
    return tuple(sorted(used))


def collect_concept_preconditions(
    expr: Expr, var_names: Sequence[str] | None = None
) -> list[str]:
    """Extract preconditions inherited from ConceptCalls inside expr."""
    pres: list[str] = []

    def _walk(node: Expr) -> None:
        if isinstance(node, ConceptCall):
            arg_strs = [expr_to_str(a, var_names) for a in node.args]
            # Inherit intrinsic division/sqrt preconditions on unfolded concept body
            unfolded = substitute_concept(node)
            s_expr = to_sympy(unfolded, var_names)
            for sub in sp.preorder_traversal(s_expr):
                if isinstance(sub, sp.Pow) and sub.args[1].is_Number:
                    if sub.args[1] < 0:
                        cond = f"({sub.args[0]}) != 0"
                        if cond not in pres:
                            pres.append(cond)
                    elif isinstance(sub.args[1], sp.Rational) and sub.args[1].q % 2 == 0:
                        cond = f"({sub.args[0]}) >= 0"
                        if cond not in pres:
                            pres.append(cond)
            for a in node.args:
                _walk(a)
            _ = arg_strs
        elif isinstance(node, UnaryOp):
            _walk(node.child)
        elif isinstance(node, BinaryOp):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, Pow):
            _walk(node.base)

    _walk(expr)
    return pres


def _verify_certificate_for_expr(
    expr: Expr,
    certificate: Certificate,
    *,
    rhs_expr: Expr | None = None,
    var_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Verify certificate validity, obligation statuses, digest integrity, and proposition correspondence."""
    if not isinstance(certificate, Certificate):
        raise ValueError("certificate must be a Certificate instance")
    if certificate.status not in ("PROVED_UNCONDITIONAL", "PROVED_CONDITIONAL_DOMAIN"):
        raise ValueError(
            f"Cannot admit certificate with status={certificate.status!r} into verified_theorems; "
            "only PROVED_UNCONDITIONAL or PROVED_CONDITIONAL_DOMAIN are accepted."
        )
    if certificate.obligation_status != "PROVED_TRUE":
        raise ValueError(
            f"Cannot admit certificate with obligation_status={certificate.obligation_status!r}"
        )
    if not certificate.obligations or any(ob.get("status") != "PROVED_TRUE" for ob in certificate.obligations):
        raise ValueError("Certificate contains unverified or non-proved obligations")

    expected_digest = compute_proof_digest(
        status=certificate.status,
        obligation_status=certificate.obligation_status,
        proposition_kind=certificate.proposition_kind,
        canonical_lhs=certificate.canonical_lhs,
        canonical_rhs=certificate.canonical_rhs,
        variables=certificate.variables,
        precondition=certificate.precondition,
        obligations=certificate.obligations,
        engine=certificate.engine,
        is_tautological_reflexivity=certificate.is_tautological_reflexivity,
    )
    if certificate.proof_digest != expected_digest:
        raise ValueError("Certificate proof_digest integrity check failed (tampered or forged certificate)")

    if certificate.is_tautological_reflexivity:
        raise ValueError("Tautological syntactic reflexivity certificate (lhs == rhs) cannot be admitted as a theorem")

    unfolded = _unfold_concepts(expr)
    expr_sp = sp.simplify(to_sympy(unfolded, var_names))
    expr_vars = tuple(sorted(str(s) for s in expr_sp.free_symbols))
    cert_vars = tuple(sorted(certificate.variables))
    sym_locals = {v: sp.Symbol(v, real=True) for v in cert_vars}

    if certificate.proposition_kind == "algebraic_identity":
        if not certificate.canonical_lhs or not certificate.canonical_rhs:
            raise ValueError("Algebraic identity certificate missing canonical_lhs/canonical_rhs")
        c_lhs = sp.sympify(certificate.canonical_lhs, locals=sym_locals)
        c_rhs = sp.sympify(certificate.canonical_rhs, locals=sym_locals)

        diff = sp.simplify(sp.cancel(c_lhs - c_rhs))
        if diff != 0 and certificate.precondition:
            pos_subs = {}
            for s in c_lhs.free_symbols | c_rhs.free_symbols:
                if f"{s.name} >= 0" in certificate.precondition or f"{s.name} > 0" in certificate.precondition:
                    pos_subs[s] = sp.Symbol(f"_nn_{s.name}", nonnegative=True)
            if pos_subs:
                diff = sp.simplify(sp.cancel((c_lhs - c_rhs).subs(pos_subs)))
        if diff != 0 and (c_lhs.has(sp.sin, sp.cos) or c_rhs.has(sp.sin, sp.cos)):
            if sp.simplify(sp.trigsimp(c_lhs - c_rhs)) == 0:
                diff = sp.Integer(0)
        if diff != 0:
            raise ValueError("Certificate proposition replay failed: canonical_lhs != canonical_rhs")

        if rhs_expr is not None:
            rhs_sp = sp.simplify(to_sympy(_unfold_concepts(rhs_expr), var_names))
            matches_lr = sp.simplify(expr_sp - c_lhs) == 0 and sp.simplify(rhs_sp - c_rhs) == 0
            matches_rl = sp.simplify(expr_sp - c_rhs) == 0 and sp.simplify(rhs_sp - c_lhs) == 0
            if not (matches_lr or matches_rl):
                raise ValueError("Certificate proposition does not match (expr, rhs_expr)")
        else:
            matches_lhs = sp.simplify(expr_sp - c_lhs) == 0
            matches_rhs = sp.simplify(expr_sp - c_rhs) == 0
            if not (matches_lhs or matches_rhs):
                raise ValueError(
                    f"Certificate proposition mismatch: expr ({expr_sp}) does not match "
                    f"proved identity ({c_lhs} = {c_rhs})"
                )
            if matches_lhs and set(expr_vars) != set(cert_vars):
                raise ValueError(
                    f"Certificate variable context mismatch: expr has {expr_vars}, certificate proved {cert_vars}"
                )
            if matches_rhs and not set(expr_vars).issubset(set(cert_vars)):
                raise ValueError(
                    f"Certificate variable context mismatch: expr has {expr_vars}, certificate proved {cert_vars}"
                )

        return {
            "canonical_proposition": f"{c_lhs} = {c_rhs}",
            "variables": cert_vars,
        }

    if certificate.proposition_kind == "sum_induction":
        if not certificate.canonical_rhs:
            raise ValueError("Sum induction certificate missing canonical_rhs")
        c_rhs = sp.sympify(certificate.canonical_rhs, locals=sym_locals)
        if sp.simplify(expr_sp - c_rhs) != 0 or set(expr_vars) != set(cert_vars):
            raise ValueError(
                f"Sum induction certificate mismatch: expr ({expr_sp}) != ({c_rhs}) or vars {expr_vars} != {cert_vars}"
            )
        return {
            "canonical_proposition": f"{certificate.canonical_lhs} = {c_rhs}",
            "variables": cert_vars,
        }

    if rhs_expr is not None and certificate.canonical_lhs and certificate.canonical_rhs:
        c_lhs = sp.sympify(certificate.canonical_lhs, locals=sym_locals)
        c_rhs = sp.sympify(certificate.canonical_rhs, locals=sym_locals)
        rhs_sp = sp.simplify(to_sympy(_unfold_concepts(rhs_expr), var_names))
        if (
            sp.simplify(expr_sp - c_lhs) == 0
            and sp.simplify(rhs_sp - c_rhs) == 0
            and set(expr_vars) == set(cert_vars)
        ):
            return {
                "canonical_proposition": f"{c_lhs} = {c_rhs}",
                "variables": cert_vars,
            }

    raise ValueError(
        f"Certificate proposition ({certificate.proposition_kind}: {certificate.formula}) "
        f"does not match target expression ({expr_sp})"
    )


def _verify_empirical_law_experiment(
    expr: Expr,
    X_ood: Any,
    y_ood: Any,
    noise_sigma: Any,
    delta_mdl_bits: Any,
    *,
    target_dim: Dimension | None = None,
) -> dict[str, Any]:
    """Unified validator for empirical physical laws (direct admission & import replay)."""
    inferred = _validate_ast_bounds(expr)
    if target_dim is not None and inferred != target_dim:
        raise ValueError(f"Dimension mismatch: expected [{target_dim.pretty()}], got [{inferred.pretty()}]")

    if isinstance(noise_sigma, bool) or not isinstance(noise_sigma, (int, float)):
        raise ValueError("noise_sigma must be a finite real number")
    ns = float(noise_sigma)
    if not math.isfinite(ns) or ns < 0.0:
        raise ValueError(f"Invalid non-finite or negative noise_sigma: {noise_sigma!r}")

    if isinstance(delta_mdl_bits, bool) or not isinstance(delta_mdl_bits, (int, float)):
        raise ValueError("delta_mdl_bits must be a finite real number")
    dmdl = float(delta_mdl_bits)
    if not math.isfinite(dmdl) or not (dmdl >= 6.0):
        raise ValueError(f"Insufficient or non-finite MDL advantage ({delta_mdl_bits!r} < 6.0 bits) for validated_laws")

    X_arr = np.asarray(X_ood, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y_ood, dtype=float)
    if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X_ood must be 2D and y_ood must be 1D with identical sample count")
    if len(y_arr) < 8:
        raise ValueError("OOD validation requires at least 8 held-out samples")
    if not np.all(np.isfinite(X_arr)) or not np.all(np.isfinite(y_arr)):
        raise ValueError("OOD observations contain NaN or Inf values; rejected")

    unfolded = _unfold_concepts(expr)
    used_idx = used_var_indices(unfolded)
    for idx in used_idx:
        if idx < 0 or idx >= X_arr.shape[1]:
            raise ValueError(f"Expression references variable index {idx} outside X_ood columns ({X_arr.shape[1]})")
        col = X_arr[:, idx]
        if float(np.std(col)) <= 1e-8:
            raise ValueError(
                f"Uninformative experiment: referenced variable x{idx} has zero/degenerate variance"
            )
        if len(np.unique(np.round(col, 9))) < 4:
            raise ValueError(
                f"Uninformative experiment: referenced variable x{idx} has fewer than 4 distinct levels"
            )

    pred = np.asarray(eval_expr(expr, X_arr), dtype=float)
    if pred.ndim == 0:
        pred = np.full(len(y_arr), float(pred), dtype=float)
    if pred.shape != y_arr.shape or not np.all(np.isfinite(pred)):
        raise ValueError("Law produced non-finite or shape-mismatched predictions on OOD holdout")

    y_var = float(np.var(y_arr))
    y_std = float(np.std(y_arr))
    pred_std = float(np.std(pred))
    if used_idx:
        if pred_std <= max(1e-8, 2.0 * ns) or y_std <= max(1e-8, 2.0 * ns):
            raise ValueError(
                "Uninformative experiment: output/prediction response is flat or indistinguishable from zero/noise"
            )
        shift = max(1, len(y_arr) // 2)
        for idx in used_idx:
            X_shift = X_arr.copy()
            X_shift[:, idx] = np.roll(X_shift[:, idx], shift)
            pred_shift = np.asarray(eval_expr(unfolded, X_shift), dtype=float)
            if pred_shift.shape == pred.shape and np.all(np.isfinite(pred_shift)):
                if float(np.max(np.abs(pred - pred_shift))) <= max(1e-8, ns):
                    raise ValueError(
                        f"Uninformative experiment: predictions do not respond to intervention on x{idx}"
                    )

    mse_ood = float(np.mean((y_arr - pred) ** 2))
    if not math.isfinite(mse_ood):
        raise ValueError("Computed mse_ood is non-finite")
    bound = 3.5 * max(1e-10, ns * ns)
    rel_err = math.sqrt(max(0.0, mse_ood)) / max(1e-9, y_std)
    if not (mse_ood <= bound or (y_std > 1e-9 and rel_err <= 1e-3)):
        raise ValueError(
            f"Law failed OOD holdout check: mse_ood={mse_ood:.4g} > bound={bound:.4g}, rel_err={rel_err:.4g}"
        )

    if used_idx and y_var > 1e-12:
        if mse_ood >= 0.25 * y_var:
            raise ValueError("Law does not significantly outperform constant null hypothesis on OOD data")
        ood_ll_gain_bits = 0.5 * len(y_arr) * math.log2(y_var / max(mse_ood, max(1e-12, ns * ns)))
        if ood_ll_gain_bits < 4.0:
            raise ValueError(
                f"Insufficient OOD likelihood advantage over null hypothesis ({ood_ll_gain_bits:.2f} < 4.0 bits)"
            )

    ood_fp = hashlib.sha256(
        np.round(X_arr, 10).tobytes() + np.round(y_arr, 10).tobytes()
    ).hexdigest()[:16]
    return {
        "inferred_dim": inferred,
        "X_arr": X_arr,
        "y_arr": y_arr,
        "noise_sigma": ns,
        "delta_mdl_bits": dmdl,
        "mse_ood": mse_ood,
        "n_ood": int(len(y_arr)),
        "ood_fingerprint": ood_fp,
    }


@dataclass(frozen=True, slots=True)
class LearnedConcept:
    """Reusable symbolic/physical concept admitted by positive MDL NetGain."""

    name: str
    body: Expr
    arg_dims: tuple[Dimension, ...]
    out_dim: Dimension
    source_tasks: tuple[str, ...]
    dl_bits: float
    net_gain_bits: float
    preconditions: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    active: bool = True
    causal_net_gain: float = 0.0
    tasks_evaluated: int = 0

    @property
    def arity(self) -> int:
        return len(self.arg_dims)

    @property
    def formula(self) -> str:
        return expr_to_str(self.body)

    def to_call(self, args: Sequence[Expr] | None = None) -> ConceptCall:
        if args is None:
            args = tuple(Var(i, f"u{i}", d) for i, d in enumerate(self.arg_dims))
        return ConceptCall(self.name, tuple(args), self.body, self.arg_dims, self.out_dim)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "formula": self.formula,
            "arity": self.arity,
            "body": expr_to_dict(self.body),
            "arg_dims": [d.to_dict() for d in self.arg_dims],
            "out_dim": self.out_dim.to_dict(),
            "source_tasks": list(self.source_tasks),
            "dl_bits": round(self.dl_bits, 3),
            "net_gain_bits": round(self.net_gain_bits, 3),
            "preconditions": list(self.preconditions),
            "depends_on": list(self.depends_on),
            "active": self.active,
            "causal_net_gain": round(float(self.causal_net_gain), 3),
            "tasks_evaluated": int(self.tasks_evaluated),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LearnedConcept":
        body = expr_from_dict(d["body"])
        inferred_out = _validate_ast_bounds(body)
        arg_dims = tuple(Dimension.from_dict(x) for x in d["arg_dims"])
        out_dim = Dimension.from_dict(d["out_dim"])
        if inferred_out != out_dim:
            raise ValueError(
                f"Concept '{d.get('name')}' out_dim mismatch: declared {out_dim.pretty()}, inferred {inferred_out.pretty()}"
            )
        dl_bits = float(d.get("dl_bits", 0.0))
        net_gain_bits = float(d.get("net_gain_bits", 0.0))
        if not math.isfinite(dl_bits) or not math.isfinite(net_gain_bits):
            raise ValueError(f"Concept '{d.get('name')}' has non-finite MDL metrics")
        return cls(
            name=str(d["name"]),
            body=body,
            arg_dims=arg_dims,
            out_dim=out_dim,
            source_tasks=tuple(str(t) for t in d.get("source_tasks", ())),
            dl_bits=dl_bits,
            net_gain_bits=net_gain_bits,
            preconditions=tuple(str(p) for p in d.get("preconditions", ())),
            depends_on=tuple(str(dep) for dep in d.get("depends_on", ())),
            active=bool(d.get("active", True)),
            causal_net_gain=float(d.get("causal_net_gain", 0.0)),
            tasks_evaluated=int(d.get("tasks_evaluated", 0)),
        )


def _normalize_homomorphic(expr: Expr) -> Expr:
    """Fold distributive unary-over-quotient patterns to reveal shared dimensionless abstractions."""
    if isinstance(expr, UnaryOp):
        c = _normalize_homomorphic(expr.child)
        if expr.op == "inv" and isinstance(c, BinaryOp) and c.op == "add":
            # 1 / (1 + 1/a) == a / (a + 1) for dimensionless a
            if isinstance(c.left, Const) and c.left.value == 1 and isinstance(c.right, UnaryOp) and c.right.op == "inv":
                a = c.right.child
                if infer_dim(a).is_dimensionless:
                    return BinaryOp("div", a, BinaryOp("add", a, Const(1, DIMLESS)))
        return UnaryOp(expr.op, c)
    if isinstance(expr, BinaryOp):
        l = _normalize_homomorphic(expr.left)
        r = _normalize_homomorphic(expr.right)
        if expr.op == "div":
            if isinstance(l, UnaryOp) and isinstance(r, UnaryOp) and l.op == r.op and l.op in ("sq", "sqrt"):
                return UnaryOp(l.op, BinaryOp("div", l.child, r.child))
            if isinstance(l, Const) and l.value == 1 and infer_dim(r).is_dimensionless:
                return UnaryOp("inv", r)
        return BinaryOp(expr.op, l, r)
    if isinstance(expr, Pow):
        return Pow(_normalize_homomorphic(expr.base), expr.exponent)
    return expr


def _collect_subtrees(expr: Expr) -> list[Expr]:
    out = [expr]
    if isinstance(expr, UnaryOp):
        out.extend(_collect_subtrees(expr.child))
    elif isinstance(expr, BinaryOp):
        out.extend(_collect_subtrees(expr.left))
        out.extend(_collect_subtrees(expr.right))
    elif isinstance(expr, Pow):
        out.extend(_collect_subtrees(expr.base))
    elif isinstance(expr, ConceptCall):
        for a in expr.args:
            out.extend(_collect_subtrees(a))
    return out


def _canonicalize_subtree(sub: Expr) -> tuple[Expr, tuple[Expr, ...], tuple[Dimension, ...]] | None:
    """Parameterize leaf Vars inside a subtree into positional Var(0), Var(1), ..."""
    if ast_size(sub) < 3:
        return None
    leaf_vars: list[Var] = []
    seen_idx: dict[int, int] = {}

    def _walk(node: Expr) -> Expr:
        if isinstance(node, Var):
            if node.index not in seen_idx:
                seen_idx[node.index] = len(leaf_vars)
                leaf_vars.append(node)
            return Var(seen_idx[node.index], f"u{seen_idx[node.index]}", node.dim)
        if isinstance(node, Const):
            return node
        if isinstance(node, UnaryOp):
            return UnaryOp(node.op, _walk(node.child))
        if isinstance(node, BinaryOp):
            return BinaryOp(node.op, _walk(node.left), _walk(node.right))
        if isinstance(node, Pow):
            return Pow(_walk(node.base), node.exponent)
        return node

    body = _walk(sub)
    if not (1 <= len(leaf_vars) <= 3):
        return None
    arg_dims = tuple(v.dim for v in leaf_vars)
    return body, tuple(leaf_vars), arg_dims


def _rewrite_with_concept(
    expr: Expr,
    body: Expr,
    concept_name: str,
    arg_dims: tuple[Dimension, ...],
    out_dim: Dimension,
) -> Expr:
    """Replace any subtree structurally matching `body` (up to Var substitution) with ConceptCall."""
    def _match(pattern: Expr, target: Expr, env: dict[int, Expr]) -> bool:
        if isinstance(pattern, Var):
            prev = env.get(pattern.index)
            if prev is None:
                env[pattern.index] = target
                return True
            return prev == target
        if type(pattern) is not type(target):
            return False
        if isinstance(pattern, Const) and isinstance(target, Const):
            return pattern.value == target.value and pattern.symbol == target.symbol
        if isinstance(pattern, UnaryOp) and isinstance(target, UnaryOp):
            return pattern.op == target.op and _match(pattern.child, target.child, env)
        if isinstance(pattern, BinaryOp) and isinstance(target, BinaryOp):
            return (
                pattern.op == target.op
                and _match(pattern.left, target.left, env)
                and _match(pattern.right, target.right, env)
            )
        if isinstance(pattern, Pow) and isinstance(target, Pow):
            return pattern.exponent == target.exponent and _match(pattern.base, target.base, env)
        return False

    def _rewrite(node: Expr) -> Expr:
        env: dict[int, Expr] = {}
        if _match(body, node, env) and len(env) == len(arg_dims):
            args = tuple(_rewrite(env[i]) for i in range(len(arg_dims)))
            try:
                return ConceptCall(concept_name, args, body, arg_dims, out_dim)
            except Exception:
                pass
        if isinstance(node, UnaryOp):
            return UnaryOp(node.op, _rewrite(node.child))
        if isinstance(node, BinaryOp):
            return BinaryOp(node.op, _rewrite(node.left), _rewrite(node.right))
        if isinstance(node, Pow):
            return Pow(_rewrite(node.base), node.exponent)
        return node

    return _rewrite(expr)


def _uses_concept(expr: Expr, concept_name: str) -> bool:
    if isinstance(expr, ConceptCall):
        if expr.name == concept_name:
            return True
        return any(_uses_concept(a, concept_name) for a in expr.args)
    if isinstance(expr, UnaryOp):
        return _uses_concept(expr.child, concept_name)
    if isinstance(expr, BinaryOp):
        return _uses_concept(expr.left, concept_name) or _uses_concept(expr.right, concept_name)
    if isinstance(expr, Pow):
        return _uses_concept(expr.base, concept_name)
    return False


def _total_corpus_dl(
    concepts: Sequence[LearnedConcept | Expr],
    entries: Sequence[dict[str, Any]],
) -> float:
    """Compute total description length (bits) of the entire library: concept defs + all active entries."""
    L = len(concepts)
    concept_bits = sum(
        description_length(c.body if isinstance(c, LearnedConcept) else c, library_size=L)
        for c in concepts
    )
    entry_bits = sum(description_length(item["expr"], library_size=L) for item in entries)
    return concept_bits + entry_bits


def _atomic_write(operation):
    """Publish all changes together only after the staged library passes validation."""
    @wraps(operation)
    def commit(self, *args, **kwargs):
        staged = deepcopy(self)
        result = operation(staged, *args, **kwargs)
        staged._validate_commit()
        self.__dict__ = staged.__dict__
        return result

    return commit


class ScienceLibrary:
    """Four-tier epistemically isolated Wake-Sleep knowledge library with strict lifecycle state."""

    SCHEMA = "rinko.science.library/3"

    def __init__(self) -> None:
        self.verified_theorems: list[dict[str, Any]] = []
        self.validated_laws: list[dict[str, Any]] = []
        self.pending_verification: list[dict[str, Any]] = []
        self.ephemeral_conjectures: list[dict[str, Any]] = []
        self.concepts: list[LearnedConcept] = []
        self.revocation_log: list[dict[str, Any]] = []
        self.rejected_concepts_log: list[dict[str, Any]] = []
        self.last_consolidation_stats: dict[str, Any] = {
            "subtrees_inspected": 0,
            "rewrite_ops": 0,
            "elapsed_ms": 0.0,
        }
        self._counter = 0

    def active_knowledge_ids(self) -> set[str]:
        """Return the set of all currently active knowledge IDs."""
        ids: set[str] = set()
        for th in self.verified_theorems:
            ids.add(th.get("id", f"thm:{th['task']}"))
        for lw in self.validated_laws:
            ids.add(lw.get("id", f"law:{lw['task']}"))
        for c in self.concepts:
            if c.active:
                ids.add(f"concept:{c.name}")
        return ids

    def assert_lifecycle_consistency(self) -> None:
        """Enforce single-state lifecycle invariant and absence of dangling active dependencies."""
        active_ids = self.active_knowledge_ids()
        seen_ids: set[str] = set()
        graph = TopologicalSorter()
        for concept in self.concepts:
            cid = f"concept:{concept.name}"
            if cid in seen_ids:
                raise AssertionError(f"Duplicate concept: {cid}")
            seen_ids.add(cid)
            if concept.active:
                for dep in concept.depends_on:
                    if dep not in active_ids:
                        raise AssertionError(f"Active concept {cid} depends on inactive/revoked {dep!r}")

        # Compression rewrites sources with macros learned from those same sources.
        # These bidirectional storage links are not logical derivation edges.
        for prefix, pool in (("law", self.validated_laws), ("thm", self.verified_theorems)):
            for entry in pool:
                eid = f"{prefix}:{entry['task']}"
                if entry.get("id", eid) != eid:
                    raise AssertionError(f"ID does not match task: {eid}")
                dependencies = entry.get("depends_on", ())
                if any(not isinstance(d, str) for d in dependencies):
                    raise AssertionError(f"Invalid dependency for {eid}")
                graph.add(eid, *(d for d in dependencies if not d.startswith("concept:")))
                for name in _collect_used_concepts(entry["expr"]):
                    if f"concept:{name}" not in dependencies:
                        raise AssertionError(f"Missing concept dependency: {eid} -> {name}")
        try:
            graph.prepare()
        except CycleError as exc:
            raise AssertionError("Circular knowledge dependency") from exc
        for th in self.verified_theorems:
            tid = th.get("id", f"thm:{th['task']}")
            if tid in seen_ids:
                raise AssertionError(f"Duplicate active id: {tid}")
            seen_ids.add(tid)
            if th.get("lifecycle_state") != "ACTIVE_VERIFIED":
                raise AssertionError(f"Theorem {tid} has invalid lifecycle_state={th.get('lifecycle_state')!r}")
            if th.get("revocation_record", {}).get("active") is not True:
                raise AssertionError(f"Active theorem {tid} has active!=True")
            for dep in th.get("depends_on", ()):
                if dep not in active_ids:
                    raise AssertionError(f"Active theorem {tid} depends on inactive/revoked {dep!r}")
        for lw in self.validated_laws:
            lid = lw.get("id", f"law:{lw['task']}")
            if lid in seen_ids:
                raise AssertionError(f"Duplicate active id: {lid}")
            seen_ids.add(lid)
            if lw.get("lifecycle_state") != "ACTIVE_VERIFIED":
                raise AssertionError(f"Law {lid} has invalid lifecycle_state={lw.get('lifecycle_state')!r}")
            if lw.get("revocation_record", {}).get("active") is not True:
                raise AssertionError(f"Active law {lid} has active!=True")
            for dep in lw.get("depends_on", ()):
                if dep not in active_ids:
                    raise AssertionError(f"Active law {lid} depends on inactive/revoked {dep!r}")
        for pv in self.pending_verification:
            pid = pv.get("id", f"pv:{pv.get('task')}")
            if pid in seen_ids:
                raise AssertionError(f"Entry {pid} is simultaneously active and quarantined")
            seen_ids.add(pid)
            if pv.get("lifecycle_state") != "QUARANTINED":
                raise AssertionError(f"Pending entry {pid} has lifecycle_state={pv.get('lifecycle_state')!r}")
            if pv.get("revocation_record", {}).get("active", False) is not False:
                raise AssertionError(f"Quarantined entry {pid} has active!=False")

    def _validate_commit(self) -> None:
        try:
            self.assert_lifecycle_consistency()
        except AssertionError as exc:
            raise ValueError(str(exc)) from exc

    @_atomic_write
    def admit_verified_theorem(
        self,
        task_name: str,
        expr: Expr,
        certificate: Certificate,
        *,
        rhs_expr: Expr | None = None,
        var_names: Sequence[str] | None = None,
        depends_on: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Tier 1: Strictly admit ONLY deductively proved theorems whose proposition matches certificate."""
        if len(self.verified_theorems) >= MAX_ENTRIES:
            raise ValueError(f"verified_theorems capacity exceeded ({MAX_ENTRIES})")
        _validate_ast_bounds(expr)
        if rhs_expr is not None:
            _validate_ast_bounds(rhs_expr)

        binding = _verify_certificate_for_expr(
            expr, certificate, rhs_expr=rhs_expr, var_names=var_names
        )
        inherited_pres = collect_concept_preconditions(expr, var_names)
        merged_pre = certificate.precondition
        if inherited_pres:
            all_p = [certificate.precondition] if certificate.precondition else []
            for p in inherited_pres:
                if p not in all_p:
                    all_p.append(p)
            merged_pre = " and ".join(all_p)

        used_concepts = [f"concept:{c}" for c in _collect_used_concepts(expr)]
        deps = tuple(sorted(set([*depends_on, *used_concepts])))

        entry = {
            "id": f"thm:{task_name}",
            "task": str(task_name),
            "expr": expr,
            "formula": expr_to_str(expr, var_names),
            "canonical_proposition": binding["canonical_proposition"],
            "variables": list(binding["variables"]),
            "dl": description_length(expr, library_size=len(self.concepts)),
            "status": certificate.status,
            "precondition": merged_pre,
            "depends_on": list(deps),
            "proof_record": certificate.to_dict(),
            "lifecycle_state": "ACTIVE_VERIFIED",
            "revocation_record": {"active": True, "history": []},
        }
        self.verified_theorems.append(entry)
        return entry

    @_atomic_write
    def admit_validated_law(
        self,
        task_name: str,
        expr: Expr,
        *,
        X_ood: np.ndarray,
        y_ood: np.ndarray,
        noise_sigma: float,
        delta_mdl_bits: float,
        target_dim: Dimension | None = None,
        depends_on: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Tier 2: Admit empirical physical law ONLY after strict finite, informative OOD & MDL verification."""
        if len(self.validated_laws) >= MAX_ENTRIES:
            raise ValueError(f"validated_laws capacity exceeded ({MAX_ENTRIES})")

        vr = _verify_empirical_law_experiment(
            expr,
            X_ood,
            y_ood,
            noise_sigma,
            delta_mdl_bits,
            target_dim=target_dim,
        )
        used_concepts = [f"concept:{c}" for c in _collect_used_concepts(expr)]
        deps = tuple(sorted(set([*depends_on, *used_concepts])))
        X_arr = vr["X_arr"]
        y_arr = vr["y_arr"]

        entry = {
            "id": f"law:{task_name}",
            "task": str(task_name),
            "expr": expr,
            "formula": expr_to_str(expr),
            "dl": description_length(expr, library_size=len(self.concepts)),
            "mse_ood": vr["mse_ood"],
            "delta_mdl_bits": vr["delta_mdl_bits"],
            "n_ood": vr["n_ood"],
            "ood_fingerprint": vr["ood_fingerprint"],
            "validation_record": {
                "X_ood": np.round(X_arr[:64], 10).tolist(),
                "y_ood": np.round(y_arr[:64], 10).tolist(),
                "noise_sigma": vr["noise_sigma"],
                "delta_mdl_bits": vr["delta_mdl_bits"],
                "target_dim": vr["inferred_dim"].to_dict(),
                "ood_fingerprint": vr["ood_fingerprint"],
            },
            "precondition": None,
            "depends_on": list(deps),
            "lifecycle_state": "ACTIVE_VERIFIED",
            "revocation_record": {"active": True, "history": []},
        }
        self.validated_laws.append(entry)
        return entry

    def record_ephemeral(
        self, task_name: str, formula: str, *, r2: float, mdl_score: float
    ) -> None:
        """Tier 3: Session-only sandbox conjectures; never consolidated or persisted as verified."""
        self.ephemeral_conjectures.append(
            {
                "task": str(task_name),
                "formula": str(formula),
                "r2": round(float(r2), 6) if math.isfinite(float(r2)) else None,
                "mdl_score": round(float(mdl_score), 3) if math.isfinite(float(mdl_score)) else None,
            }
        )
        if len(self.ephemeral_conjectures) > 32:
            self.ephemeral_conjectures = self.ephemeral_conjectures[-32:]

    @_atomic_write
    def invalidate_knowledge(
        self,
        target: str,
        *,
        reason: str = "counterexample",
        witness: Any = None,
    ) -> dict[str, int]:
        """Invalidate a knowledge item and cascade quarantine to all transitive dependents."""
        root_ids: set[str] = set()
        for lw in self.validated_laws:
            if lw["task"] == target or lw.get("id") == target:
                root_ids.add(lw.get("id", f"law:{lw['task']}"))
        for th in self.verified_theorems:
            if th["task"] == target or th.get("id") == target:
                root_ids.add(th.get("id", f"thm:{th['task']}"))
        for c in self.concepts:
            if c.name == target or f"concept:{c.name}" == target or target in c.source_tasks:
                root_ids.add(f"concept:{c.name}")

        if not root_ids:
            self.ephemeral_conjectures = [x for x in self.ephemeral_conjectures if x["task"] != target]
            return {"removed_laws": 0, "removed_theorems": 0, "revoked_concepts": 0, "quarantined_dependents": 0}

        affected_ids: set[str] = set(root_ids)
        changed = True
        while changed:
            changed = False
            affected_concepts = {aid.split("concept:", 1)[1] for aid in affected_ids if aid.startswith("concept:")}
            for c in self.concepts:
                cid = f"concept:{c.name}"
                if cid not in affected_ids:
                    if any(dep in affected_ids for dep in c.depends_on) or any(
                        f"law:{t}" in affected_ids or f"thm:{t}" in affected_ids for t in c.source_tasks
                    ):
                        affected_ids.add(cid)
                        changed = True
            for pool in (self.validated_laws, self.verified_theorems):
                for item in pool:
                    iid = item.get("id", "")
                    if iid and iid not in affected_ids:
                        if any(dep in affected_ids for dep in item.get("depends_on", ())) or any(
                            _uses_concept(item["expr"], bc) for bc in affected_concepts
                        ):
                            affected_ids.add(iid)
                            changed = True

        affected_concepts = {aid.split("concept:", 1)[1] for aid in affected_ids if aid.startswith("concept:")}
        removed_laws = [x for x in self.validated_laws if x.get("id", f"law:{x['task']}") in root_ids]
        removed_thms = [x for x in self.verified_theorems if x.get("id", f"thm:{x['task']}") in root_ids]
        revoked_concepts = [c for c in self.concepts if c.name in affected_concepts]

        dependent_ids = affected_ids - root_ids
        quarantined_count = 0

        new_laws: list[dict[str, Any]] = []
        for lw in self.validated_laws:
            lid = lw.get("id", f"law:{lw['task']}")
            if lid in root_ids:
                continue
            if lid in dependent_ids:
                unfolded = _unfold_concepts(lw["expr"])
                q_entry = dict(lw)
                q_entry["expr"] = unfolded
                q_entry["formula"] = expr_to_str(unfolded)
                q_entry["status"] = "NEEDS_REVERIFICATION"
                q_entry["lifecycle_state"] = "QUARANTINED"
                q_entry["quarantine_reason"] = f"cascade_from:{target}:{reason}"
                q_entry["revocation_record"] = {
                    "active": False,
                    "history": [
                        *lw.get("revocation_record", {}).get("history", []),
                        {"event": "quarantined", "by": target, "reason": reason, "witness": witness},
                    ],
                }
                self.pending_verification.append(q_entry)
                quarantined_count += 1
            else:
                new_laws.append(lw)
        self.validated_laws = new_laws

        new_thms: list[dict[str, Any]] = []
        for th in self.verified_theorems:
            tid = th.get("id", f"thm:{th['task']}")
            if tid in root_ids:
                continue
            if tid in dependent_ids:
                unfolded = _unfold_concepts(th["expr"])
                q_entry = dict(th)
                q_entry["expr"] = unfolded
                q_entry["formula"] = expr_to_str(unfolded)
                q_entry["status"] = "NEEDS_REVERIFICATION"
                q_entry["lifecycle_state"] = "QUARANTINED"
                q_entry["quarantine_reason"] = f"cascade_from:{target}:{reason}"
                q_entry["revocation_record"] = {
                    "active": False,
                    "history": [
                        *th.get("revocation_record", {}).get("history", []),
                        {"event": "quarantined", "by": target, "reason": reason, "witness": witness},
                    ],
                }
                self.pending_verification.append(q_entry)
                quarantined_count += 1
            else:
                new_thms.append(th)
        self.verified_theorems = new_thms

        self.concepts = [c for c in self.concepts if c.name not in affected_concepts]
        self.ephemeral_conjectures = [x for x in self.ephemeral_conjectures if x["task"] != target]
        self.revocation_log.append(
            {
                "target": target,
                "reason": reason,
                "witness": witness,
                "lifecycle_state": "REVOKED",
                "removed_laws": len(removed_laws),
                "removed_theorems": len(removed_thms),
                "revoked_concepts": [c.name for c in revoked_concepts],
                "quarantined_dependents": quarantined_count,
            }
        )
        return {
            "removed_laws": len(removed_laws),
            "removed_theorems": len(removed_thms),
            "revoked_concepts": len(revoked_concepts),
            "quarantined_dependents": quarantined_count,
        }

    def revoke_by_counterexample(self, task_name: str) -> dict[str, int]:
        """Revoke a falsified law and cascade revocation to any dependent concepts/theorems."""
        return self.invalidate_knowledge(task_name, reason="counterexample")

    @_atomic_write
    def reverify_pending(self) -> dict[str, int]:
        """Re-verify quarantined theorems that carry a self-contained proof_record; sever dead dependencies."""
        still_pending: list[dict[str, Any]] = []
        restored = 0
        active_ids = self.active_knowledge_ids()

        for item in self.pending_verification:
            pr = item.get("proof_record")
            if isinstance(pr, dict) and item.get("status") != "UNVERIFIED":
                try:
                    cert = Certificate.from_dict(pr)
                    if cert.axiom_assumption is not None:
                        raise ValueError("Dependent on unverified external axiom")
                    ex_unfolded = _unfold_concepts(item["expr"])
                    binding = _verify_certificate_for_expr(ex_unfolded, cert)

                    old_deps = list(item.get("depends_on", ()))
                    live_deps = sorted({d for d in old_deps if d in active_ids})
                    severed_deps = sorted({d for d in old_deps if d not in active_ids})
                    old_hist = list(item.get("revocation_record", {}).get("history", []))

                    restored_item = dict(item)
                    restored_item["expr"] = ex_unfolded
                    restored_item["formula"] = expr_to_str(ex_unfolded)
                    restored_item["canonical_proposition"] = binding["canonical_proposition"]
                    restored_item["variables"] = list(binding["variables"])
                    restored_item["status"] = cert.status
                    restored_item["precondition"] = cert.precondition
                    restored_item["depends_on"] = live_deps
                    restored_item["lifecycle_state"] = "ACTIVE_VERIFIED"
                    restored_item["revocation_record"] = {
                        "active": True,
                        "history": [
                            *old_hist,
                            {
                                "event": "restored_independent_proof",
                                "severed_dependencies": severed_deps,
                            },
                        ],
                    }
                    restored_item.pop("quarantine_reason", None)
                    self.verified_theorems.append(restored_item)
                    active_ids.add(restored_item.get("id", f"thm:{restored_item['task']}"))
                    restored += 1
                    continue
                except Exception:
                    pass
            still_pending.append(item)

        self.pending_verification = still_pending
        return {"restored": restored, "remaining_pending": len(still_pending)}

    def as_calls(self, *, only_active: bool = True) -> tuple[ConceptCall, ...]:
        if only_active:
            return tuple(c.to_call() for c in self.concepts if c.active)
        return tuple(c.to_call() for c in self.concepts)

    @_atomic_write
    def wake_sleep_consolidate(
        self,
        *,
        min_net_gain_bits: float = 0.0,
        min_concept_size: int = 4,
        min_depth_reduction_tasks: int = 2,
    ) -> list[LearnedConcept]:
        """Extract anti-unified subtrees from active tiers with homomorphic normalization & granularity gate."""
        t0 = perf_counter()
        subtrees_inspected = 0
        rewrite_ops = 0

        pool = [*self.verified_theorems, *self.validated_laws]
        if len(pool) < 2 or len(self.concepts) >= MAX_CONCEPTS:
            self.last_consolidation_stats = {"subtrees_inspected": 0, "rewrite_ops": 0, "elapsed_ms": 0.0}
            return []

        # Homomorphic normalization on pool expressions before subtree mining
        norm_exprs: dict[int, Expr] = {}
        for idx, item in enumerate(pool):
            norm_exprs[idx] = _normalize_homomorphic(item["expr"])

        existing_bodies = {c.body for c in self.concepts}
        candidates: dict[Expr, tuple[tuple[Dimension, ...], Dimension, set[str], set[str], set[str], list[str]]] = {}

        for idx, item in enumerate(pool):
            expr: Expr = norm_exprs[idx]
            task: str = item["task"]
            item_id: str = item.get("id", f"item:{task}")
            canon_top = expr_to_str(expr)
            pre = item.get("precondition")
            for sub in _collect_subtrees(expr):
                subtrees_inspected += 1
                canon = _canonicalize_subtree(sub)
                if canon is None:
                    continue
                body, _leaves, arg_dims = canon
                if body in existing_bodies:
                    continue
                out_dim = infer_dim(body)
                if body not in candidates:
                    candidates[body] = (arg_dims, out_dim, {task}, {item_id}, {canon_top}, [pre] if pre else [])
                else:
                    candidates[body][2].add(task)
                    candidates[body][3].add(item_id)
                    candidates[body][4].add(canon_top)
                    if pre and pre not in candidates[body][5]:
                        candidates[body][5].append(pre)

        admitted: list[LearnedConcept] = []
        scored: list[tuple[float, Expr, tuple[Dimension, ...], Dimension, tuple[str, ...], tuple[str, ...], float, tuple[str, ...]]] = []

        dl_before_corpus = _total_corpus_dl(self.concepts, [{"expr": norm_exprs[i]} for i in range(len(pool))])
        for body, (arg_dims, out_dim, tasks, item_ids, formulas, pres) in candidates.items():
            if len(tasks) < 2 or len(formulas) < 2:
                continue
            if ast_size(body) < min_concept_size:
                self.rejected_concepts_log.append(
                    {
                        "formula": expr_to_str(body),
                        "source_tasks": sorted(tasks),
                        "net_gain_bits": 0.0,
                        "reason": f"granularity_below_min_size({ast_size(body)}<{min_concept_size})",
                    }
                )
                continue

            dl_c = description_length(body, library_size=len(self.concepts))
            rewritten_pool = []
            depth_reduced_tasks: set[str] = set()
            for idx, item in enumerate(pool):
                orig_n = norm_exprs[idx]
                rew = _rewrite_with_concept(orig_n, body, "__cand__", arg_dims, out_dim)
                rewrite_ops += 1
                rewritten_pool.append({"expr": rew})
                if ast_depth(orig_n) - ast_depth(rew) >= 1:
                    depth_reduced_tasks.add(item["task"])

            dl_after_corpus = _total_corpus_dl([*self.concepts, body], rewritten_pool)
            net_gain = dl_before_corpus - dl_after_corpus
            if net_gain > min_net_gain_bits and len(depth_reduced_tasks) >= min_depth_reduction_tasks:
                scored.append((net_gain, body, arg_dims, out_dim, tuple(sorted(tasks)), tuple(sorted(item_ids)), dl_c, tuple(pres)))
            else:
                self.rejected_concepts_log.append(
                    {
                        "formula": expr_to_str(body),
                        "source_tasks": sorted(tasks),
                        "net_gain_bits": round(net_gain, 3),
                        "reason": (
                            "insufficient_depth_compression"
                            if net_gain > min_net_gain_bits
                            else "insufficient_corpus_mdl_gain"
                        ),
                    }
                )

        if len(self.rejected_concepts_log) > 64:
            self.rejected_concepts_log = self.rejected_concepts_log[-64:]

        scored.sort(key=lambda x: x[0], reverse=True)
        for _score_est, body, arg_dims, out_dim, tasks, item_ids, _dl_c, pres in scored:
            if len(self.concepts) >= MAX_CONCEPTS:
                break
            if body in existing_bodies:
                continue
            dl_curr = _total_corpus_dl(self.concepts, [{"expr": norm_exprs[i]} for i in range(len(pool))])
            rew_pool = [{"expr": _rewrite_with_concept(norm_exprs[i], body, "__cand__", arg_dims, out_dim)} for i in range(len(pool))]
            dl_next = _total_corpus_dl([*self.concepts, body], rew_pool)
            exact_gain = dl_curr - dl_next
            if exact_gain <= min_net_gain_bits:
                continue

            self._counter += 1
            cname = f"c{self._counter}"
            dl_c_now = description_length(body, library_size=len(self.concepts) + 1)
            concept = LearnedConcept(
                name=cname,
                body=body,
                arg_dims=arg_dims,
                out_dim=out_dim,
                source_tasks=tasks,
                dl_bits=dl_c_now,
                net_gain_bits=exact_gain,
                preconditions=pres,
                depends_on=item_ids,
                active=True,
            )
            self.concepts.append(concept)
            existing_bodies.add(body)
            admitted.append(concept)
            for idx, item in enumerate(pool):
                rew = _rewrite_with_concept(norm_exprs[idx], body, cname, arg_dims, out_dim)
                rewrite_ops += 1
                if rew != norm_exprs[idx]:
                    norm_exprs[idx] = rew
                    item["expr"] = rew
                    item["formula"] = expr_to_str(rew)
                    item["dl"] = description_length(rew, library_size=len(self.concepts))
                    deps = set(item.get("depends_on", []))
                    deps.add(f"concept:{cname}")
                    item["depends_on"] = sorted(deps)

        self.last_consolidation_stats = {
            "subtrees_inspected": subtrees_inspected,
            "rewrite_ops": rewrite_ops,
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 3),
        }
        return admitted

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "counter": self._counter,
            "concepts": [c.to_dict() for c in self.concepts],
            "verified_theorems": [
                {
                    "id": th.get("id", f"thm:{th['task']}"),
                    "task": th["task"],
                    "formula": th["formula"],
                    "canonical_proposition": th.get("canonical_proposition"),
                    "variables": list(th.get("variables", ())),
                    "dl": round(float(th["dl"]), 3),
                    "status": th["status"],
                    "precondition": th.get("precondition"),
                    "depends_on": list(th.get("depends_on", ())),
                    "proof_record": th.get("proof_record"),
                    "lifecycle_state": th.get("lifecycle_state", "ACTIVE_VERIFIED"),
                    "revocation_record": th.get("revocation_record", {"active": True, "history": []}),
                    "expr": expr_to_dict(th["expr"]),
                }
                for th in self.verified_theorems
            ],
            "validated_laws": [
                {
                    "id": lw.get("id", f"law:{lw['task']}"),
                    "task": lw["task"],
                    "formula": lw["formula"],
                    "dl": round(float(lw["dl"]), 3),
                    "mse_ood": float(lw["mse_ood"]),
                    "delta_mdl_bits": float(lw["delta_mdl_bits"]),
                    "n_ood": int(lw.get("n_ood", 0)),
                    "ood_fingerprint": lw.get("ood_fingerprint"),
                    "validation_record": lw.get("validation_record"),
                    "precondition": lw.get("precondition"),
                    "depends_on": list(lw.get("depends_on", ())),
                    "lifecycle_state": lw.get("lifecycle_state", "ACTIVE_VERIFIED"),
                    "revocation_record": lw.get("revocation_record", {"active": True, "history": []}),
                    "expr": expr_to_dict(lw["expr"]),
                }
                for lw in self.validated_laws
            ],
            "pending_verification": [
                {
                    k: (expr_to_dict(v) if k == "expr" else v)
                    for k, v in pv.items()
                }
                for pv in self.pending_verification
            ],
            "ephemeral_conjectures": list(self.ephemeral_conjectures),
            "revocation_log": list(self.revocation_log),
            "rejected_concepts_log": list(self.rejected_concepts_log),
        }

    def dump(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "ScienceLibrary":
        if not isinstance(obj, dict):
            raise ValueError("Library payload must be a JSON object")
        schema = obj.get("schema")
        if schema not in (cls.SCHEMA, "rinko.science.library/2"):
            raise ValueError(f"Unsupported library schema: {schema!r}")
        concepts_raw = obj.get("concepts", [])
        th_raw = obj.get("verified_theorems", [])
        lw_raw = obj.get("validated_laws", [])
        pv_raw = obj.get("pending_verification", [])
        if not isinstance(concepts_raw, list) or not isinstance(th_raw, list) or not isinstance(lw_raw, list) or not isinstance(pv_raw, list):
            raise ValueError("Library collections must be lists")
        if len(concepts_raw) > MAX_CONCEPTS:
            raise ValueError(f"Too many concepts (max {MAX_CONCEPTS})")
        if len(th_raw) > MAX_ENTRIES or len(lw_raw) > MAX_ENTRIES or len(pv_raw) > MAX_ENTRIES:
            raise ValueError(f"Too many library entries (max {MAX_ENTRIES})")

        lib = cls()
        lib._counter = int(obj.get("counter", 0))
        lib.concepts = [LearnedConcept.from_dict(c) for c in concepts_raw]
        lib.revocation_log = list(obj.get("revocation_log", []))
        lib.rejected_concepts_log = list(obj.get("rejected_concepts_log", []))

        for th in th_raw:
            ex = expr_from_dict(th["expr"])
            _validate_ast_bounds(ex)
            raw_status = th.get("status")
            if raw_status is not None and str(raw_status) not in (*VALID_STATUSES, "UNVERIFIED", "NEEDS_REVERIFICATION"):
                raise ValueError(f"Invalid verified_theorem status on import: {raw_status!r}")

            quarantine_reason: str | None = None
            verified_cert: Certificate | None = None
            verified_binding: dict[str, Any] | None = None

            if raw_status is None:
                quarantine_reason = "missing_status"
            elif raw_status in ("UNVERIFIED", "NEEDS_REVERIFICATION"):
                quarantine_reason = f"status_{raw_status}"
            elif raw_status not in ("PROVED_UNCONDITIONAL", "PROVED_CONDITIONAL_DOMAIN"):
                quarantine_reason = f"non_proved_status_{raw_status}"
            elif not isinstance(th.get("proof_record"), dict):
                quarantine_reason = "missing_proof_record"
            else:
                try:
                    verified_cert = Certificate.from_dict(th["proof_record"])
                    verified_binding = _verify_certificate_for_expr(ex, verified_cert)
                    # Enforce outer metadata == verified certificate (P0-1)
                    outer_pre = th.get("precondition") or None
                    cert_pre = verified_cert.precondition or None
                    if str(raw_status) != verified_cert.status:
                        quarantine_reason = f"outer_status_mismatch({raw_status}!={verified_cert.status})"
                    elif outer_pre != cert_pre:
                        quarantine_reason = f"outer_precondition_mismatch({outer_pre!r}!={cert_pre!r})"
                    elif th.get("canonical_proposition") is not None and th.get("canonical_proposition") != verified_binding["canonical_proposition"]:
                        quarantine_reason = "outer_canonical_proposition_mismatch"
                    elif th.get("variables") is not None and sorted(str(v) for v in th.get("variables", ())) != sorted(verified_binding["variables"]):
                        quarantine_reason = "outer_variables_mismatch"
                except ValueError as exc:
                    quarantine_reason = f"proof_verification_failed:{exc}"

            if quarantine_reason is not None or verified_cert is None or verified_binding is None:
                lib.pending_verification.append(
                    {
                        "id": th.get("id", f"thm:{th['task']}"),
                        "task": str(th["task"]),
                        "formula": expr_to_str(ex),
                        "dl": float(th.get("dl", description_length(ex, library_size=len(lib.concepts)))),
                        "status": "UNVERIFIED",
                        "lifecycle_state": "QUARANTINED",
                        "quarantine_reason": quarantine_reason or "unverified",
                        "precondition": th.get("precondition"),
                        "depends_on": list(th.get("depends_on", ())),
                        "proof_record": th.get("proof_record"),
                        "revocation_record": {"active": False, "history": th.get("revocation_record", {}).get("history", [])},
                        "expr": ex,
                    }
                )
            else:
                lib.verified_theorems.append(
                    {
                        "id": th.get("id", f"thm:{th['task']}"),
                        "task": str(th["task"]),
                        "formula": expr_to_str(ex),
                        "canonical_proposition": verified_binding["canonical_proposition"],
                        "variables": list(verified_binding["variables"]),
                        "dl": float(th.get("dl", description_length(ex, library_size=len(lib.concepts)))),
                        "status": verified_cert.status,
                        "precondition": verified_cert.precondition,
                        "depends_on": list(th.get("depends_on", ())),
                        "proof_record": verified_cert.to_dict(),
                        "lifecycle_state": "ACTIVE_VERIFIED",
                        "revocation_record": {"active": True, "history": th.get("revocation_record", {}).get("history", [])},
                        "expr": ex,
                    }
                )

        for lw in lw_raw:
            ex = expr_from_dict(lw["expr"])
            _validate_ast_bounds(ex)
            mse_ood = lw.get("mse_ood")
            dmdl = lw.get("delta_mdl_bits")
            if mse_ood is None or dmdl is None or isinstance(mse_ood, bool) or isinstance(dmdl, bool):
                raise ValueError("validated_laws entry missing numeric mse_ood or delta_mdl_bits")
            mse_f = float(mse_ood)
            dmdl_f = float(dmdl)
            if not math.isfinite(mse_f) or not math.isfinite(dmdl_f) or mse_f < 0.0:
                raise ValueError("validated_laws entry contains non-finite or negative metrics")

            vr = lw.get("validation_record")
            n_ood = int(lw.get("n_ood", 0) or 0)
            ood_fp_outer = lw.get("ood_fingerprint")
            q_reason: str | None = None
            replayed: dict[str, Any] | None = None

            if (
                not isinstance(vr, dict)
                or "X_ood" not in vr
                or "y_ood" not in vr
                or n_ood < 8
                or not ood_fp_outer
            ):
                q_reason = "missing_or_empty_validation_record"
            else:
                try:
                    t_dim = Dimension.from_dict(vr["target_dim"]) if isinstance(vr.get("target_dim"), dict) else None
                    replayed = _verify_empirical_law_experiment(
                        ex,
                        vr["X_ood"],
                        vr["y_ood"],
                        vr["noise_sigma"],
                        vr["delta_mdl_bits"],
                        target_dim=t_dim,
                    )
                    if replayed["ood_fingerprint"] != ood_fp_outer or vr.get("ood_fingerprint") != ood_fp_outer:
                        q_reason = "ood_fingerprint_mismatch"
                    elif abs(replayed["mse_ood"] - mse_f) > 1e-6 * max(1.0, replayed["mse_ood"]):
                        q_reason = "mse_ood_replay_mismatch"
                    elif abs(replayed["delta_mdl_bits"] - dmdl_f) > 1e-6:
                        q_reason = "delta_mdl_replay_mismatch"
                except ValueError as exc:
                    q_reason = f"validation_replay_failed:{exc}"

            if q_reason is not None or replayed is None:
                lib.pending_verification.append(
                    {
                        "id": lw.get("id", f"law:{lw['task']}"),
                        "task": str(lw["task"]),
                        "formula": expr_to_str(ex),
                        "dl": float(lw.get("dl", description_length(ex, library_size=len(lib.concepts)))),
                        "status": "UNVERIFIED",
                        "lifecycle_state": "QUARANTINED",
                        "quarantine_reason": q_reason or "unverified",
                        "revocation_record": {"active": False, "history": lw.get("revocation_record", {}).get("history", [])},
                        "expr": ex,
                    }
                )
            else:
                lib.validated_laws.append(
                    {
                        "id": lw.get("id", f"law:{lw['task']}"),
                        "task": str(lw["task"]),
                        "formula": expr_to_str(ex),
                        "dl": float(lw.get("dl", description_length(ex, library_size=len(lib.concepts)))),
                        "mse_ood": replayed["mse_ood"],
                        "delta_mdl_bits": replayed["delta_mdl_bits"],
                        "n_ood": replayed["n_ood"],
                        "ood_fingerprint": replayed["ood_fingerprint"],
                        "validation_record": vr,
                        "precondition": lw.get("precondition"),
                        "depends_on": list(lw.get("depends_on", ())),
                        "lifecycle_state": "ACTIVE_VERIFIED",
                        "revocation_record": {"active": True, "history": lw.get("revocation_record", {}).get("history", [])},
                        "expr": ex,
                    }
                )

        for pv in pv_raw:
            ex = expr_from_dict(pv["expr"])
            _validate_ast_bounds(ex)
            q_item = dict(pv)
            q_item["expr"] = ex
            q_item["status"] = str(pv.get("status", "UNVERIFIED"))
            q_item["lifecycle_state"] = "QUARANTINED"
            q_item["revocation_record"] = {"active": False, "history": pv.get("revocation_record", {}).get("history", [])}
            lib.pending_verification.append(q_item)

        lib._validate_commit()
        return lib

    @classmethod
    def restore(cls, text: str) -> "ScienceLibrary":
        if len(text.encode("utf-8")) > MAX_IMPORT_BYTES:
            raise ValueError(f"Library import exceeds {MAX_IMPORT_BYTES} bytes")
        obj = json.loads(text)
        return cls.from_dict(obj)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.dump(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ScienceLibrary":
        p = Path(path)
        if not p.is_file():
            return cls()
        return cls.restore(p.read_text(encoding="utf-8"))


def run_blind_transfer_study(seed: int = 727) -> dict[str, Any]:
    """Run the clean-slate, zero-leakage, negative-controlled full-cost transfer audit."""
    from .audit import run_transfer_audit

    return run_transfer_audit(seed=seed)
