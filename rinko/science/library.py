"""Wake-Sleep anti-unification concept library with 3-tier epistemic firewall and MDL admission."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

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
    infer_dim,
)
from .math_engine import Certificate
from .units import Dimension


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
        return cls(
            name=str(d["name"]),
            body=body,
            arg_dims=arg_dims,
            out_dim=out_dim,
            source_tasks=tuple(str(t) for t in d.get("source_tasks", ())),
            dl_bits=float(d.get("dl_bits", 0.0)),
            net_gain_bits=float(d.get("net_gain_bits", 0.0)),
            preconditions=tuple(str(p) for p in d.get("preconditions", ())),
        )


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


class ScienceLibrary:
    """Three-tier epistemically isolated Wake-Sleep knowledge library."""

    SCHEMA = "rinko.science.library/2"

    def __init__(self) -> None:
        self.verified_theorems: list[dict[str, Any]] = []
        self.validated_laws: list[dict[str, Any]] = []
        self.ephemeral_conjectures: list[dict[str, Any]] = []
        self.concepts: list[LearnedConcept] = []
        self._counter = 0

    def admit_verified_theorem(
        self, task_name: str, expr: Expr, certificate: Certificate
    ) -> None:
        """Tier 1: Strictly admit ONLY deductively proved theorems (unconditional or conditional domain)."""
        if not isinstance(certificate, Certificate):
            raise ValueError("certificate must be a Certificate instance")
        if certificate.status not in ("PROVED_UNCONDITIONAL", "PROVED_CONDITIONAL_DOMAIN"):
            raise ValueError(
                f"Cannot admit certificate with status={certificate.status!r} into verified_theorems; "
                "only PROVED_UNCONDITIONAL or PROVED_CONDITIONAL_DOMAIN are accepted."
            )
        if len(self.verified_theorems) >= MAX_ENTRIES:
            raise ValueError(f"verified_theorems capacity exceeded ({MAX_ENTRIES})")
        _validate_ast_bounds(expr)
        self.verified_theorems.append(
            {
                "task": str(task_name),
                "expr": expr,
                "formula": expr_to_str(expr),
                "dl": description_length(expr, library_size=len(self.concepts)),
                "status": certificate.status,
                "precondition": certificate.precondition,
            }
        )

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
    ) -> dict[str, Any]:
        """Tier 2: Admit empirical physical law ONLY after OOD holdout & MDL margin verification."""
        if len(self.validated_laws) >= MAX_ENTRIES:
            raise ValueError(f"validated_laws capacity exceeded ({MAX_ENTRIES})")
        inferred = _validate_ast_bounds(expr)
        if target_dim is not None and inferred != target_dim:
            raise ValueError(f"Dimension mismatch: expected [{target_dim.pretty()}], got [{inferred.pretty()}]")
        y_arr = np.asarray(y_ood, dtype=float)
        if len(y_arr) < 8:
            raise ValueError("OOD validation requires at least 8 held-out samples")
        if delta_mdl_bits < 6.0:
            raise ValueError(f"Insufficient MDL advantage ({delta_mdl_bits:.2f} < 6.0 bits) for validated_laws")

        pred = eval_expr(expr, np.asarray(X_ood, dtype=float))
        if not np.all(np.isfinite(pred)):
            raise ValueError("Law produced non-finite predictions on OOD holdout")
        mse_ood = float(np.mean((y_arr - pred) ** 2))
        bound = 3.5 * max(1e-10, float(noise_sigma) ** 2)
        rel_err = float(np.sqrt(mse_ood)) / max(1e-9, float(np.std(y_arr)))
        if mse_ood > bound and rel_err > 1e-3:
            raise ValueError(
                f"Law failed OOD holdout check: mse_ood={mse_ood:.4g} > bound={bound:.4g}"
            )

        entry = {
            "task": str(task_name),
            "expr": expr,
            "formula": expr_to_str(expr),
            "dl": description_length(expr, library_size=len(self.concepts)),
            "mse_ood": mse_ood,
            "delta_mdl_bits": float(delta_mdl_bits),
            "precondition": None,
        }
        self.validated_laws.append(entry)
        return entry

    def record_ephemeral(
        self, task_name: str, formula: str, *, r2: float, mdl_score: float
    ) -> None:
        """Tier 3: Session-only sandbox conjectures; never consolidated or persisted."""
        self.ephemeral_conjectures.append(
            {
                "task": str(task_name),
                "formula": str(formula),
                "r2": round(float(r2), 6),
                "mdl_score": round(float(mdl_score), 3),
            }
        )
        if len(self.ephemeral_conjectures) > 32:
            self.ephemeral_conjectures = self.ephemeral_conjectures[-32:]

    def revoke_by_counterexample(self, task_name: str) -> dict[str, int]:
        """Revoke a falsified law and cascade revocation to any dependent concepts/theorems."""
        removed_laws = [x for x in self.validated_laws if x["task"] == task_name]
        self.validated_laws = [x for x in self.validated_laws if x["task"] != task_name]
        self.ephemeral_conjectures = [x for x in self.ephemeral_conjectures if x["task"] != task_name]

        bad_concepts = {
            c.name for c in self.concepts if task_name in c.source_tasks
        }
        if bad_concepts:
            self.concepts = [c for c in self.concepts if c.name not in bad_concepts]
            self.validated_laws = [
                x for x in self.validated_laws if not any(_uses_concept(x["expr"], bc) for bc in bad_concepts)
            ]
            self.verified_theorems = [
                x for x in self.verified_theorems if not any(_uses_concept(x["expr"], bc) for bc in bad_concepts)
            ]
        return {"removed_laws": len(removed_laws), "revoked_concepts": len(bad_concepts)}

    def as_calls(self) -> tuple[ConceptCall, ...]:
        return tuple(c.to_call() for c in self.concepts)

    def wake_sleep_consolidate(self) -> list[LearnedConcept]:
        """Extract anti-unified subtrees ONLY from verified_theorems + validated_laws."""
        pool = [*self.verified_theorems, *self.validated_laws]
        if len(pool) < 2 or len(self.concepts) >= MAX_CONCEPTS:
            return []
        existing_bodies = {c.body for c in self.concepts}
        # Mapping: body -> (arg_dims, out_dim, set_of_tasks, set_of_canonical_formulas, list_of_preconditions)
        candidates: dict[Expr, tuple[tuple[Dimension, ...], Dimension, set[str], set[str], list[str]]] = {}

        for item in pool:
            expr: Expr = item["expr"]
            task: str = item["task"]
            canon_top = expr_to_str(expr)
            pre = item.get("precondition")
            for sub in _collect_subtrees(expr):
                canon = _canonicalize_subtree(sub)
                if canon is None:
                    continue
                body, _leaves, arg_dims = canon
                if body in existing_bodies:
                    continue
                out_dim = infer_dim(body)
                if body not in candidates:
                    candidates[body] = (arg_dims, out_dim, {task}, {canon_top}, [pre] if pre else [])
                else:
                    candidates[body][2].add(task)
                    candidates[body][3].add(canon_top)
                    if pre and pre not in candidates[body][4]:
                        candidates[body][4].append(pre)

        admitted: list[LearnedConcept] = []
        T = len(pool)
        L_size = len(self.concepts)
        scored: list[tuple[float, Expr, tuple[Dimension, ...], Dimension, tuple[str, ...], float, tuple[str, ...]]] = []

        for body, (arg_dims, out_dim, tasks, formulas, pres) in candidates.items():
            # Require at least 2 distinct tasks AND 2 distinct top-level formulas
            if len(tasks) < 2 or len(formulas) < 2:
                continue
            dl_c = description_length(body, library_size=L_size)
            savings_sum = 0.0
            for item in pool:
                orig: Expr = item["expr"]
                dl_before = description_length(orig, library_size=L_size)
                rewritten = _rewrite_with_concept(orig, body, "__cand__", arg_dims, out_dim)
                dl_after = description_length(rewritten, library_size=L_size + 1)
                if dl_after < dl_before:
                    savings_sum += dl_before - dl_after
            net_gain = savings_sum - dl_c - T * math.log2(L_size + 2)
            if net_gain > 0.0:
                scored.append((net_gain, body, arg_dims, out_dim, tuple(sorted(tasks)), dl_c, tuple(pres)))

        scored.sort(key=lambda x: x[0], reverse=True)
        for net_gain, body, arg_dims, out_dim, tasks, dl_c, pres in scored:
            if len(self.concepts) >= MAX_CONCEPTS:
                break
            if body in existing_bodies:
                continue
            self._counter += 1
            cname = f"c{self._counter}"
            concept = LearnedConcept(
                name=cname,
                body=body,
                arg_dims=arg_dims,
                out_dim=out_dim,
                source_tasks=tasks,
                dl_bits=dl_c,
                net_gain_bits=net_gain,
                preconditions=pres,
            )
            self.concepts.append(concept)
            existing_bodies.add(body)
            admitted.append(concept)
            for item in pool:
                item["expr"] = _rewrite_with_concept(item["expr"], body, cname, arg_dims, out_dim)
                item["formula"] = expr_to_str(item["expr"])
                item["dl"] = description_length(item["expr"], library_size=len(self.concepts))
        return admitted

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "counter": self._counter,
            "concepts": [c.to_dict() for c in self.concepts],
            "verified_theorems": [
                {
                    "task": th["task"],
                    "formula": th["formula"],
                    "dl": round(float(th["dl"]), 3),
                    "status": th.get("status", "PROVED_UNCONDITIONAL"),
                    "precondition": th.get("precondition"),
                    "expr": expr_to_dict(th["expr"]),
                }
                for th in self.verified_theorems
            ],
            "validated_laws": [
                {
                    "task": lw["task"],
                    "formula": lw["formula"],
                    "dl": round(float(lw["dl"]), 3),
                    "mse_ood": float(lw.get("mse_ood", 0.0)),
                    "delta_mdl_bits": float(lw.get("delta_mdl_bits", 0.0)),
                    "precondition": lw.get("precondition"),
                    "expr": expr_to_dict(lw["expr"]),
                }
                for lw in self.validated_laws
            ],
            "ephemeral_conjectures": list(self.ephemeral_conjectures),
        }

    def dump(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "ScienceLibrary":
        if not isinstance(obj, dict):
            raise ValueError("Library payload must be a JSON object")
        if obj.get("schema") != cls.SCHEMA:
            raise ValueError(f"Unsupported library schema: {obj.get('schema')!r}")
        concepts_raw = obj.get("concepts", [])
        th_raw = obj.get("verified_theorems", [])
        lw_raw = obj.get("validated_laws", [])
        if not isinstance(concepts_raw, list) or not isinstance(th_raw, list) or not isinstance(lw_raw, list):
            raise ValueError("Library collections must be lists")
        if len(concepts_raw) > MAX_CONCEPTS:
            raise ValueError(f"Too many concepts (max {MAX_CONCEPTS})")
        if len(th_raw) > MAX_ENTRIES or len(lw_raw) > MAX_ENTRIES:
            raise ValueError(f"Too many library entries (max {MAX_ENTRIES})")

        lib = cls()
        lib._counter = int(obj.get("counter", 0))
        lib.concepts = [LearnedConcept.from_dict(c) for c in concepts_raw]

        for th in th_raw:
            ex = expr_from_dict(th["expr"])
            _validate_ast_bounds(ex)
            status = str(th.get("status", "PROVED_UNCONDITIONAL"))
            if status not in ("PROVED_UNCONDITIONAL", "PROVED_CONDITIONAL_DOMAIN"):
                raise ValueError(f"Invalid verified_theorem status on import: {status!r}")
            lib.verified_theorems.append(
                {
                    "task": str(th["task"]),
                    "formula": expr_to_str(ex),
                    "dl": float(th.get("dl", description_length(ex, library_size=len(lib.concepts)))),
                    "status": status,
                    "precondition": th.get("precondition"),
                    "expr": ex,
                }
            )

        for lw in lw_raw:
            ex = expr_from_dict(lw["expr"])
            _validate_ast_bounds(ex)
            lib.validated_laws.append(
                {
                    "task": str(lw["task"]),
                    "formula": expr_to_str(ex),
                    "dl": float(lw.get("dl", description_length(ex, library_size=len(lib.concepts)))),
                    "mse_ood": float(lw.get("mse_ood", 0.0)),
                    "delta_mdl_bits": float(lw.get("delta_mdl_bits", 0.0)),
                    "precondition": lw.get("precondition"),
                    "expr": ex,
                }
            )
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
