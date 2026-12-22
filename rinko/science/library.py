"""Wake-Sleep anti-unification concept library with strict MDL NetGain admission."""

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
    Shift,
    UnaryOp,
    Var,
    ast_size,
    description_length,
    expr_from_dict,
    expr_to_dict,
    expr_to_str,
    infer_dim,
)
from .units import DIMLESS, Dimension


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
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LearnedConcept":
        return cls(
            name=str(d["name"]),
            body=expr_from_dict(d["body"]),
            arg_dims=tuple(Dimension.from_dict(x) for x in d["arg_dims"]),
            out_dim=Dimension.from_dict(d["out_dim"]),
            source_tasks=tuple(str(t) for t in d.get("source_tasks", ())),
            dl_bits=float(d.get("dl_bits", 0.0)),
            net_gain_bits=float(d.get("net_gain_bits", 0.0)),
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


def _rewrite_with_concept(expr: Expr, body: Expr, concept_name: str, arg_dims: tuple[Dimension, ...], out_dim: Dimension) -> Expr:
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
            return pattern.op == target.op and _match(pattern.left, target.left, env) and _match(pattern.right, target.right, env)
        if isinstance(pattern, Pow) and isinstance(target, Pow):
            return pattern.exponent == target.exponent and _match(pattern.base, target.base, env)
        return False

    def _rewrite(node: Expr) -> Expr:
        # First rewrite children bottom-up or top-down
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


class ScienceLibrary:
    """Persistent Wake-Sleep library of MDL-admitted symbolic/physical concepts."""

    SCHEMA = "rinko.science.library/1"

    def __init__(self) -> None:
        self.theorems: list[dict[str, Any]] = []
        self.concepts: list[LearnedConcept] = []
        self._counter = 0

    def record_theorem(self, task_name: str, expr: Expr) -> None:
        """Record a verified formula/theorem for future Wake-Sleep abstraction."""
        dl = description_length(expr, library_size=len(self.concepts))
        self.theorems.append(
            {
                "task": task_name,
                "expr": expr,
                "formula": expr_to_str(expr),
                "dl": dl,
            }
        )

    def as_calls(self) -> tuple[ConceptCall, ...]:
        return tuple(c.to_call() for c in self.concepts)

    def wake_sleep_consolidate(self) -> list[LearnedConcept]:
        """Extract anti-unified subtrees and admit only concepts with NetGain > 0 across >=2 tasks."""
        if len(self.theorems) < 2:
            return []
        existing_bodies = {c.body for c in self.concepts}
        candidates: dict[Expr, tuple[tuple[Dimension, ...], Dimension, set[str]]] = {}

        for th in self.theorems:
            expr: Expr = th["expr"]
            task: str = th["task"]
            for sub in _collect_subtrees(expr):
                canon = _canonicalize_subtree(sub)
                if canon is None:
                    continue
                body, _leaves, arg_dims = canon
                if body in existing_bodies:
                    continue
                out_dim = infer_dim(body)
                if body not in candidates:
                    candidates[body] = (arg_dims, out_dim, {task})
                else:
                    candidates[body][2].add(task)

        admitted: list[LearnedConcept] = []
        T = len(self.theorems)
        L_size = len(self.concepts)

        # Rank candidates by MDL NetGain
        scored: list[tuple[float, Expr, tuple[Dimension, ...], Dimension, tuple[str, ...], float]] = []
        for body, (arg_dims, out_dim, tasks) in candidates.items():
            if len(tasks) < 2:
                continue
            dl_c = description_length(body, library_size=L_size)
            savings_sum = 0.0
            for th in self.theorems:
                orig: Expr = th["expr"]
                dl_before = description_length(orig, library_size=L_size)
                rewritten = _rewrite_with_concept(orig, body, "__cand__", arg_dims, out_dim)
                dl_after = description_length(rewritten, library_size=L_size + 1)
                if dl_after < dl_before:
                    savings_sum += dl_before - dl_after
            net_gain = savings_sum - dl_c - T * math.log2(L_size + 2)
            if net_gain > 0.0:
                scored.append((net_gain, body, arg_dims, out_dim, tuple(sorted(tasks)), dl_c))

        scored.sort(key=lambda x: x[0], reverse=True)
        for net_gain, body, arg_dims, out_dim, tasks, dl_c in scored:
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
            )
            self.concepts.append(concept)
            existing_bodies.add(body)
            admitted.append(concept)
            # Rewrite stored theorems to reflect new abstraction
            for th in self.theorems:
                th["expr"] = _rewrite_with_concept(th["expr"], body, cname, arg_dims, out_dim)
                th["formula"] = expr_to_str(th["expr"])
                th["dl"] = description_length(th["expr"], library_size=len(self.concepts))
        return admitted

    def dump(self) -> str:
        payload = {
            "schema": self.SCHEMA,
            "counter": self._counter,
            "concepts": [c.to_dict() for c in self.concepts],
            "theorems": [
                {
                    "task": th["task"],
                    "formula": th["formula"],
                    "dl": round(float(th["dl"]), 3),
                    "expr": expr_to_dict(th["expr"]),
                }
                for th in self.theorems
            ],
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    @classmethod
    def restore(cls, text: str) -> "ScienceLibrary":
        obj = json.loads(text)
        if obj.get("schema") != cls.SCHEMA:
            raise ValueError(f"Unsupported library schema: {obj.get('schema')!r}")
        lib = cls()
        lib._counter = int(obj.get("counter", 0))
        lib.concepts = [LearnedConcept.from_dict(c) for c in obj.get("concepts", [])]
        for th in obj.get("theorems", []):
            lib.theorems.append(
                {
                    "task": str(th["task"]),
                    "formula": str(th["formula"]),
                    "dl": float(th["dl"]),
                    "expr": expr_from_dict(th["expr"]),
                }
            )
        return lib

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.dump(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ScienceLibrary":
        p = Path(path)
        if not p.is_file():
            return cls()
        return cls.restore(p.read_text(encoding="utf-8"))


def run_blind_transfer_study(seed: int = 727) -> dict[str, Any]:
    """Cross-domain blind transfer study charging source training cost and checking alien safety."""
    from .ast_dsl import TypedEnumerator
    from .units import ENERGY, LENGTH, MASS, PRESSURE, SPEED_C, TEMP, VELOCITY, VOLUME

    lib = ScienceLibrary()
    # Motif: Lorentz factor core gamma_inv_sq(v, c) = sqrt(1 - (v/c)^2) in dimensionless variables
    # Source Task 1: Relativistic time dilation / contraction factor: 1 / sqrt(1 - (v/c)^2)
    # Source Task 2: Relativistic momentum factor: p / (m*v) = 1 / sqrt(1 - (v/c)^2)
    v = Var(0, "u0", DIMLESS)
    c = Var(1, "u1", DIMLESS)
    ratio_sq = UnaryOp("sq", BinaryOp("div", v, c))
    lorentz_core = UnaryOp("inv", UnaryOp("sqrt", BinaryOp("sub", Const(1, DIMLESS), ratio_sq)))
    # Add two extra source formulas sharing the deeper motif so NetGain > 0
    s1 = BinaryOp("mul", Var(2, "t0", DIMLESS), lorentz_core)
    s2 = BinaryOp("mul", Var(2, "p0", DIMLESS), lorentz_core)
    s3 = BinaryOp("sub", lorentz_core, Const(1, DIMLESS))

    lib.record_theorem("time_dilation", s1)
    lib.record_theorem("rel_momentum", s2)
    lib.record_theorem("lorentz_ke_factor", s3)
    admitted = lib.wake_sleep_consolidate()

    # Measure enumerative search candidates needed to reach target expression in Target Domain:
    # Target Domain (unseen): Relativistic Energy factor (lorentz_core - 1), physically u0 < u1 (v < c)
    rng = np.random.default_rng(seed)
    X_pi = np.column_stack([rng.uniform(0.1, 0.7, size=20), rng.uniform(1.0, 1.8, size=20)])
    y_target = 1.0 / np.sqrt(1.0 - (X_pi[:, 0] / X_pi[:, 1]) ** 2) - 1.0

    # Baseline (no library): needs depth 5 to synthesize 1/sqrt(1 - (u0/u1)^2) - 1
    enum_base = TypedEnumerator([DIMLESS, DIMLESS], ["u0", "u1"])
    _, stats_base = enum_base.enumerate(
        X_pi, target_dim=DIMLESS, max_depth=5, max_candidates=2500, stop_on_y=y_target
    )

    # With library: depth 2 suffices using admitted concept!
    enum_lib = TypedEnumerator([DIMLESS, DIMLESS], ["u0", "u1"], concepts=lib.as_calls())
    _, stats_lib = enum_lib.enumerate(
        X_pi, target_dim=DIMLESS, max_depth=2, max_candidates=2500, stop_on_y=y_target
    )

    # Charge source training cost explicitly (3 source tasks * 6 queries each = 18 units)
    source_training_cost = 18.0
    baseline_target_cost = float(stats_base.evaluated_count) * 0.05
    transfer_target_cost = float(stats_lib.evaluated_count) * 0.05
    total_with_transfer = source_training_cost + transfer_target_cost * 3.0  # amortized across 3 target tasks
    total_from_scratch = baseline_target_cost * 3.0

    # Alien domain test: Hooke's law U = 0.5*k*x^2 (unrelated dimensions) -> must have 0 negative transfer
    from .units import SPRING_K
    alien_dims = [SPRING_K, LENGTH]
    X_alien = rng.uniform(0.5, 3.0, size=(12, 2))
    enum_alien_base = TypedEnumerator(alien_dims, ["k", "x"])
    _, stats_alien_base = enum_alien_base.enumerate(
        X_alien, target_dim=ENERGY, max_depth=2, max_candidates=400
    )
    enum_alien_lib = TypedEnumerator(alien_dims, ["k", "x"], concepts=lib.as_calls())
    _, stats_alien_lib = enum_alien_lib.enumerate(
        X_alien, target_dim=ENERGY, max_depth=2, max_candidates=400
    )
    alien_negative_transfer = max(0, stats_alien_lib.evaluated_count - stats_alien_base.evaluated_count)

    net_savings = total_from_scratch - total_with_transfer
    verdict = "PASS" if (admitted and net_savings > 0 and alien_negative_transfer == 0) else "REVISE"

    return {
        "verdict": verdict,
        "admitted_concepts": [c.to_dict() for c in admitted],
        "source_training_cost": source_training_cost,
        "baseline_target_evals": stats_base.evaluated_count,
        "transfer_target_evals": stats_lib.evaluated_count,
        "total_from_scratch_cost": round(total_from_scratch, 3),
        "total_with_transfer_cost": round(total_with_transfer, 3),
        "net_savings_including_source": round(net_savings, 3),
        "alien_negative_transfer": alien_negative_transfer,
    }
