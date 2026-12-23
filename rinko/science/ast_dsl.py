"""Dimension-typed symbolic-differential AST DSL and observational-equivalence enumerator."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from time import perf_counter
from typing import Any, Callable, Sequence

import numpy as np
import sympy as sp

from .units import DIMLESS, Dimension


class DimensionTypeError(TypeError):
    """Raised when an AST violates physical dimensional typing rules."""


class Expr:
    """Base class for typed symbolic-differential expressions."""

    def to_dict(self) -> dict[str, Any]:
        return expr_to_dict(self)


@dataclass(frozen=True, slots=True)
class Var(Expr):
    index: int
    name: str = ""
    dim: Dimension = DIMLESS

    def label(self, var_names: Sequence[str] | None = None) -> str:
        if var_names and 0 <= self.index < len(var_names):
            return var_names[self.index]
        return self.name or f"x{self.index}"


@dataclass(frozen=True, slots=True)
class Const(Expr):
    value: Fraction | float
    dim: Dimension = DIMLESS
    symbol: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.value, int) and not isinstance(self.value, bool):
            object.__setattr__(self, "value", Fraction(self.value, 1))

    @property
    def numeric(self) -> float:
        return float(self.value)


@dataclass(frozen=True, slots=True)
class UnaryOp(Expr):
    op: str
    child: Expr

    def __post_init__(self) -> None:
        if self.op not in ("neg", "inv", "sq", "sqrt", "sin", "cos", "exp", "log"):
            raise ValueError(f"Unsupported UnaryOp: {self.op!r}")
        infer_dim(self)


@dataclass(frozen=True, slots=True)
class BinaryOp(Expr):
    op: str
    left: Expr
    right: Expr

    def __post_init__(self) -> None:
        if self.op not in ("add", "sub", "mul", "div"):
            raise ValueError(f"Unsupported BinaryOp: {self.op!r}")
        infer_dim(self)


@dataclass(frozen=True, slots=True)
class Pow(Expr):
    base: Expr
    exponent: Fraction

    def __post_init__(self) -> None:
        if not isinstance(self.exponent, Fraction):
            object.__setattr__(self, "exponent", Fraction(self.exponent).limit_denominator(24))
        infer_dim(self)


@dataclass(frozen=True, slots=True)
class Diff(Expr):
    expr: Expr
    var_index: int
    var_name: str = ""
    var_dim: Dimension = DIMLESS

    def __post_init__(self) -> None:
        infer_dim(self)


@dataclass(frozen=True, slots=True)
class Shift(Expr):
    expr: Expr
    var_index: int
    step: int = 1

    def __post_init__(self) -> None:
        infer_dim(self)


@dataclass(frozen=True, slots=True)
class ConceptCall(Expr):
    name: str
    args: tuple[Expr, ...]
    body: Expr
    arg_dims: tuple[Dimension, ...]
    out_dim: Dimension

    def __post_init__(self) -> None:
        infer_dim(self)


def infer_dim(expr: Expr) -> Dimension:
    """Static dimensional type-checker and dimension inference."""
    if isinstance(expr, Var):
        return expr.dim
    if isinstance(expr, Const):
        return expr.dim
    if isinstance(expr, UnaryOp):
        d = infer_dim(expr.child)
        if expr.op == "neg":
            return d
        if expr.op == "inv":
            return d.inverse()
        if expr.op == "sq":
            return d ** 2
        if expr.op == "sqrt":
            return d ** Fraction(1, 2)
        # Transcendental operators require strictly dimensionless arguments
        if not d.is_dimensionless:
            raise DimensionTypeError(
                f"Operator '{expr.op}' requires dimensionless input, got [{d.pretty()}]"
            )
        return DIMLESS
    if isinstance(expr, BinaryOp):
        dl = infer_dim(expr.left)
        dr = infer_dim(expr.right)
        if expr.op in ("add", "sub"):
            if dl != dr:
                raise DimensionTypeError(
                    f"Cannot {expr.op} incompatible dimensions [{dl.pretty()}] and [{dr.pretty()}]"
                )
            return dl
        if expr.op == "mul":
            return dl * dr
        if expr.op == "div":
            return dl / dr
    if isinstance(expr, Pow):
        db = infer_dim(expr.base)
        return db ** expr.exponent
    if isinstance(expr, Diff):
        return infer_dim(expr.expr) / expr.var_dim
    if isinstance(expr, Shift):
        return infer_dim(expr.expr)
    if isinstance(expr, ConceptCall):
        if len(expr.args) != len(expr.arg_dims):
            raise DimensionTypeError(
                f"Concept '{expr.name}' expects {len(expr.arg_dims)} args, got {len(expr.args)}"
            )
        for idx, (arg, expected_d) in enumerate(zip(expr.args, expr.arg_dims)):
            actual_d = infer_dim(arg)
            if not expected_d.is_dimensionless and actual_d != expected_d:
                raise DimensionTypeError(
                    f"Concept '{expr.name}' arg {idx} expects [{expected_d.pretty()}], got [{actual_d.pretty()}]"
                )
        # Polymorphic dimensionless concept body: if all arg_dims are DIMLESS, propagate out_dim if
        # args are DIMLESS, else compute body dim with substituted args.
        if all(d.is_dimensionless for d in expr.arg_dims) and any(
            not infer_dim(a).is_dimensionless for a in expr.args
        ):
            return infer_dim(substitute_concept(expr))
        return expr.out_dim
    raise TypeError(f"Unknown Expr node: {type(expr).__name__}")


def substitute_concept(call: ConceptCall) -> Expr:
    """Inline a ConceptCall by substituting its positional Var(i) with call.args[i]."""
    def _sub(node: Expr) -> Expr:
        if isinstance(node, Var):
            if 0 <= node.index < len(call.args):
                return call.args[node.index]
            return node
        if isinstance(node, Const):
            return node
        if isinstance(node, UnaryOp):
            return UnaryOp(node.op, _sub(node.child))
        if isinstance(node, BinaryOp):
            return BinaryOp(node.op, _sub(node.left), _sub(node.right))
        if isinstance(node, Pow):
            return Pow(_sub(node.base), node.exponent)
        if isinstance(node, Diff):
            return Diff(_sub(node.expr), node.var_index, node.var_name, node.var_dim)
        if isinstance(node, Shift):
            return Shift(_sub(node.expr), node.var_index, node.step)
        if isinstance(node, ConceptCall):
            return ConceptCall(
                node.name,
                tuple(_sub(a) for a in node.args),
                node.body,
                node.arg_dims,
                node.out_dim,
            )
        return node

    return _sub(call.body)


def eval_expr(expr: Expr, X: np.ndarray) -> np.ndarray:
    """Vectorized NumPy evaluation over X of shape (N, m)."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    n = arr.shape[0]
    with np.errstate(all="ignore"):
        if isinstance(expr, Var):
            return arr[:, expr.index].astype(float, copy=False)
        if isinstance(expr, Const):
            return np.full(n, expr.numeric, dtype=float)
        if isinstance(expr, UnaryOp):
            v = eval_expr(expr.child, arr)
            if expr.op == "neg":
                return -v
            if expr.op == "inv":
                return np.where(np.abs(v) > 1e-15, 1.0 / v, np.nan)
            if expr.op == "sq":
                return v * v
            if expr.op == "sqrt":
                return np.where(v >= 0.0, np.sqrt(np.maximum(v, 0.0)), np.nan)
            if expr.op == "sin":
                return np.sin(v)
            if expr.op == "cos":
                return np.cos(v)
            if expr.op == "exp":
                return np.exp(np.clip(v, -60.0, 60.0))
            if expr.op == "log":
                return np.where(v > 1e-15, np.log(np.maximum(v, 1e-15)), np.nan)
        if isinstance(expr, BinaryOp):
            lv = eval_expr(expr.left, arr)
            rv = eval_expr(expr.right, arr)
            if expr.op == "add":
                return lv + rv
            if expr.op == "sub":
                return lv - rv
            if expr.op == "mul":
                return lv * rv
            if expr.op == "div":
                return np.where(np.abs(rv) > 1e-15, lv / rv, np.nan)
        if isinstance(expr, Pow):
            bv = eval_expr(expr.base, arr)
            p = float(expr.exponent)
            if expr.exponent.denominator == 1:
                return np.power(bv, int(expr.exponent))
            return np.where(bv >= 0.0, np.power(np.maximum(bv, 0.0), p), np.nan)
        if isinstance(expr, Diff):
            # Symbolic differentiation via SymPy then evaluate
            sym = to_sympy(expr)
            syms = [sp.Symbol(f"x{i}") for i in range(arr.shape[1])]
            fn = sp.lambdify(syms, sym, modules=["numpy"])
            cols = [arr[:, i] for i in range(arr.shape[1])]
            out = np.asarray(fn(*cols), dtype=float)
            if out.ndim == 0:
                return np.full(n, float(out), dtype=float)
            return out
        if isinstance(expr, Shift):
            vals = eval_expr(expr.expr, arr)
            return np.roll(vals, -expr.step)
        if isinstance(expr, ConceptCall):
            return eval_expr(substitute_concept(expr), arr)
    raise TypeError(f"Cannot evaluate {type(expr).__name__}")


def to_sympy(expr: Expr, var_names: Sequence[str] | None = None) -> sp.Expr:
    """Convert an AST expression into a SymPy expression."""
    if isinstance(expr, Var):
        return sp.Symbol(expr.label(var_names), real=True)
    if isinstance(expr, Const):
        if expr.symbol == "pi":
            return sp.pi
        if isinstance(expr.value, Fraction):
            return sp.Rational(expr.value.numerator, expr.value.denominator)
        return sp.Float(expr.value)
    if isinstance(expr, UnaryOp):
        c = to_sympy(expr.child, var_names)
        if expr.op == "neg":
            return -c
        if expr.op == "inv":
            return 1 / c
        if expr.op == "sq":
            return c ** 2
        if expr.op == "sqrt":
            return sp.sqrt(c)
        if expr.op == "sin":
            return sp.sin(c)
        if expr.op == "cos":
            return sp.cos(c)
        if expr.op == "exp":
            return sp.exp(c)
        if expr.op == "log":
            return sp.log(c)
    if isinstance(expr, BinaryOp):
        l = to_sympy(expr.left, var_names)
        r = to_sympy(expr.right, var_names)
        if expr.op == "add":
            return l + r
        if expr.op == "sub":
            return l - r
        if expr.op == "mul":
            return l * r
        if expr.op == "div":
            return l / r
    if isinstance(expr, Pow):
        b = to_sympy(expr.base, var_names)
        return b ** sp.Rational(expr.exponent.numerator, expr.exponent.denominator)
    if isinstance(expr, Diff):
        v = sp.Symbol(
            var_names[expr.var_index]
            if var_names and 0 <= expr.var_index < len(var_names)
            else (expr.var_name or f"x{expr.var_index}"),
            real=True,
        )
        return sp.diff(to_sympy(expr.expr, var_names), v)
    if isinstance(expr, Shift):
        return to_sympy(expr.expr, var_names)
    if isinstance(expr, ConceptCall):
        return to_sympy(substitute_concept(expr), var_names)
    raise TypeError(f"Cannot convert {type(expr).__name__} to SymPy")


def expr_to_str(expr: Expr, var_names: Sequence[str] | None = None) -> str:
    """Human-readable expression string."""
    if isinstance(expr, Var):
        return expr.label(var_names)
    if isinstance(expr, Const):
        if expr.symbol:
            return expr.symbol
        if isinstance(expr.value, Fraction):
            return str(expr.value.numerator) if expr.value.denominator == 1 else f"({expr.value})"
        return f"{expr.value:.6g}"
    if isinstance(expr, UnaryOp):
        s = expr_to_str(expr.child, var_names)
        if expr.op == "neg":
            return f"(-{s})"
        if expr.op == "inv":
            return f"(1 / {s})"
        if expr.op == "sq":
            return f"({s})^2"
        return f"{expr.op}({s})"
    if isinstance(expr, BinaryOp):
        ls = expr_to_str(expr.left, var_names)
        rs = expr_to_str(expr.right, var_names)
        sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[expr.op]
        return f"({ls} {sym} {rs})"
    if isinstance(expr, Pow):
        bs = expr_to_str(expr.base, var_names)
        p = expr.exponent
        return f"({bs})^{p.numerator}" if p.denominator == 1 else f"({bs})^({p})"
    if isinstance(expr, Diff):
        vn = (
            var_names[expr.var_index]
            if var_names and 0 <= expr.var_index < len(var_names)
            else (expr.var_name or f"x{expr.var_index}")
        )
        return f"d({expr_to_str(expr.expr, var_names)})/d{vn}"
    if isinstance(expr, Shift):
        return f"shift({expr_to_str(expr.expr, var_names)}, {expr.step})"
    if isinstance(expr, ConceptCall):
        args_s = ", ".join(expr_to_str(a, var_names) for a in expr.args)
        return f"{expr.name}({args_s})"
    return str(expr)


def ast_size(expr: Expr) -> int:
    if isinstance(expr, (Var, Const)):
        return 1
    if isinstance(expr, (UnaryOp, Pow, Diff, Shift)):
        child = expr.child if isinstance(expr, UnaryOp) else (expr.base if isinstance(expr, Pow) else expr.expr)
        return 1 + ast_size(child)
    if isinstance(expr, BinaryOp):
        return 1 + ast_size(expr.left) + ast_size(expr.right)
    if isinstance(expr, ConceptCall):
        return 1 + sum(ast_size(a) for a in expr.args)
    return 1


def has_var(expr: Expr) -> bool:
    """Return True iff expr contains at least one Var node."""
    if isinstance(expr, Var):
        return True
    if isinstance(expr, Const):
        return False
    if isinstance(expr, UnaryOp):
        return has_var(expr.child)
    if isinstance(expr, BinaryOp):
        return has_var(expr.left) or has_var(expr.right)
    if isinstance(expr, Pow):
        return has_var(expr.base)
    if isinstance(expr, (Diff, Shift)):
        return has_var(expr.expr)
    if isinstance(expr, ConceptCall):
        return any(has_var(a) for a in expr.args)
    return False


def used_var_indices(expr: Expr) -> tuple[int, ...]:
    """Return sorted unique Var.index values referenced after unfolding ConceptCalls."""
    found: set[int] = set()

    def _walk(node: Expr) -> None:
        if isinstance(node, Var):
            found.add(node.index)
        elif isinstance(node, UnaryOp):
            _walk(node.child)
        elif isinstance(node, BinaryOp):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, Pow):
            _walk(node.base)
        elif isinstance(node, (Diff, Shift)):
            _walk(node.expr)
        elif isinstance(node, ConceptCall):
            _walk(substitute_concept(node))

    _walk(expr)
    return tuple(sorted(found))


def ast_depth(expr: Expr) -> int:
    if isinstance(expr, (Var, Const)):
        return 0
    if isinstance(expr, (UnaryOp, Pow, Diff, Shift)):
        child = expr.child if isinstance(expr, UnaryOp) else (expr.base if isinstance(expr, Pow) else expr.expr)
        return 1 + ast_depth(child)
    if isinstance(expr, BinaryOp):
        return 1 + max(ast_depth(expr.left), ast_depth(expr.right))
    if isinstance(expr, ConceptCall):
        return 1 + (max((ast_depth(a) for a in expr.args), default=0))
    return 0


def description_length(
    expr: Expr,
    *,
    vocab_size: int = 12,
    library_size: int = 0,
    n_samples: int | None = None,
) -> float:
    """Exact bit-level description length DL(e) combining operator coding and constant complexity."""
    op_bits = math.log2(max(2, vocab_size + library_size))
    float_bits = 0.5 * math.log2(max(4, n_samples)) if n_samples else 8.0
    total = 0.0

    def _walk(node: Expr) -> None:
        nonlocal total
        total += op_bits
        if isinstance(node, Var):
            return
        if isinstance(node, Const):
            if node.symbol == "pi":
                total += 2.0
            elif isinstance(node.value, Fraction):
                p, q = abs(node.value.numerator), node.value.denominator
                total += 1.0 + math.log2(p + 1) + math.log2(q)
            else:
                total += float_bits
            return
        if isinstance(node, UnaryOp):
            _walk(node.child)
            return
        if isinstance(node, BinaryOp):
            _walk(node.left)
            _walk(node.right)
            return
        if isinstance(node, Pow):
            p, q = abs(node.exponent.numerator), node.exponent.denominator
            total += 1.0 + math.log2(p + 1) + math.log2(q)
            _walk(node.base)
            return
        if isinstance(node, (Diff, Shift)):
            _walk(node.expr)
            return
        if isinstance(node, ConceptCall):
            for a in node.args:
                _walk(a)
            return

    _walk(expr)
    return total


def expr_to_dict(expr: Expr) -> dict[str, Any]:
    if isinstance(expr, Var):
        return {"type": "Var", "index": expr.index, "name": expr.name, "dim": expr.dim.to_dict()}
    if isinstance(expr, Const):
        val: Any = str(expr.value) if isinstance(expr.value, Fraction) else float(expr.value)
        return {
            "type": "Const",
            "value": val,
            "is_frac": isinstance(expr.value, Fraction),
            "dim": expr.dim.to_dict(),
            "symbol": expr.symbol,
        }
    if isinstance(expr, UnaryOp):
        return {"type": "UnaryOp", "op": expr.op, "child": expr_to_dict(expr.child)}
    if isinstance(expr, BinaryOp):
        return {
            "type": "BinaryOp",
            "op": expr.op,
            "left": expr_to_dict(expr.left),
            "right": expr_to_dict(expr.right),
        }
    if isinstance(expr, Pow):
        return {"type": "Pow", "base": expr_to_dict(expr.base), "exponent": str(expr.exponent)}
    if isinstance(expr, Diff):
        return {
            "type": "Diff",
            "expr": expr_to_dict(expr.expr),
            "var_index": expr.var_index,
            "var_name": expr.var_name,
            "var_dim": expr.var_dim.to_dict(),
        }
    if isinstance(expr, Shift):
        return {"type": "Shift", "expr": expr_to_dict(expr.expr), "var_index": expr.var_index, "step": expr.step}
    if isinstance(expr, ConceptCall):
        return {
            "type": "ConceptCall",
            "name": expr.name,
            "args": [expr_to_dict(a) for a in expr.args],
            "body": expr_to_dict(expr.body),
            "arg_dims": [d.to_dict() for d in expr.arg_dims],
            "out_dim": expr.out_dim.to_dict(),
        }
    raise TypeError(f"Cannot serialize {type(expr).__name__}")


def expr_from_dict(d: dict[str, Any]) -> Expr:
    t = d["type"]
    if t == "Var":
        return Var(int(d["index"]), str(d.get("name", "")), Dimension.from_dict(d.get("dim", {})))
    if t == "Const":
        val: Fraction | float = Fraction(d["value"]) if d.get("is_frac") else float(d["value"])
        return Const(val, Dimension.from_dict(d.get("dim", {})), str(d.get("symbol", "")))
    if t == "UnaryOp":
        return UnaryOp(str(d["op"]), expr_from_dict(d["child"]))
    if t == "BinaryOp":
        return BinaryOp(str(d["op"]), expr_from_dict(d["left"]), expr_from_dict(d["right"]))
    if t == "Pow":
        return Pow(expr_from_dict(d["base"]), Fraction(d["exponent"]))
    if t == "Diff":
        return Diff(
            expr_from_dict(d["expr"]),
            int(d["var_index"]),
            str(d.get("var_name", "")),
            Dimension.from_dict(d.get("var_dim", {})),
        )
    if t == "Shift":
        return Shift(expr_from_dict(d["expr"]), int(d["var_index"]), int(d.get("step", 1)))
    if t == "ConceptCall":
        return ConceptCall(
            str(d["name"]),
            tuple(expr_from_dict(a) for a in d["args"]),
            expr_from_dict(d["body"]),
            tuple(Dimension.from_dict(x) for x in d["arg_dims"]),
            Dimension.from_dict(d["out_dim"]),
        )
    raise ValueError(f"Unknown serialized Expr type: {t!r}")


@dataclass(frozen=True, slots=True)
class EnumerationStats:
    raw_candidates_considered: int
    type_rejected: int
    evaluated_count: int
    obs_pruned: int
    unique_kept: int

    @property
    def pruning_ratio(self) -> float:
        if self.raw_candidates_considered <= 0:
            return 0.0
        return 1.0 - (self.unique_kept / self.raw_candidates_considered)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_candidates_considered": self.raw_candidates_considered,
            "type_rejected": self.type_rejected,
            "evaluated_count": self.evaluated_count,
            "obs_pruned": self.obs_pruned,
            "unique_kept": self.unique_kept,
            "pruning_ratio": round(self.pruning_ratio, 6),
        }


def _contains_concept_call(expr: Expr) -> bool:
    """Return True iff expr contains any ConceptCall node."""
    if isinstance(expr, ConceptCall):
        return True
    if isinstance(expr, UnaryOp):
        return _contains_concept_call(expr.child)
    if isinstance(expr, BinaryOp):
        return _contains_concept_call(expr.left) or _contains_concept_call(expr.right)
    if isinstance(expr, Pow):
        return _contains_concept_call(expr.base)
    if isinstance(expr, (Diff, Shift)):
        return _contains_concept_call(expr.expr)
    return False


class TypedEnumerator:
    """Bottom-up dimension-typed enumerator with observational-equivalence pruning."""

    def __init__(
        self,
        var_dims: Sequence[Dimension],
        var_names: Sequence[str] | None = None,
        *,
        unary_ops: Sequence[str] = ("neg", "inv", "sq", "sqrt", "sin", "cos", "exp", "log"),
        binary_ops: Sequence[str] = ("add", "sub", "mul", "div"),
        constants: Sequence[Fraction] = (Fraction(1), Fraction(2)),
        concepts: Sequence[ConceptCall] = (),
        tol: float = 1e-7,
        beam_per_dim: int | None = None,
    ) -> None:
        self.var_dims = tuple(var_dims)
        self.var_names = tuple(var_names) if var_names else tuple(f"x{i}" for i in range(len(self.var_dims)))
        self.unary_ops = tuple(unary_ops)
        self.binary_ops = tuple(binary_ops)
        self.constants = tuple(constants)
        self.concepts = tuple(concepts)
        self.tol = tol
        self.beam_per_dim = beam_per_dim

    def _fingerprint(self, vec: np.ndarray, dim: Dimension) -> tuple[Dimension, tuple[int, ...]] | None:
        if not np.all(np.isfinite(vec)):
            return None
        if np.max(np.abs(vec)) > 1e12:
            return None
        scale = max(1.0, float(np.max(np.abs(vec))))
        q = tuple(int(round(float(v) / (self.tol * scale))) for v in vec)
        return (dim, q)

    def _eval_node_incremental(
        self, expr: Expr, X: np.ndarray, vec_cache: dict[int, np.ndarray]
    ) -> np.ndarray:
        if isinstance(expr, Var):
            return X[:, expr.index]
        if isinstance(expr, Const):
            val = math.pi if expr.symbol == "pi" else float(expr.value)
            return np.full(X.shape[0], val, dtype=float)
        if isinstance(expr, UnaryOp):
            v = vec_cache.get(id(expr.child))
            if v is None:
                return eval_expr(expr, X)
            if expr.op == "neg":
                return -v
            if expr.op == "inv":
                return np.where(np.abs(v) > 1e-15, 1.0 / np.where(np.abs(v) > 1e-15, v, 1.0), np.nan)
            if expr.op == "sq":
                return v * v
            if expr.op == "sqrt":
                return np.where(v >= 0.0, np.sqrt(np.maximum(v, 0.0)), np.nan)
            if expr.op == "sin":
                return np.sin(v)
            if expr.op == "cos":
                return np.cos(v)
            if expr.op == "exp":
                return np.exp(np.clip(v, -60.0, 60.0))
            if expr.op == "log":
                return np.where(v > 1e-15, np.log(np.maximum(v, 1e-15)), np.nan)
        if isinstance(expr, BinaryOp):
            lv = vec_cache.get(id(expr.left))
            rv = vec_cache.get(id(expr.right))
            if lv is None or rv is None:
                return eval_expr(expr, X)
            if expr.op == "add":
                return lv + rv
            if expr.op == "sub":
                return lv - rv
            if expr.op == "mul":
                return lv * rv
            if expr.op == "div":
                return np.where(np.abs(rv) > 1e-15, lv / np.where(np.abs(rv) > 1e-15, rv, 1.0), np.nan)
        if isinstance(expr, ConceptCall):
            arg_vecs = [vec_cache.get(id(a)) for a in expr.args]
            if all(av is not None for av in arg_vecs):
                arg_mat = np.column_stack(arg_vecs)  # type: ignore[arg-type]
                return eval_expr(expr.body, arg_mat)
        return eval_expr(expr, X)

    def enumerate(
        self,
        X_obs: np.ndarray,
        *,
        target_dim: Dimension | None = None,
        max_depth: int = 3,
        max_candidates: int = 1200,
        max_evals: int | None = None,
        timeout_ms: float | None = None,
        deadline: float | None = None,
        stop_callback: Callable[[Expr, np.ndarray, int], bool] | None = None,
        return_vectors: bool = False,
    ) -> tuple[list[Expr], EnumerationStats] | tuple[list[Expr], EnumerationStats, dict[int, np.ndarray]]:
        if timeout_ms is not None:
            if not math.isfinite(timeout_ms) or timeout_ms < 0:
                raise ValueError("timeout_ms must be finite and non-negative")
            local_end = perf_counter() + timeout_ms / 1000.0
            deadline = local_end if deadline is None else min(deadline, local_end)
        X = np.asarray(X_obs, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        seen_fp: dict[tuple[Dimension, tuple[int, ...]], float] = {}
        buckets: dict[int, dict[Dimension, list[Expr]]] = {}
        all_kept: list[Expr] = []
        filtered: list[Expr] = []
        vec_cache: dict[int, np.ndarray] = {}

        raw_considered = 0
        type_rejected = 0
        evaluated_count = 0
        obs_pruned = 0
        stop_requested = False

        vocab = len(self.var_dims) + len(self.constants) + len(self.unary_ops) + len(self.binary_ops)

        def budget_exhausted() -> bool:
            if stop_requested or len(all_kept) >= max_candidates:
                return True
            if max_evals is not None and evaluated_count >= max_evals:
                return True
            if deadline is not None and perf_counter() >= deadline:
                return True
            return False

        def try_admit(expr: Expr, depth: int) -> bool:
            nonlocal evaluated_count, obs_pruned, stop_requested
            if budget_exhausted():
                return False
            dim = infer_dim(expr)
            vec = self._eval_node_incremental(expr, X, vec_cache)
            evaluated_count += 1
            fp = self._fingerprint(vec, dim)
            if fp is None:
                obs_pruned += 1
                return False
            dl = description_length(expr, vocab_size=vocab, library_size=len(self.concepts))
            prev_dl = seen_fp.get(fp)
            if prev_dl is not None and dl >= prev_dl - 1e-9:
                obs_pruned += 1
                return False
            seen_fp[fp] = dl
            vec_cache[id(expr)] = vec
            buckets.setdefault(depth, {}).setdefault(dim, []).append(expr)
            all_kept.append(expr)
            if target_dim is None or dim == target_dim:
                filtered.append(expr)
                if stop_callback is not None and stop_callback(expr, vec, evaluated_count):
                    stop_requested = True
            return True

        # Depth 0: Variables and Constants
        for i, d in enumerate(self.var_dims):
            if budget_exhausted():
                break
            raw_considered += 1
            try_admit(Var(i, self.var_names[i], d), 0)
        for c in self.constants:
            if budget_exhausted():
                break
            raw_considered += 1
            try_admit(Const(c, DIMLESS), 0)

        for depth in range(1, max_depth + 1):
            if budget_exhausted():
                break
            prev_nodes: list[tuple[Dimension, Expr]] = [
                (d, e)
                for prev_d in range(depth)
                for d, lst in buckets.get(prev_d, {}).items()
                for e in lst
            ]
            left_nodes = [
                (d, e)
                for d, lst in buckets.get(depth - 1, {}).items()
                for e in lst
            ]

            # Concepts applied to compatible nodes first so learned abstractions accelerate search
            for c in self.concepts:
                if budget_exhausted():
                    break
                if depth == max_depth and target_dim is not None and c.out_dim != target_dim:
                    continue
                arity = len(c.arg_dims)
                if arity == 1:
                    for d, e in left_nodes:
                        if budget_exhausted():
                            break
                        raw_considered += 1
                        if not has_var(e):
                            type_rejected += 1
                            continue
                        if not c.arg_dims[0].is_dimensionless and d != c.arg_dims[0]:
                            type_rejected += 1
                            continue
                        if c.arg_dims[0].is_dimensionless and not d.is_dimensionless:
                            type_rejected += 1
                            continue
                        try:
                            try_admit(
                                ConceptCall(c.name, (e,), c.body, c.arg_dims, c.out_dim),
                                depth,
                            )
                        except DimensionTypeError:
                            type_rejected += 1
                elif arity == 2:
                    for dl, le in left_nodes[:30]:
                        if budget_exhausted():
                            break
                        for dr, re in prev_nodes[:30]:
                            if budget_exhausted():
                                break
                            raw_considered += 1
                            if not (has_var(le) and has_var(re)):
                                type_rejected += 1
                                continue
                            if (not c.arg_dims[0].is_dimensionless and dl != c.arg_dims[0]) or (
                                not c.arg_dims[1].is_dimensionless and dr != c.arg_dims[1]
                            ):
                                type_rejected += 1
                                continue
                            if (c.arg_dims[0].is_dimensionless and not dl.is_dimensionless) or (
                                c.arg_dims[1].is_dimensionless and not dr.is_dimensionless
                            ):
                                type_rejected += 1
                                continue
                            try:
                                try_admit(
                                    ConceptCall(c.name, (le, re), c.body, c.arg_dims, c.out_dim),
                                    depth,
                                )
                            except DimensionTypeError:
                                type_rejected += 1

            # Unary ops on depth - 1 nodes
            for d, child in left_nodes:
                if budget_exhausted():
                    break
                for op in self.unary_ops:
                    if budget_exhausted():
                        break
                    raw_considered += 1
                    if op in ("sin", "cos", "exp", "log") and not d.is_dimensionless:
                        type_rejected += 1
                        continue
                    if depth == max_depth and target_dim is not None:
                        out_d = (
                            d
                            if op == "neg"
                            else d.inverse()
                            if op == "inv"
                            else d ** 2
                            if op == "sq"
                            else d ** Fraction(1, 2)
                            if op == "sqrt"
                            else DIMLESS
                        )
                        if out_d != target_dim:
                            type_rejected += 1
                            continue
                    try:
                        try_admit(UnaryOp(op, child), depth)
                    except DimensionTypeError:
                        type_rejected += 1

            # Binary ops combining left (at depth - 1) and right (at <= depth - 1)
            prev_strict = [
                (d, e)
                for prev_d in range(depth - 1)
                for d, lst in buckets.get(prev_d, {}).items()
                for e in lst
            ]
            for dl, le in left_nodes:
                if budget_exhausted():
                    break
                for dr, re in prev_nodes:
                    if budget_exhausted():
                        break
                    for op in self.binary_ops:
                        if budget_exhausted():
                            break
                        raw_considered += 1
                        if op in ("add", "sub") and dl != dr:
                            type_rejected += 1
                            continue
                        if depth == max_depth and target_dim is not None:
                            out_d = dl if op in ("add", "sub") else (dl * dr if op == "mul" else dl / dr)
                            if out_d != target_dim:
                                type_rejected += 1
                                continue
                        try:
                            try_admit(BinaryOp(op, le, re), depth)
                        except DimensionTypeError:
                            type_rejected += 1
                # Also try non-commutative (re, le) where re is strictly shallower than depth - 1
                for dr, re in prev_strict:
                    if budget_exhausted():
                        break
                    for op in ("sub", "div"):
                        if op not in self.binary_ops or budget_exhausted():
                            continue
                        raw_considered += 1
                        if op == "sub" and dl != dr:
                            type_rejected += 1
                            continue
                        if depth == max_depth and target_dim is not None:
                            out_d = dr if op == "sub" else (dr / dl)
                            if out_d != target_dim:
                                type_rejected += 1
                                continue
                        try:
                            try_admit(BinaryOp(op, re, le), depth)
                        except DimensionTypeError:
                            type_rejected += 1

            if budget_exhausted():
                break
            if self.beam_per_dim is not None and depth < max_depth and depth in buckets:
                for d_key, expr_list in buckets[depth].items():
                    if len(expr_list) > self.beam_per_dim:
                        prim_exprs = [e for e in expr_list if not _contains_concept_call(e)]
                        concept_exprs = [e for e in expr_list if _contains_concept_call(e)]
                        prim_exprs.sort(
                            key=lambda e: description_length(
                                e, vocab_size=vocab, library_size=len(self.concepts)
                            )
                        )
                        concept_exprs.sort(
                            key=lambda e: description_length(
                                e, vocab_size=vocab, library_size=len(self.concepts)
                            )
                        )
                        if not concept_exprs:
                            buckets[depth][d_key] = prim_exprs[: self.beam_per_dim]
                        else:
                            c_quota = min(len(concept_exprs), max(8, self.beam_per_dim // 2))
                            p_quota = self.beam_per_dim - c_quota
                            kept_p = prim_exprs[:p_quota]
                            rem = self.beam_per_dim - len(kept_p)
                            kept_c = concept_exprs[:rem]
                            buckets[depth][d_key] = (kept_c + kept_p)[: self.beam_per_dim]

        stats = EnumerationStats(
            raw_candidates_considered=raw_considered,
            type_rejected=type_rejected,
            evaluated_count=evaluated_count,
            obs_pruned=obs_pruned,
            unique_kept=len(filtered),
        )
        if return_vectors:
            return filtered, stats, {id(e): vec_cache[id(e)] for e in filtered}
        return filtered, stats
