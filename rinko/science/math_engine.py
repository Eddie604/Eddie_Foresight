"""Mathematical conjecture, counterexample hunting, domain splitting, and formal proof engine."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
import math
import re
from typing import Any, Callable, Sequence

import numpy as np
import sympy as sp
import z3

from .units import rref_rational


VALID_STATUSES = (
    "PROVED_UNCONDITIONAL",
    "PROVED_CONDITIONAL_DOMAIN",
    "PROVED_CONDITIONAL_AXIOM",
    "EMPIRICAL_FIT",
    "CONJECTURE_SURVIVED_FALSIFICATION",
    "REFUTED",
)

PROVED_STATUSES = (
    "PROVED_UNCONDITIONAL",
    "PROVED_CONDITIONAL_DOMAIN",
    "PROVED_CONDITIONAL_AXIOM",
)

_EXACT_INT_OR_FRAC_RE = re.compile(r"^\s*[+-]?\d+(?:\s*/\s*[1-9]\d*)?\s*$")


@dataclass(frozen=True, slots=True)
class Certificate:
    """Formal verification, empirical fit, or falsification certificate."""

    status: str
    statement: str
    formula: str
    engine: str
    precondition: str | None = None
    singularities: tuple[dict[str, Any], ...] = ()
    dof: int | None = None
    axiom_assumption: str | None = None
    counterexamples: tuple[dict[str, Any], ...] = ()
    obligations: tuple[dict[str, Any], ...] = ()
    proof_steps: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid certificate status: {self.status!r}")

    @property
    def is_proved(self) -> bool:
        return self.status in PROVED_STATUSES

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "statement": self.statement,
            "formula": self.formula,
            "precondition": self.precondition,
            "singularities": [dict(s) for s in self.singularities],
            "dof": self.dof,
            "axiom_assumption": self.axiom_assumption,
            "engine": self.engine,
            "is_proved": self.is_proved,
            "counterexamples": [dict(c) for c in self.counterexamples],
            "obligations": [dict(o) for o in self.obligations],
            "proof_steps": list(self.proof_steps),
        }


def parse_exact_sequence(seq: Sequence[Any]) -> list[Fraction]:
    """Strictly parse a sequence of exact integers or 'p/q' rationals; never truncate floats."""
    if not isinstance(seq, (list, tuple)):
        raise ValueError("Sequence must be a list or tuple of exact integers or 'p/q' rationals.")
    if len(seq) < 2:
        raise ValueError("Sequence must contain at least 2 terms.")
    if len(seq) > 256:
        raise ValueError("Sequence length exceeds maximum bound (256).")

    out: list[Fraction] = []
    for idx, item in enumerate(seq):
        if isinstance(item, bool):
            raise ValueError(f"Boolean value at index {idx} is not a valid numeric sequence term.")
        if isinstance(item, int):
            out.append(Fraction(item, 1))
            continue
        if isinstance(item, Fraction):
            out.append(item)
            continue
        if isinstance(item, float):
            raise ValueError(
                f"Floating-point value {item!r} at index {idx} rejected to prevent silent truncation; "
                "supply exact integers or 'p/q' rational strings."
            )
        if isinstance(item, str):
            if not _EXACT_INT_OR_FRAC_RE.match(item):
                raise ValueError(
                    f"Non-exact string {item!r} at index {idx} rejected; "
                    "only exact integers or 'p/q' rationals are accepted."
                )
            out.append(Fraction(item.replace(" ", "")))
            continue
        raise ValueError(f"Unsupported sequence element type {type(item).__name__} at index {idx}.")
    return out


# ---------------------------------------------------------------------------
# Step A: Conjecture Generators (Exact Polynomials, P-Recursions, LLL)
# ---------------------------------------------------------------------------

def conjecture_polynomial_closed_form(
    samples: Sequence[tuple[int, int | Fraction]],
    *,
    var_name: str = "n",
    max_degree: int = 8,
    min_heldout: int = 2,
) -> tuple[sp.Expr, int] | None:
    """Exact Q[n] polynomial interpolation with strict out-of-sample held-out verification."""
    pts = [(int(n), Fraction(v)) for n, v in samples]
    if len(pts) < 2 + min_heldout:
        return None
    n_sym = sp.Symbol(var_name, integer=True)
    max_fit_deg = min(max_degree, len(pts) - 1 - min_heldout)
    for deg in range(0, max_fit_deg + 1):
        sub = pts[: deg + 1]
        mat = [[Fraction(x ** k) for k in range(deg + 1)] + [y] for x, y in sub]
        R, pivots = rref_rational(mat)
        if len(pivots) != deg + 1 or (deg + 1) in pivots:
            continue
        coeffs = [R[i][deg + 1] for i in range(deg + 1)]
        ok = True
        for x, y in pts[deg + 1 :]:
            val = sum(c * (x ** k) for k, c in enumerate(coeffs))
            if val != y:
                ok = False
                break
        if ok:
            expr = sum(sp.Rational(c.numerator, c.denominator) * (n_sym ** k) for k, c in enumerate(coeffs))
            dof = len(pts) - (deg + 1)
            return sp.factor(sp.together(expr)), dof
    return None


def _leading_poly_has_future_root(
    p0_coeffs: Sequence[int], n_sym: sp.Symbol, min_n: int
) -> bool:
    """Return True if P_0(n) has any integer root at n >= min_n."""
    p0_expr = sum(int(c) * (n_sym ** k) for k, c in enumerate(p0_coeffs))
    if p0_expr == 0:
        return True
    # 1. SymPy exact roots
    roots = sp.roots(sp.Poly(p0_expr, n_sym))
    for r in roots:
        if r.is_Integer and int(r) >= min_n:
            return True
    # 2. Z3 check on integer domain
    s = z3.Solver()
    s.set("timeout", 1500)
    nz = z3.Int("n")
    p0_z = z3.IntVal(0)
    pow_n = z3.IntVal(1)
    for c in p0_coeffs:
        if c != 0:
            p0_z = p0_z + z3.IntVal(int(c)) * pow_n
        pow_n = pow_n * nz
    s.add(nz >= min_n, p0_z == 0)
    if s.check() != z3.unsat:
        return True
    return False


def conjecture_recurrence(
    seq: Sequence[int | Fraction | str],
    *,
    start_n: int = 0,
    max_order: int = 4,
    max_deg: int = 2,
    var_name: str = "n",
) -> dict[str, Any] | None:
    """Discover exact C-finite or P-recursive recurrence sum_i P_i(n) a_{n-i} = 0 aligned to start_n."""
    vals = parse_exact_sequence(seq)
    N = len(vals)
    if N < 4:
        return None
    n_sym = sp.Symbol(var_name, integer=True)

    for order in range(1, min(max_order, N // 2) + 1):
        for deg in range(0, max_deg + 1):
            ncols = (order + 1) * (deg + 1)
            # Require at least 1 held-out verification row when possible
            train_end = max(order + ncols, N - 1)
            if train_end > N:
                train_end = N
            nrows = train_end - order
            if nrows < 1 or (N - order) <= 1:
                continue
            mat: list[list[Fraction]] = []
            for n_idx in range(order, train_end):
                n_val = start_n + n_idx
                row: list[Fraction] = []
                for i in range(order + 1):
                    a_val = vals[n_idx - i]
                    for k in range(deg + 1):
                        row.append(Fraction(n_val ** k) * a_val)
                mat.append(row)

            R, pivots = rref_rational(mat)
            if len(pivots) >= ncols:
                continue
            dof = (N - order) - len(pivots)
            if dof < 1:
                continue
            pivot_set = set(pivots)
            free_cols = [c for c in range(ncols) if c not in pivot_set]
            if not free_cols:
                continue

            for fc in free_cols:
                vec = [Fraction(0)] * ncols
                vec[fc] = Fraction(1)
                for r_idx, pcol in enumerate(pivots):
                    vec[pcol] = -R[r_idx][fc]

                den_lcm = math.lcm(*(v.denominator for v in vec))
                ivec = [int(v * den_lcm) for v in vec]
                g = math.gcd(*(abs(x) for x in ivec))
                if g > 1:
                    ivec = [x // g for x in ivec]
                first_nz = next((x for x in ivec if x != 0), 1)
                if first_nz < 0:
                    ivec = [-x for x in ivec]

                p0 = ivec[: deg + 1]
                if all(c == 0 for c in p0):
                    continue
                if _leading_poly_has_future_root(p0, n_sym, start_n + order):
                    continue

                ok = True
                for n_idx in range(order, N):
                    n_val = start_n + n_idx
                    s = Fraction(0)
                    for i in range(order + 1):
                        for k in range(deg + 1):
                            s += ivec[i * (deg + 1) + k] * (n_val ** k) * vals[n_idx - i]
                    if s != 0:
                        ok = False
                        break
                if not ok:
                    continue

                poly_strs = []
                for i in range(order + 1):
                    p_expr = sum(ivec[i * (deg + 1) + k] * (n_sym ** k) for k in range(deg + 1))
                    if p_expr != 0:
                        term_name = f"a({var_name})" if i == 0 else f"a({var_name}-{i})"
                        poly_strs.append(f"({sp.factor(p_expr)})*{term_name}")
                eq_str = " + ".join(poly_strs) + " = 0"
                return {
                    "order": order,
                    "degree": deg,
                    "start_n": start_n,
                    "valid_from_n": start_n + order,
                    "dof": dof,
                    "coeffs": ivec,
                    "equation": eq_str,
                    "initial_values": [int(v) if v.denominator == 1 else str(v) for v in vals[:order]],
                }
    return None


def lll_integer_relation(
    vectors: Sequence[Sequence[float]],
    *,
    scale: int = 10**7,
    delta: float = 0.75,
) -> tuple[int, ...] | None:
    """Detect exact integer linear relation sum c_i * v_i = 0 via LLL lattice reduction."""
    vecs = np.asarray(vectors, dtype=float)
    if vecs.ndim != 2 or vecs.shape[0] < 2:
        return None
    k, n = vecs.shape
    B = []
    for i in range(k):
        row = [0] * k + [int(round(float(vecs[i, j]) * scale)) for j in range(n)]
        row[i] = 1
        B.append(row)

    def gram_schmidt(basis: list[list[int]]) -> tuple[list[list[float]], list[list[float]], list[float]]:
        m = len(basis)
        ortho = [[0.0] * len(basis[0]) for _ in range(m)]
        mu = [[0.0] * m for _ in range(m)]
        norm_sq = [0.0] * m
        for i in range(m):
            v = [float(x) for x in basis[i]]
            for j in range(i):
                if norm_sq[j] > 1e-18:
                    mu[i][j] = sum(v[t] * ortho[j][t] for t in range(len(v))) / norm_sq[j]
                    for t in range(len(v)):
                        v[t] -= mu[i][j] * ortho[j][t]
            ortho[i] = v
            norm_sq[i] = sum(x * x for x in v)
        return ortho, mu, norm_sq

    ortho, mu, norm_sq = gram_schmidt(B)
    idx = 1
    iters = 0
    while idx < k and iters < 2000:
        iters += 1
        for j in range(idx - 1, -1, -1):
            if abs(mu[idx][j]) > 0.5:
                q = int(round(mu[idx][j]))
                if q != 0:
                    B[idx] = [B[idx][t] - q * B[j][t] for t in range(len(B[0]))]
                    ortho, mu, norm_sq = gram_schmidt(B)
        if norm_sq[idx] >= (delta - mu[idx][idx - 1] ** 2) * norm_sq[idx - 1]:
            idx += 1
        else:
            B[idx], B[idx - 1] = B[idx - 1], B[idx]
            ortho, mu, norm_sq = gram_schmidt(B)
            idx = max(idx - 1, 1)

    for row in B:
        coeffs = row[:k]
        residual = row[k:]
        if any(c != 0 for c in coeffs) and max(abs(r) for r in residual) <= max(5, int(scale * 1e-5)):
            err = np.max(np.abs(np.dot(np.asarray(coeffs, dtype=float), vecs)))
            if err < 1e-5 * max(1.0, float(np.max(np.abs(vecs)))):
                g = math.gcd(*(abs(c) for c in coeffs))
                if g > 1:
                    coeffs = [c // g for c in coeffs]
                first_nz = next((c for c in coeffs if c != 0), 1)
                if first_nz < 0:
                    coeffs = [-c for c in coeffs]
                return tuple(coeffs)
    return None


# ---------------------------------------------------------------------------
# Step B: Counterexample Hunter & Domain Splitter
# ---------------------------------------------------------------------------

def _factor_witness(n: int) -> tuple[int, int] | None:
    if n < 2:
        return None
    if n % 2 == 0 and n > 2:
        return (2, n // 2)
    d = 3
    while d * d <= n:
        if n % d == 0:
            return (d, n // d)
        d += 2
    return None


def hunt_primality_counterexample(
    poly_fn: Callable[[int], int],
    *,
    var_name: str = "n",
    n_min: int = 0,
    max_probe: int = 200,
    z3_poly_builder: Callable[[z3.ArithRef], z3.ArithRef] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Hunt for composite counterexamples to a polynomial primality conjecture."""
    steps: list[str] = []
    probes = list(range(n_min, min(n_min + max_probe, 120)))
    for n in probes:
        val = int(poly_fn(n))
        fac = _factor_witness(val)
        if val < 2 or fac is not None:
            steps.append(
                f"Counterexample found at {var_name}={n}: P({n})={val}"
                + (f" = {fac[0]}*{fac[1]}" if fac else " < 2")
            )
            return ({var_name: n, "value": val, "factors": list(fac) if fac else None}, steps)

    if z3_poly_builder is not None:
        s = z3.Solver()
        s.set("timeout", 3000)
        n = z3.Int(var_name)
        d = z3.Int("divisor")
        val = z3_poly_builder(n)
        s.add(n >= n_min)
        s.add(z3.Or(val < 2, z3.And(d > 1, d < val, val % d == 0)))
        if s.check() == z3.sat:
            m = s.model()
            n_val = m[n].as_long()
            v_val = int(poly_fn(n_val))
            fac = _factor_witness(v_val)
            steps.append(f"Z3 SMT found counterexample at {var_name}={n_val}: P({n_val})={v_val}")
            return ({var_name: n_val, "value": v_val, "factors": list(fac) if fac else None}, steps)
    return None, steps


def hunt_smt_counterexample(
    z3_pred_builder: Callable[..., z3.BoolRef],
    var_names: Sequence[str],
    *,
    domain: str = "int",
    precondition_builder: Callable[..., z3.BoolRef] | None = None,
    timeout_ms: int = 3000,
) -> tuple[dict[str, Any] | None, z3.CheckSatResult]:
    """Use Z3 SMT to find an exact counterexample to a universal proposition."""
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    z3_vars = [z3.Int(v) if domain == "int" else z3.Real(v) for v in var_names]
    if precondition_builder is not None:
        s.add(precondition_builder(*z3_vars))
    s.add(z3.Not(z3_pred_builder(*z3_vars)))
    res = s.check()
    if res == z3.sat:
        m = s.model()
        ce: dict[str, Any] = {}
        for name, zv in zip(var_names, z3_vars):
            val = m.eval(zv, model_completion=True)
            if domain == "int":
                ce[name] = val.as_long()
            else:
                ce[name] = str(val)
        return ce, res
    return None, res


def split_domain_on_counterexamples(
    z3_pred_builder: Callable[..., z3.BoolRef],
    var_names: Sequence[str],
    *,
    domain: str = "int",
) -> tuple[str, Callable[..., z3.BoolRef]] | None:
    """Discover a minimal arithmetic precondition Q(x) that eliminates all counterexamples."""
    if len(var_names) != 1:
        return None
    vname = var_names[0]
    candidates: list[tuple[str, Callable[[z3.ArithRef], z3.BoolRef]]] = [
        (f"{vname} >= 1", lambda x: x >= 1),
        (f"{vname} >= 2", lambda x: x >= 2),
        (f"{vname} > 0", lambda x: x > 0),
        (f"{vname} != 0", lambda x: x != 0),
    ]
    if domain == "int":
        candidates.extend(
            [
                (f"{vname} % 2 == 0", lambda x: x % 2 == 0),
                (f"{vname} % 2 == 1", lambda x: x % 2 == 1),
                (f"{vname} >= 0 and {vname} % 2 == 0", lambda x: z3.And(x >= 0, x % 2 == 0)),
                (f"{vname} >= 1 and {vname} % 2 == 1", lambda x: z3.And(x >= 1, x % 2 == 1)),
            ]
        )
    for label, pre_fn in candidates:
        sat_check = z3.Solver()
        sat_check.set("timeout", 1500)
        zv = z3.Int(vname) if domain == "int" else z3.Real(vname)
        sat_check.add(pre_fn(zv))
        if sat_check.check() != z3.sat:
            continue
        ce, res = hunt_smt_counterexample(
            z3_pred_builder, var_names, domain=domain, precondition_builder=pre_fn
        )
        if ce is None and res == z3.unsat:
            return label, pre_fn
    return None


# ---------------------------------------------------------------------------
# Pre-Simplification Type-Correctness Conditions (TCCs) & Domain Extraction
# ---------------------------------------------------------------------------

def _ast_to_sympy_and_tccs(
    text: str, *, real_vars: bool = True
) -> tuple[sp.Expr, list[tuple[str, sp.Expr]], set[sp.Symbol]]:
    """Parse a raw math string via Python ast.parse, collecting TCCs BEFORE SymPy cancels anything."""
    tree = ast.parse(text.replace("^", "**").strip(), mode="eval")
    tccs: list[tuple[str, sp.Expr]] = []
    syms: set[sp.Symbol] = set()

    def _walk(node: ast.AST) -> sp.Expr:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, int):
                return sp.Integer(node.value)
            return sp.Rational(str(node.value))
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return sp.pi
            if node.id == "E":
                return sp.E
            s = sp.Symbol(node.id, real=real_vars)
            syms.add(s)
            return s
        if isinstance(node, ast.UnaryOp):
            op_val = _walk(node.operand)
            if isinstance(node.op, ast.USub):
                return -op_val
            if isinstance(node.op, ast.UAdd):
                return op_val
            raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            l = _walk(node.left)
            r = _walk(node.right)
            if isinstance(node.op, ast.Add):
                return sp.Add(l, r, evaluate=False)
            if isinstance(node.op, ast.Sub):
                return sp.Add(l, sp.Mul(sp.Integer(-1), r, evaluate=False), evaluate=False)
            if isinstance(node.op, ast.Mult):
                return sp.Mul(l, r, evaluate=False)
            if isinstance(node.op, ast.Div):
                tccs.append(("neq0", r))
                return l / r
            if isinstance(node.op, ast.Pow):
                if r.is_Number and r < 0:
                    tccs.append(("neq0", l))
                if isinstance(r, sp.Rational) and not r.is_Integer and r.q % 2 == 0:
                    tccs.append(("gt0" if r < 0 else "ge0", l))
                return l ** r
            raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            fn = node.func.id
            arg = _walk(node.args[0])
            if fn == "sqrt":
                tccs.append(("ge0", arg))
                return sp.sqrt(arg)
            if fn == "log":
                tccs.append(("gt0", arg))
                return sp.log(arg)
            if fn == "sin":
                return sp.sin(arg)
            if fn == "cos":
                return sp.cos(arg)
            if fn == "tan":
                tccs.append(("neq0", sp.cos(arg)))
                return sp.tan(arg)
            if fn == "exp":
                return sp.exp(arg)
            raise ValueError(f"Unsupported function: {fn}")
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    expr = _walk(tree)
    return expr, tccs, syms


def _sympy_extract_tccs(expr: sp.Expr) -> list[tuple[str, sp.Expr]]:
    """Extract TCCs from an uncancelled SymPy expression tree."""
    tccs: list[tuple[str, sp.Expr]] = []

    def _walk(node: sp.Basic) -> None:
        if isinstance(node, sp.Pow):
            base, exp = node.args
            if exp.is_Number and exp < 0:
                tccs.append(("neq0", base))
            if isinstance(exp, sp.Rational) and not exp.is_Integer and exp.q % 2 == 0:
                tccs.append(("gt0" if exp < 0 else "ge0", base))
            elif exp.is_Rational and exp == sp.Rational(1, 2):
                tccs.append(("ge0", base))
        elif isinstance(node, sp.log):
            tccs.append(("gt0", node.args[0]))
        elif isinstance(node, sp.tan):
            tccs.append(("neq0", sp.cos(node.args[0])))
        elif isinstance(node, sp.cot):
            tccs.append(("neq0", sp.sin(node.args[0])))
        for a in getattr(node, "args", ()):
            _walk(a)

    _walk(expr)
    return tccs


def _sympy_to_z3(expr: sp.Expr, sym_map: dict[sp.Symbol, z3.ArithRef]) -> z3.ArithRef:
    """Translate a polynomial SymPy expression over integers/rationals into a Z3 expression."""
    if isinstance(expr, sp.Integer):
        return z3.RealVal(int(expr))
    if isinstance(expr, sp.Rational):
        return z3.RealVal(f"{expr.p}/{expr.q}")
    if isinstance(expr, sp.Symbol):
        return sym_map[expr]
    if isinstance(expr, sp.Add):
        res = _sympy_to_z3(expr.args[0], sym_map)
        for a in expr.args[1:]:
            res = res + _sympy_to_z3(a, sym_map)
        return res
    if isinstance(expr, sp.Mul):
        res = _sympy_to_z3(expr.args[0], sym_map)
        for a in expr.args[1:]:
            res = res * _sympy_to_z3(a, sym_map)
        return res
    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        if isinstance(exp, sp.Integer) and int(exp) >= 0:
            e = int(exp)
            if e == 0:
                return z3.RealVal(1)
            b = _sympy_to_z3(base, sym_map)
            out = b
            for _ in range(e - 1):
                out = out * b
            return out
    raise ValueError(f"Unsupported SymPy node for Z3 translation: {type(expr).__name__}")


def _tcc_to_str(kind: str, arg: sp.Expr) -> str:
    arg_s = str(sp.factor(arg))
    if kind == "neq0":
        # Friendly formatting for x - c != 0
        if len(arg.free_symbols) == 1:
            sym = next(iter(arg.free_symbols))
            sols = sp.solve(arg, sym)
            if sols and all(s.is_Number for s in sols):
                return " and ".join(f"{sym} != {s}" for s in sols)
        return f"({arg_s}) != 0"
    if kind == "ge0":
        if len(arg.free_symbols) == 1:
            sym = next(iter(arg.free_symbols))
            if arg == sym:
                return f"{sym} >= 0"
        return f"({arg_s}) >= 0"
    if kind == "gt0":
        if len(arg.free_symbols) == 1:
            sym = next(iter(arg.free_symbols))
            if arg == sym:
                return f"{sym} > 0"
        return f"({arg_s}) > 0"
    return f"{kind}({arg_s})"


def _z3_val_to_py(val: z3.ExprRef) -> int | str:
    if z3.is_int_value(val):
        return val.as_long()
    if z3.is_rational_value(val):
        num = val.numerator_as_long()
        den = val.denominator_as_long()
        return num if den == 1 else f"{num}/{den}"
    return str(val)


def _check_tccs_with_z3(
    tccs: Sequence[tuple[str, sp.Expr]], all_syms: Sequence[sp.Symbol]
) -> tuple[bool, list[dict[str, Any]], list[str]]:
    """Verify domain non-emptiness and enumerate singularities via Z3."""
    if not tccs:
        return True, [], []

    sym_map = {s: z3.Real(s.name) for s in all_syms}
    z3_constraints: list[z3.BoolRef] = []
    non_poly_tccs: list[tuple[str, sp.Expr]] = []

    for kind, arg in tccs:
        try:
            z3_arg = _sympy_to_z3(sp.expand(arg), sym_map)
            if kind == "neq0":
                z3_constraints.append(z3_arg != 0)
            elif kind == "ge0":
                z3_constraints.append(z3_arg >= 0)
            elif kind == "gt0":
                z3_constraints.append(z3_arg > 0)
        except ValueError:
            non_poly_tccs.append((kind, arg))

    # Deduplicate human-readable precondition strings
    pre_strs: list[str] = []
    for kind, arg in tccs:
        s = _tcc_to_str(kind, arg)
        if s not in pre_strs:
            pre_strs.append(s)

    if not z3_constraints:
        return True, [], pre_strs

    # 1. Domain non-emptiness check
    s_nonempty = z3.Solver()
    s_nonempty.set("timeout", 2000)
    s_nonempty.add(*z3_constraints)
    if s_nonempty.check() == z3.unsat:
        return False, [], pre_strs

    # 2. Singularity hunt: check if Not(And(*z3_constraints)) is satisfiable
    s_sing = z3.Solver()
    s_sing.set("timeout", 2000)
    s_sing.add(z3.Not(z3.And(*z3_constraints)))
    singularities: list[dict[str, Any]] = []
    for _ in range(4):
        if s_sing.check() != z3.sat:
            break
        m = s_sing.model()
        pt = {s.name: _z3_val_to_py(m.eval(sym_map[s], model_completion=True)) for s in all_syms}
        singularities.append(pt)
        # Block this exact point to find additional singularities if discrete
        block = z3.Or(*(sym_map[s] != m.eval(sym_map[s], model_completion=True) for s in all_syms))
        s_sing.add(block)

    # If Z3 proved Not(And(*tccs)) is unsat and there are no transcendental TCCs, domain is unconditional
    if not singularities and not non_poly_tccs and s_sing.check() == z3.unsat:
        return True, [], []
    return True, singularities, pre_strs


# ---------------------------------------------------------------------------
# Step C: Unconditional & Conditional Formal Provers
# ---------------------------------------------------------------------------

def prove_algebraic_identity(
    lhs: sp.Expr | str,
    rhs: sp.Expr | str,
    *,
    statement: str = "",
    trig_vars: Sequence[sp.Symbol] = (),
) -> Certificate:
    """Prove algebraic/rational/trig identity AFTER extracting pre-simplification domain TCCs."""
    tccs: list[tuple[str, sp.Expr]] = []
    syms: set[sp.Symbol] = set(trig_vars)

    if isinstance(lhs, str):
        lhs_sp, t_l, s_l = _ast_to_sympy_and_tccs(lhs)
        tccs.extend(t_l)
        syms.update(s_l)
    else:
        lhs_sp = lhs
        tccs.extend(_sympy_extract_tccs(lhs_sp))
        syms.update(lhs_sp.free_symbols)

    if isinstance(rhs, str):
        rhs_sp, t_r, s_r = _ast_to_sympy_and_tccs(rhs)
        tccs.extend(t_r)
        syms.update(s_r)
    else:
        rhs_sp = rhs
        tccs.extend(_sympy_extract_tccs(rhs_sp))
        syms.update(rhs_sp.free_symbols)

    ordered_syms = sorted(syms, key=lambda s: s.name)
    domain_nonempty, singularities, pre_strs = _check_tccs_with_z3(tccs, ordered_syms)
    stmt = statement or f"{lhs} = {rhs}"
    formula_s = f"{lhs_sp} = {rhs_sp}"

    if not domain_nonempty:
        return Certificate(
            status="REFUTED",
            statement=stmt,
            formula=formula_s,
            precondition=" and ".join(pre_strs) if pre_strs else None,
            engine="z3-tcc-domain-check",
            obligations=({"goal": "domain_nonempty", "result": "unsat (empty domain)"},),
            proof_steps=(
                f"Extracted domain TCCs: {' and '.join(pre_strs)}.",
                "Z3 proved the conjunction of TCCs is unsatisfiable; vacuous proof rejected.",
            ),
        )

    # Check symbolic equality (handle both rational cancellation & sqrt(x)^2 under x >= 0)
    diff = sp.simplify(sp.cancel(lhs_sp - rhs_sp))
    if diff != 0 and any(k in ("ge0", "gt0") for k, _ in tccs):
        # Substitute symbols constrained >= 0 with nonnegative auxiliary u^2
        pos_subs = {}
        for kind, arg in tccs:
            if kind in ("ge0", "gt0") and isinstance(arg, sp.Symbol):
                pos_subs[arg] = sp.Symbol(f"_nn_{arg.name}", nonnegative=True)
        if pos_subs:
            diff_pos = sp.simplify(sp.cancel((lhs_sp - rhs_sp).subs(pos_subs)))
            if diff_pos == 0:
                diff = sp.Integer(0)

    if diff == 0:
        if pre_strs:
            pre_text = " and ".join(pre_strs)
            return Certificate(
                status="PROVED_CONDITIONAL_DOMAIN",
                statement=f"When ({pre_text}): {stmt}",
                formula=formula_s,
                precondition=pre_text,
                singularities=tuple(singularities),
                engine="sympy-ideal+z3-tcc",
                obligations=(
                    {"goal": "domain_nonempty", "result": "sat"},
                    {"goal": f"singularities_check ({pre_text})", "result": str(singularities) if singularities else "restricted"},
                    {"goal": "cancel(lhs - rhs) == 0 on domain", "result": "0"},
                ),
                proof_steps=(
                    f"Pre-simplification TCCs extracted: {pre_text}.",
                    f"Singularities/boundary witnesses outside domain: {singularities}." if singularities else "Domain positivity/non-zero constraint active.",
                    "On the well-defined domain, canonical simplification yields 0.",
                ),
            )
        return Certificate(
            status="PROVED_UNCONDITIONAL",
            statement=stmt,
            formula=formula_s,
            engine="sympy-ideal+z3-tcc",
            obligations=(
                {"goal": "tcc_singularities == empty", "result": "unsat"},
                {"goal": "cancel(lhs - rhs) == 0", "result": "0"},
            ),
            proof_steps=(
                "No domain singularities exist over R.",
                f"Canonical rational simplification of ({lhs_sp}) - ({rhs_sp}) yields 0.",
            ),
        )

    if trig_vars:
        expr = sp.expand_trig(lhs_sp - rhs_sp)
        gens = []
        rels = []
        subs_map = {}
        for v in trig_vars:
            sv = sp.Symbol(f"_sin_{v.name}")
            cv = sp.Symbol(f"_cos_{v.name}")
            subs_map[sp.sin(v)] = sv
            subs_map[sp.cos(v)] = cv
            gens.extend([sv, cv])
            rels.append(sv**2 + cv**2 - 1)
        poly_expr = sp.expand(expr.subs(subs_map))
        gb = sp.groebner(rels, *gens, order="grevlex")
        _, rem = gb.reduce(poly_expr)
        if rem == 0:
            if pre_strs:
                pre_text = " and ".join(pre_strs)
                return Certificate(
                    status="PROVED_CONDITIONAL_DOMAIN",
                    statement=f"When ({pre_text}): {stmt}",
                    formula=formula_s,
                    precondition=pre_text,
                    singularities=tuple(singularities),
                    engine="sympy-ideal+z3-tcc",
                    obligations=({"goal": "groebner_reduce == 0 on domain", "result": "0"},),
                    proof_steps=(f"Trigonometric Groebner reduction yields 0 under {pre_text}.",),
                )
            return Certificate(
                status="PROVED_UNCONDITIONAL",
                statement=stmt,
                formula=formula_s,
                engine="sympy-ideal+z3-tcc",
                obligations=({"goal": "groebner_reduce(lhs - rhs, sin^2+cos^2-1) == 0", "result": "0"},),
                proof_steps=(
                    "Expanded trigonometric terms and reduced modulo ideal <sin(x)^2 + cos(x)^2 - 1>.",
                    "Groebner normal form is identically 0.",
                ),
            )

    return Certificate(
        status="CONJECTURE_SURVIVED_FALSIFICATION",
        statement=stmt,
        formula=formula_s,
        precondition=" and ".join(pre_strs) if pre_strs else None,
        singularities=tuple(singularities),
        engine="sympy-ideal+z3-tcc",
        proof_steps=(f"Non-zero symbolic residual: {diff}",),
    )


def prove_sum_induction_z3(
    term_fn: Callable[[z3.ArithRef], z3.ArithRef],
    closed_form_fn: Callable[[z3.ArithRef], z3.ArithRef],
    *,
    n0: int = 1,
    base_val: int = 1,
    statement: str = "",
    formula: str = "",
) -> Certificate:
    """Unconditional Z3 induction proof for S(n) = S(n-1) + term(n), S(n0) = base_val."""
    s_base = z3.Solver()
    s_base.set("timeout", 3000)
    n0_z = z3.IntVal(n0)
    s_base.add(z3.RealVal(base_val) != closed_form_fn(n0_z))
    base_res = s_base.check()

    s_step = z3.Solver()
    s_step.set("timeout", 3000)
    n = z3.Int("n")
    S_n = z3.Real("S_n")
    S_next = z3.Real("S_next")
    s_step.add(n >= n0)
    s_step.add(S_n == closed_form_fn(n))
    s_step.add(S_next == S_n + term_fn(n + 1))
    s_step.add(S_next != closed_form_fn(n + 1))
    step_res = s_step.check()

    obligations = (
        {"name": f"base_case (n={n0})", "result": str(base_res)},
        {"name": f"inductive_step (n>={n0})", "result": str(step_res)},
    )
    if base_res == z3.unsat and step_res == z3.unsat:
        return Certificate(
            status="PROVED_UNCONDITIONAL",
            statement=statement or formula,
            formula=formula,
            engine="z3-induction",
            obligations=obligations,
            proof_steps=(
                f"Base obligation Not(P({n0})) checked by Z3 -> unsat.",
                f"Inductive step (n >= {n0} /\\ P(n) /\\ S(n+1)=S(n)+term(n+1) /\\ Not(P(n+1))) checked by Z3 -> unsat.",
            ),
        )
    return Certificate(
        status="CONJECTURE_SURVIVED_FALSIFICATION",
        statement=statement or formula,
        formula=formula,
        engine="z3-induction",
        obligations=obligations,
        proof_steps=(f"Z3 returned base={base_res}, step={step_res}.",),
    )


def prove_cassini_z3() -> Certificate:
    """Prove Cassini's Fibonacci identity F_{n+1}*F_{n-1} - F_n^2 = (-1)^n by Z3 induction."""
    s_base = z3.Solver()
    s_base.add(z3.IntVal(1) * z3.IntVal(0) - z3.IntVal(1) * z3.IntVal(1) != z3.IntVal(-1))
    base_res = s_base.check()

    s_step = z3.Solver()
    F_prev, F_curr, F_next = z3.Ints("F_prev F_curr F_next")
    sgn = z3.Int("sgn")
    F_next2 = F_curr + F_next
    sgn_next = -sgn
    s_step.add(z3.Or(sgn == 1, sgn == -1))
    s_step.add(F_next == F_curr + F_prev)
    s_step.add(F_next * F_prev - F_curr * F_curr == sgn)
    s_step.add(F_next2 * F_curr - F_next * F_next != sgn_next)
    step_res = s_step.check()

    obligations = (
        {"name": "base_case (n=1)", "result": str(base_res)},
        {"name": "inductive_step (n>=1)", "result": str(step_res)},
    )
    return Certificate(
        status="PROVED_UNCONDITIONAL" if base_res == z3.unsat and step_res == z3.unsat else "CONJECTURE_SURVIVED_FALSIFICATION",
        statement="Cassini's Identity: F_{n+1}*F_{n-1} - F_n^2 = (-1)^n for all n >= 1",
        formula="F(n+1)*F(n-1) - F(n)^2 = (-1)^n",
        engine="z3-induction",
        obligations=obligations,
        proof_steps=(
            f"Base case n=1 (F_0=0, F_1=1, F_2=1): Z3 -> {base_res}.",
            f"Inductive step with auxiliary parity sgn in {{-1, 1}} and F_{{n+2}} = F_{{n+1}} + F_n: Z3 -> {step_res}.",
        ),
    )


def prove_power_sum(power: int) -> dict[str, Any]:
    """End-to-end: symbolic series definition -> conjecture closed form -> Z3 induction proof."""
    if isinstance(power, bool) or not isinstance(power, int):
        raise ValueError("power must be an exact integer")
    if power < 0 or power > 6:
        raise ValueError("power must be between 0 and 6")
    samples: list[tuple[int, int]] = []
    acc = 0
    for n in range(1, max(6, power + 4) + 1):
        acc += n ** power
        samples.append((n, acc))

    fit = conjecture_polynomial_closed_form(samples, var_name="n", max_degree=power + 2)
    if fit is None:
        return Certificate(
            status="CONJECTURE_SURVIVED_FALSIFICATION",
            statement=f"Sum_{{k=1}}^n k^{power}",
            formula="unknown",
            engine="z3-induction",
        ).to_dict()

    closed_sp, _dof = fit
    n_sym = sp.Symbol("n", integer=True)
    closed_expanded = sp.expand(closed_sp)

    def term_fn(n_z: z3.ArithRef) -> z3.ArithRef:
        out: z3.ArithRef = z3.RealVal(1)
        nz_real = z3.ToReal(n_z)
        for _ in range(power):
            out = out * nz_real
        return out

    def closed_fn(n_z: z3.ArithRef) -> z3.ArithRef:
        return _sympy_to_z3(closed_expanded, {n_sym: z3.ToReal(n_z)})

    cert = prove_sum_induction_z3(
        term_fn,
        closed_fn,
        n0=1,
        base_val=1,
        statement=f"For all integers n >= 1: sum_{{k=1}}^n k^{power} = {closed_sp}",
        formula=str(closed_sp),
    )
    return {
        "samples": samples[:6],
        "conjecture": str(closed_sp),
        "certificate": cert.to_dict(),
    }


def discover_and_prove_sequence(
    seq: Sequence[int | Fraction | str],
    *,
    start_n: int = 1,
    name: str = "a(n)",
) -> dict[str, Any]:
    """Fit polynomial/recurrence on finite sequence data; NEVER claim deductive proof from finite samples."""
    vals = parse_exact_sequence(seq)
    samples = [(start_n + i, v) for i, v in enumerate(vals)]
    poly_fit = conjecture_polynomial_closed_form(samples, min_heldout=2)
    rec = conjecture_recurrence(vals, start_n=start_n)

    if poly_fit is not None:
        poly, dof = poly_fit
        return {
            "kind": "polynomial_closed_form",
            "conjecture": str(poly),
            "recurrence": rec,
            "certificate": Certificate(
                status="EMPIRICAL_FIT",
                statement=f"{name} = {poly} (fitted on {len(vals)} finite terms from n={start_n})",
                formula=str(poly),
                dof=dof,
                engine="rational-hankel+interpolation",
                proof_steps=(
                    f"Exact Q[n] polynomial {poly} fits all {len(samples)} observations (dof={dof}).",
                    "Finite sequence prefix cannot deductively rule out higher-degree continuations; marked EMPIRICAL_FIT.",
                ),
            ).to_dict(),
        }

    if rec is not None:
        return {
            "kind": "holonomic_recurrence",
            "conjecture": rec["equation"],
            "recurrence": rec,
            "certificate": Certificate(
                status="EMPIRICAL_FIT",
                statement=f"Empirical recurrence for {name}: {rec['equation']} (n >= {rec['valid_from_n']})",
                formula=rec["equation"],
                dof=rec["dof"],
                engine="generalized-hankel-rational",
                proof_steps=(
                    f"Exact recurrence (order={rec['order']}, deg={rec['degree']}, start_n={start_n}, dof={rec['dof']}) matches all {len(vals)} terms.",
                    "Finite sequence prefix cannot deductively prove continuation; marked EMPIRICAL_FIT.",
                ),
            ).to_dict(),
        }

    return {
        "kind": "unknown",
        "conjecture": None,
        "certificate": Certificate(
            status="CONJECTURE_SURVIVED_FALSIFICATION",
            statement=f"No low-order closed form or recurrence found for {name}",
            formula="none",
            engine="generalized-hankel-rational",
        ).to_dict(),
    }


def prove_or_refute_universal(
    z3_pred_builder: Callable[..., z3.BoolRef],
    var_names: Sequence[str],
    *,
    statement: str,
    formula: str,
    domain: str = "int",
    allow_domain_split: bool = True,
) -> Certificate:
    """Attempt unconditional SMT proof; on counterexample, optionally split domain or mark REFUTED."""
    ce, res = hunt_smt_counterexample(z3_pred_builder, var_names, domain=domain)
    if ce is None and res == z3.unsat:
        return Certificate(
            status="PROVED_UNCONDITIONAL",
            statement=statement,
            formula=formula,
            engine="z3-smt",
            obligations=({"goal": f"Not({formula}) is unsat", "result": "unsat"},),
            proof_steps=("Z3 SMT proved negation unsatisfiable over entire domain.",),
        )

    if ce is not None and allow_domain_split:
        split = split_domain_on_counterexamples(z3_pred_builder, var_names, domain=domain)
        if split is not None:
            pre_str, _pre_fn = split
            return Certificate(
                status="PROVED_CONDITIONAL_DOMAIN",
                statement=f"When ({pre_str}): {statement}",
                formula=formula,
                precondition=pre_str,
                engine="z3-smt+domain-split",
                counterexamples=(ce,),
                obligations=(
                    {"name": "unconditional_counterexample", "result": str(ce)},
                    {"name": f"conditional_proof ({pre_str})", "result": "unsat"},
                ),
                proof_steps=(
                    f"Initial conjecture refuted at {ce}.",
                    f"Domain split discovered precondition '{pre_str}' under which Not(P) is Z3 unsat.",
                ),
            )

    if ce is not None:
        return Certificate(
            status="REFUTED",
            statement=statement,
            formula=formula,
            engine="z3-smt",
            counterexamples=(ce,),
            proof_steps=(f"Refuted by explicit counterexample: {ce}.",),
        )

    return Certificate(
        status="CONJECTURE_SURVIVED_FALSIFICATION",
        statement=statement,
        formula=formula,
        engine="z3-smt",
        proof_steps=(f"Z3 returned {res}; no counterexample found.",),
    )


MATH_PRESETS: list[dict[str, Any]] = [
    {
        "id": "sum_squares",
        "name": "平方和公式 sum k^2",
        "kind": "power_sum",
        "power": 2,
        "summary": "从前若干项自动猜测 n(n+1)(2n+1)/6，并由 Z3 数学归纳法无条件证明。",
    },
    {
        "id": "sum_cubes",
        "name": "立方和公式 sum k^3",
        "kind": "power_sum",
        "power": 3,
        "summary": "自动发现 Nicomachus 恒等式 n^2(n+1)^2/4 并签发 Z3 归纳证明证书。",
    },
    {
        "id": "cassini",
        "name": "Cassini 斐波那契恒等式",
        "kind": "cassini",
        "summary": "引入奇偶辅助变量 (-1)^n，由 Z3 完成 F_{n+1}F_{n-1} - F_n^2 = (-1)^n 归纳证明。",
    },
    {
        "id": "euler_prime",
        "name": "欧拉伪素数多项式 n^2 + n + 41",
        "kind": "euler_prime",
        "summary": "对 n=0..39 皆为素数的强欺骗性猜想，主动猎杀晚触发反例 n=40 (1681=41*41)。",
    },
    {
        "id": "domain_split",
        "name": "局部反例与定义域分裂 (x^2 >= x)",
        "kind": "domain_split",
        "summary": "在实数域上捕获反例 x=1/2，自动分裂出前置条件 x >= 1 并完成 Z3 条件证明。",
    },
    {
        "id": "removable_singularity",
        "name": "可去奇点定义域 TCC ((x^2-1)/(x-1) = x+1)",
        "kind": "removable_singularity",
        "summary": "在化简前先提取分母非零 TCC，捕获 x=1 奇点并强制签发条件证明而非无条件证明。",
    },
    {
        "id": "trig_identity",
        "name": "三角代数恒等式 (SymPy 理想证明)",
        "kind": "trig_identity",
        "summary": "通过 Groebner 基在 <sin^2+cos^2-1> 理想中验证 sin(2x)^2 + cos(2x)^2 = 1。",
    },
]


def run_math_preset(preset_id: str) -> dict[str, Any]:
    """Execute one of the built-in formal mathematics benchmarks."""
    if preset_id == "sum_squares":
        return prove_power_sum(2)
    if preset_id == "sum_cubes":
        return prove_power_sum(3)
    if preset_id == "cassini":
        cert = prove_cassini_z3()
        return {"conjecture": cert.formula, "certificate": cert.to_dict()}
    if preset_id == "euler_prime":
        ce, steps = hunt_primality_counterexample(
            lambda n: n * n + n + 41,
            var_name="n",
            n_min=0,
            z3_poly_builder=lambda n: n * n + n + 41,
        )
        cert = Certificate(
            status="REFUTED" if ce else "CONJECTURE_SURVIVED_FALSIFICATION",
            statement="For all n >= 0: n^2 + n + 41 is prime",
            formula="prime(n^2 + n + 41)",
            engine="arithmetic-probe+z3-smt",
            counterexamples=(ce,) if ce else (),
            proof_steps=tuple(steps),
        )
        return {"conjecture": "prime(n^2 + n + 41)", "certificate": cert.to_dict()}
    if preset_id == "domain_split":
        cert = prove_or_refute_universal(
            lambda x: x * x >= x,
            ["x"],
            statement="x^2 >= x",
            formula="x^2 >= x",
            domain="real",
            allow_domain_split=True,
        )
        return {"conjecture": "x^2 >= x", "certificate": cert.to_dict()}
    if preset_id == "removable_singularity":
        cert = prove_algebraic_identity(
            "(x**2 - 1)/(x - 1)",
            "x + 1",
            statement="(x^2 - 1)/(x - 1) = x + 1",
        )
        return {"conjecture": "(x^2 - 1)/(x - 1) = x + 1", "certificate": cert.to_dict()}
    if preset_id == "trig_identity":
        x = sp.Symbol("x", real=True)
        cert = prove_algebraic_identity(
            sp.sin(2 * x) ** 2 + sp.cos(2 * x) ** 2,
            sp.Integer(1),
            statement="sin(2x)^2 + cos(2x)^2 = 1",
            trig_vars=(x,),
        )
        return {"conjecture": "sin(2x)^2 + cos(2x)^2 = 1", "certificate": cert.to_dict()}
    raise ValueError(f"Unknown math preset: {preset_id!r}")
