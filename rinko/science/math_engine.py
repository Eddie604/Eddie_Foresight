"""Mathematical conjecture, counterexample hunting, domain splitting, and formal proof engine."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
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

OBLIGATION_STATUSES = (
    "PROVED_TRUE",
    "PROVED_FALSE",
    "DOMAIN_EMPTY",
    "SOLVER_UNKNOWN",
    "UNVERIFIED",
)

_EXACT_INT_OR_FRAC_RE = re.compile(r"^\s*[+-]?\d+(?:\s*/\s*[1-9]\d*)?\s*$")


@dataclass(frozen=True, slots=True)
class ProofObligation:
    """Explicitly tracked proof obligation with strict status semantics."""

    name: str
    goal: str
    status: str
    result: str
    engine: str = "z3"
    witness: Any = None

    def __post_init__(self) -> None:
        if self.status not in OBLIGATION_STATUSES:
            raise ValueError(f"Invalid obligation status: {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "goal": self.goal,
            "status": self.status,
            "result": self.result,
            "engine": self.engine,
            "witness": self.witness,
        }


def compute_proof_digest(
    *,
    status: str,
    obligation_status: str,
    proposition_kind: str,
    canonical_lhs: str | None,
    canonical_rhs: str | None,
    variables: Sequence[str],
    precondition: str | None,
    obligations: Sequence[dict[str, Any]],
    engine: str,
    is_tautological_reflexivity: bool = False,
) -> str:
    payload = {
        "status": status,
        "obligation_status": obligation_status,
        "proposition_kind": proposition_kind,
        "canonical_lhs": canonical_lhs,
        "canonical_rhs": canonical_rhs,
        "variables": list(variables),
        "precondition": precondition,
        "obligations": [dict(o) for o in obligations],
        "engine": engine,
        "is_tautological_reflexivity": bool(is_tautological_reflexivity),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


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
    obligation_status: str = "UNVERIFIED"
    proposition_kind: str = "empirical"
    canonical_lhs: str | None = None
    canonical_rhs: str | None = None
    variables: tuple[str, ...] = ()
    is_tautological_reflexivity: bool = False
    proof_digest: str = ""

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid certificate status: {self.status!r}")
        if self.obligation_status not in OBLIGATION_STATUSES:
            raise ValueError(f"Invalid obligation_status: {self.obligation_status!r}")
        if self.status in PROVED_STATUSES:
            if self.obligation_status != "PROVED_TRUE":
                raise ValueError(
                    f"Cannot issue proved certificate {self.status!r} when obligation_status={self.obligation_status!r}"
                )
            if not self.obligations:
                raise ValueError(
                    f"Cannot issue proved certificate {self.status!r} with zero obligations"
                )
            for ob in self.obligations:
                if ob.get("status") != "PROVED_TRUE":
                    raise ValueError(
                        f"Cannot issue proved certificate {self.status!r} with non-proved obligation: {ob!r}"
                    )
        if not self.proof_digest:
            digest = compute_proof_digest(
                status=self.status,
                obligation_status=self.obligation_status,
                proposition_kind=self.proposition_kind,
                canonical_lhs=self.canonical_lhs,
                canonical_rhs=self.canonical_rhs,
                variables=self.variables,
                precondition=self.precondition,
                obligations=self.obligations,
                engine=self.engine,
                is_tautological_reflexivity=self.is_tautological_reflexivity,
            )
            object.__setattr__(self, "proof_digest", digest)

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
            "obligation_status": self.obligation_status,
            "proposition_kind": self.proposition_kind,
            "canonical_lhs": self.canonical_lhs,
            "canonical_rhs": self.canonical_rhs,
            "variables": list(self.variables),
            "is_tautological_reflexivity": self.is_tautological_reflexivity,
            "proof_digest": self.proof_digest,
            "counterexamples": [dict(c) for c in self.counterexamples],
            "obligations": [dict(o) for o in self.obligations],
            "proof_steps": list(self.proof_steps),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Certificate":
        if not isinstance(d, dict):
            raise ValueError("Certificate payload must be a dict")
        return cls(
            status=str(d["status"]),
            statement=str(d.get("statement", "")),
            formula=str(d.get("formula", "")),
            engine=str(d.get("engine", "unknown")),
            precondition=d.get("precondition"),
            singularities=tuple(dict(s) for s in d.get("singularities", ())),
            dof=d.get("dof"),
            axiom_assumption=d.get("axiom_assumption"),
            counterexamples=tuple(dict(c) for c in d.get("counterexamples", ())),
            obligations=tuple(dict(o) for o in d.get("obligations", ())),
            proof_steps=tuple(str(s) for s in d.get("proof_steps", ())),
            obligation_status=str(d.get("obligation_status", "UNVERIFIED")),
            proposition_kind=str(d.get("proposition_kind", "empirical")),
            canonical_lhs=d.get("canonical_lhs"),
            canonical_rhs=d.get("canonical_rhs"),
            variables=tuple(str(v) for v in d.get("variables", ())),
            is_tautological_reflexivity=bool(d.get("is_tautological_reflexivity", False)),
            proof_digest=str(d.get("proof_digest", "")),
        )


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

def _emit_pow_tccs(base: sp.Expr, raw_exp: sp.Expr, tccs: list[tuple[str, sp.Expr]]) -> None:
    """Extract well-definedness TCCs for base ** raw_exp BEFORE outer cancellation."""
    exp_s = sp.simplify(raw_exp)
    base_s = sp.simplify(base)
    if exp_s.is_Integer or isinstance(exp_s, sp.Integer):
        e_val = int(exp_s)
        if e_val < 0:
            tccs.append(("neq0", base_s))
        elif e_val == 0 and (base_s.free_symbols or base_s == 0):
            tccs.append(("neq0", base_s))
        return
    if isinstance(exp_s, sp.Rational):
        if exp_s.q % 2 == 0:
            tccs.append(("gt0" if exp_s < 0 else "ge0", base_s))
        elif exp_s < 0:
            tccs.append(("neq0", base_s))
        return
    if exp_s.is_Number:
        tccs.append(("gt0" if exp_s <= 0 else "ge0", base_s))
        return
    if exp_s.free_symbols:
        if not (base_s.is_Number and base_s > 0):
            tccs.append(("gt0", base_s))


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
                return sp.Mul(sp.Integer(-1), op_val, evaluate=False)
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
                tccs.append(("neq0", sp.simplify(r)))
                return sp.Mul(l, sp.Pow(r, sp.Integer(-1), evaluate=False), evaluate=False)
            if isinstance(node.op, ast.Pow):
                _emit_pow_tccs(l, r, tccs)
                return sp.Pow(l, r, evaluate=False)
            raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            fn = node.func.id
            arg = _walk(node.args[0])
            if fn == "sqrt":
                tccs.append(("ge0", sp.simplify(arg)))
                return sp.sqrt(arg, evaluate=False)
            if fn == "log":
                tccs.append(("gt0", sp.simplify(arg)))
                return sp.log(arg, evaluate=False)
            if fn == "sin":
                return sp.sin(arg, evaluate=False)
            if fn == "cos":
                return sp.cos(arg, evaluate=False)
            if fn == "tan":
                tccs.append(("neq0", sp.cos(sp.simplify(arg))))
                return sp.tan(arg, evaluate=False)
            if fn == "exp":
                return sp.exp(arg, evaluate=False)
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
            _emit_pow_tccs(base, exp, tccs)
        elif isinstance(node, sp.log):
            tccs.append(("gt0", sp.simplify(node.args[0])))
        elif isinstance(node, sp.tan):
            tccs.append(("neq0", sp.cos(sp.simplify(node.args[0]))))
        elif isinstance(node, sp.cot):
            tccs.append(("neq0", sp.sin(sp.simplify(node.args[0]))))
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


def _sympy_to_z3_sound(
    expr: sp.Expr,
    sym_map: dict[sp.Symbol, z3.ArithRef],
    cache: dict[str, Any],
    axioms: list[z3.BoolRef],
) -> z3.ArithRef:
    """Translate SymPy expression to Z3 using sound real-arithmetic auxiliary variables & axioms."""
    if expr is sp.pi:
        if "_pi" not in cache:
            p = z3.Real("_const_pi")
            axioms.append(z3.And(p > z3.RealVal("314159265/100000000"), p < z3.RealVal("314159266/100000000")))
            cache["_pi"] = p
        return cache["_pi"]
    if expr is sp.E:
        if "_E" not in cache:
            ev = z3.Real("_const_E")
            axioms.append(z3.And(ev > z3.RealVal("271828182/100000000"), ev < z3.RealVal("271828183/100000000")))
            cache["_E"] = ev
        return cache["_E"]
    if isinstance(expr, sp.Integer):
        return z3.RealVal(int(expr))
    if isinstance(expr, sp.Rational):
        return z3.RealVal(f"{expr.p}/{expr.q}")
    if isinstance(expr, sp.Float):
        r = sp.nsimplify(expr, rational=True)
        return z3.RealVal(f"{r.p}/{r.q}")
    if isinstance(expr, sp.Symbol):
        if expr not in sym_map:
            sym_map[expr] = z3.Real(expr.name)
        return sym_map[expr]
    if isinstance(expr, sp.Add):
        res = _sympy_to_z3_sound(expr.args[0], sym_map, cache, axioms)
        for a in expr.args[1:]:
            res = res + _sympy_to_z3_sound(a, sym_map, cache, axioms)
        return res
    if isinstance(expr, sp.Mul):
        res = _sympy_to_z3_sound(expr.args[0], sym_map, cache, axioms)
        for a in expr.args[1:]:
            res = res * _sympy_to_z3_sound(a, sym_map, cache, axioms)
        return res
    if isinstance(expr, sp.exp):
        arg_s = sp.simplify(expr.args[0])
        key = f"exp:{sp.srepr(arg_s)}"
        if key not in cache:
            u_z = _sympy_to_z3_sound(arg_s, sym_map, cache, axioms)
            e_z = z3.Real(f"_exp_{len(cache)}")
            axioms.append(e_z > 0)
            axioms.append((u_z == 0) == (e_z == 1))
            axioms.append((u_z > 0) == (e_z > 1))
            axioms.append((u_z < 0) == (e_z < 1))
            exp_list = cache.setdefault("_exp_list", [])
            for prev_u, prev_e in exp_list:
                axioms.append((u_z == prev_u) == (e_z == prev_e))
                axioms.append((u_z < prev_u) == (e_z < prev_e))
                axioms.append(z3.Implies(u_z + prev_u == 0, e_z * prev_e == 1))
            exp_list.append((u_z, e_z))
            cache[key] = e_z
        return cache[key]
    if isinstance(expr, sp.log):
        arg_s = sp.simplify(expr.args[0])
        key = f"log:{sp.srepr(arg_s)}"
        if key not in cache:
            u_z = _sympy_to_z3_sound(arg_s, sym_map, cache, axioms)
            l_z = z3.Real(f"_log_{len(cache)}")
            axioms.append(u_z > 0)
            axioms.append((u_z == 1) == (l_z == 0))
            axioms.append((u_z > 1) == (l_z > 0))
            axioms.append((u_z < 1) == (l_z < 0))
            log_list = cache.setdefault("_log_list", [])
            for prev_u, prev_l in log_list:
                axioms.append((u_z == prev_u) == (l_z == prev_l))
                axioms.append((u_z < prev_u) == (l_z < prev_l))
            log_list.append((u_z, l_z))
            cache[key] = l_z
        return cache[key]
    if isinstance(expr, (sp.sin, sp.cos)):
        arg_s = sp.simplify(expr.args[0])
        tkey = f"trig:{sp.srepr(arg_s)}"
        if tkey not in cache:
            u_z = _sympy_to_z3_sound(arg_s, sym_map, cache, axioms)
            s_z = z3.Real(f"_sin_{len(cache)}")
            c_z = z3.Real(f"_cos_{len(cache)}")
            axioms.append(s_z >= -1)
            axioms.append(s_z <= 1)
            axioms.append(c_z >= -1)
            axioms.append(c_z <= 1)
            axioms.append(s_z * s_z + c_z * c_z == 1)
            axioms.append(z3.Implies(u_z == 0, z3.And(s_z == 0, c_z == 1)))
            cache[tkey] = (s_z, c_z)
        return cache[tkey][0] if isinstance(expr, sp.sin) else cache[tkey][1]
    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        exp_s = sp.simplify(exp)
        if isinstance(exp_s, sp.Integer):
            e_val = int(exp_s)
            if e_val == 0:
                return z3.RealVal(1)
            b_z = _sympy_to_z3_sound(base, sym_map, cache, axioms)
            if e_val > 0:
                out = b_z
                for _ in range(e_val - 1):
                    out = out * b_z
                return out
            # Negative integer exponent: b^(-k) = inv_b, with b != 0 and inv_b * b^k == 1
            k = -e_val
            key = f"pow:{sp.srepr(sp.simplify(base))}:{e_val}"
            if key not in cache:
                inv_z = z3.Real(f"_inv_{len(cache)}")
                p_pos = b_z
                for _ in range(k - 1):
                    p_pos = p_pos * b_z
                axioms.append(b_z != 0)
                axioms.append(inv_z * p_pos == 1)
                cache[key] = inv_z
            return cache[key]
        if isinstance(exp_s, sp.Rational):
            p, q = exp_s.p, exp_s.q
            key = f"ratpow:{sp.srepr(sp.simplify(base))}:{p}/{q}"
            if key not in cache:
                b_z = _sympy_to_z3_sound(base, sym_map, cache, axioms)
                r_z = z3.Real(f"_root_{len(cache)}")
                if q % 2 == 0:
                    axioms.append(r_z >= 0)
                    axioms.append(b_z > 0 if p < 0 else b_z >= 0)
                elif p < 0:
                    axioms.append(b_z != 0)
                lhs_pow = r_z
                for _ in range(q - 1):
                    lhs_pow = lhs_pow * r_z
                rhs_pow = b_z
                for _ in range(abs(p) - 1):
                    rhs_pow = rhs_pow * b_z
                if p >= 0:
                    axioms.append(lhs_pow == rhs_pow)
                else:
                    axioms.append(lhs_pow * rhs_pow == 1)
                cache[key] = r_z
            return cache[key]
    raise ValueError(f"Unsupported SymPy node for sound Z3 translation: {type(expr).__name__}")


def _eval_real_point(expr: sp.Expr, subs_map: dict[sp.Symbol, sp.Expr]) -> sp.Float | None:
    """Evaluate a SymPy expression at a concrete real point; return None if non-real or undefined."""
    try:
        val = expr.doit().subs(subs_map)
        if val.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
            return None
        cval = complex(val.evalf(50))
        if abs(cval.imag) > 1e-30:
            return None
        return sp.Float(cval.real, 50)
    except Exception:
        return None


def _point_satisfies_all_tccs(
    pt: dict[sp.Symbol, sp.Expr], tccs: Sequence[tuple[str, sp.Expr]]
) -> bool:
    """Rigorous verification that a concrete real point satisfies every TCC."""
    for kind, arg in tccs:
        val = _eval_real_point(arg, pt)
        if val is None:
            return False
        if kind == "neq0":
            if abs(float(val)) <= 1e-25:
                return False
        elif kind == "ge0":
            if val < -sp.Float("1e-30"):
                return False
        elif kind == "gt0":
            if val <= sp.Float("1e-30"):
                return False
    return True


def _z3_val_to_sympy(val: z3.ExprRef) -> sp.Expr | None:
    if z3.is_int_value(val):
        return sp.Integer(val.as_long())
    if z3.is_rational_value(val):
        return sp.Rational(val.numerator_as_long(), val.denominator_as_long())
    return None


def _find_concrete_tcc_witness(
    tccs: Sequence[tuple[str, sp.Expr]],
    all_syms: Sequence[sp.Symbol],
    z3_candidate_pt: dict[sp.Symbol, sp.Expr] | None = None,
) -> dict[sp.Symbol, sp.Expr] | None:
    """Search for an exact concrete real point satisfying all TCCs."""
    if not all_syms:
        return {} if _point_satisfies_all_tccs({}, tccs) else None
    if z3_candidate_pt is not None and _point_satisfies_all_tccs(z3_candidate_pt, tccs):
        return z3_candidate_pt

    grid = (
        sp.Integer(0),
        sp.Integer(1),
        sp.Integer(-1),
        sp.Integer(2),
        sp.Integer(-2),
        sp.Rational(1, 2),
        sp.Rational(-1, 2),
        sp.Integer(3),
        sp.Integer(-3),
        sp.Rational(1, 3),
        sp.Rational(3, 2),
        sp.Integer(5),
        sp.Integer(-5),
        sp.Rational(1, 10),
    )
    if len(all_syms) == 1:
        s0 = all_syms[0]
        for g in grid:
            pt = {s0: g}
            if _point_satisfies_all_tccs(pt, tccs):
                return pt
        return None
    if len(all_syms) <= 3:
        import itertools

        short_grid = grid[:7]
        for combo in itertools.product(short_grid, repeat=len(all_syms)):
            pt = dict(zip(all_syms, combo))
            if _point_satisfies_all_tccs(pt, tccs):
                return pt
        return None

    rng = np.random.default_rng(727)
    for _ in range(48):
        pt = {
            s: sp.Rational(int(rng.integers(-12, 13)), int(rng.integers(1, 5)))
            for s in all_syms
        }
        if _point_satisfies_all_tccs(pt, tccs):
            return pt
    return None


def _tcc_to_str(kind: str, arg: sp.Expr) -> str:
    arg_s = str(sp.factor(arg))
    if kind == "neq0":
        if len(arg.free_symbols) == 1:
            sym = next(iter(arg.free_symbols))
            try:
                sols = sp.solve(arg, sym)
                if sols and all(getattr(s, "is_Number", False) for s in sols):
                    return " and ".join(f"{sym} != {s}" for s in sols)
            except Exception:
                pass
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


def _verify_tccs(
    tccs: Sequence[tuple[str, sp.Expr]], all_syms: Sequence[sp.Symbol]
) -> tuple[str, str, dict[str, Any] | None, list[dict[str, Any]], list[str]]:
    """Soundly verify TCC domain non-emptiness and universality/singularities.

    Returns (domain_status, universality_status, domain_witness, singularities, pre_strs)
    where statuses are strictly in OBLIGATION_STATUSES.
    """
    if not tccs:
        return "PROVED_TRUE", "PROVED_TRUE", {}, [], []

    pre_strs: list[str] = []
    for kind, arg in tccs:
        s = _tcc_to_str(kind, arg)
        if s not in pre_strs:
            pre_strs.append(s)

    sym_map = {s: z3.Real(s.name) for s in all_syms}
    cache: dict[str, Any] = {}
    axioms: list[z3.BoolRef] = []
    z3_constraints: list[z3.BoolRef] = []
    has_unencoded = False

    for kind, arg in tccs:
        try:
            z3_arg = _sympy_to_z3_sound(arg.doit(), sym_map, cache, axioms)
            if kind == "neq0":
                z3_constraints.append(z3_arg != 0)
            elif kind == "ge0":
                z3_constraints.append(z3_arg >= 0)
            elif kind == "gt0":
                z3_constraints.append(z3_arg > 0)
        except ValueError:
            has_unencoded = True

    # 1. Domain emptiness check via Z3 + sound transcendental axioms
    z3_candidate_pt: dict[sp.Symbol, sp.Expr] | None = None
    if z3_constraints:
        s_nonempty = z3.Solver()
        s_nonempty.set("timeout", 2500)
        s_nonempty.add(*axioms, *z3_constraints)
        ne_res = s_nonempty.check()
        if ne_res == z3.unsat:
            return "DOMAIN_EMPTY", "PROVED_FALSE", None, [], pre_strs
        if ne_res == z3.sat:
            m = s_nonempty.model()
            cand: dict[sp.Symbol, sp.Expr] = {}
            ok_model = True
            for s in all_syms:
                sv = _z3_val_to_sympy(m.eval(sym_map[s], model_completion=True))
                if sv is None:
                    ok_model = False
                    break
                cand[s] = sv
            if ok_model:
                z3_candidate_pt = cand

    # 2. Constructive concrete real witness check (never trust over-approximation sat blindly)
    witness_sym = _find_concrete_tcc_witness(tccs, all_syms, z3_candidate_pt)
    if witness_sym is None:
        # Univariate SymPy emptiness fallback
        if len(all_syms) == 1:
            sym0 = all_syms[0]
            try:
                dom_set: sp.Set = sp.S.Reals
                for kind, arg in tccs:
                    arg_d = arg.doit()
                    if kind == "ge0":
                        dom_set = sp.Intersection(dom_set, sp.solveset(arg_d >= 0, sym0, sp.S.Reals))
                    elif kind == "gt0":
                        dom_set = sp.Intersection(dom_set, sp.solveset(arg_d > 0, sym0, sp.S.Reals))
                    elif kind == "neq0":
                        zeros = sp.solveset(sp.Eq(arg_d, 0), sym0, sp.S.Reals)
                        if not isinstance(zeros, sp.ConditionSet):
                            dom_set = sp.Complement(dom_set, zeros)
                if dom_set is sp.S.EmptySet:
                    return "DOMAIN_EMPTY", "PROVED_FALSE", None, [], pre_strs
            except Exception:
                pass
        return "SOLVER_UNKNOWN", "SOLVER_UNKNOWN", None, [], pre_strs

    domain_witness = {s.name: str(witness_sym[s]) for s in all_syms}

    # 3. Universality / Singularity check
    if has_unencoded or not z3_constraints:
        return "PROVED_TRUE", "SOLVER_UNKNOWN", domain_witness, [], pre_strs

    s_sing = z3.Solver()
    s_sing.set("timeout", 2500)
    s_sing.add(*axioms, z3.Not(z3.And(*z3_constraints)))
    sing_res = s_sing.check()

    if sing_res == z3.unsat:
        return "PROVED_TRUE", "PROVED_TRUE", domain_witness, [], []

    if sing_res == z3.unknown:
        return "PROVED_TRUE", "SOLVER_UNKNOWN", domain_witness, [], pre_strs

    singularities: list[dict[str, Any]] = []
    for _ in range(4):
        if s_sing.check() != z3.sat:
            break
        m = s_sing.model()
        cand_sym = {s: _z3_val_to_sympy(m.eval(sym_map[s], model_completion=True)) for s in all_syms}
        if all(v is not None for v in cand_sym.values()):
            pt_sym = {s: cand_sym[s] for s in all_syms if cand_sym[s] is not None}
            if not _point_satisfies_all_tccs(pt_sym, tccs):
                singularities.append({s.name: _z3_val_to_py(m.eval(sym_map[s], model_completion=True)) for s in all_syms})
        block = z3.Or(*(sym_map[s] != m.eval(sym_map[s], model_completion=True) for s in all_syms))
        s_sing.add(block)

    if singularities:
        return "PROVED_TRUE", "PROVED_FALSE", domain_witness, singularities, pre_strs
    return "PROVED_TRUE", "SOLVER_UNKNOWN", domain_witness, [], pre_strs


# ---------------------------------------------------------------------------
# Step C: Unconditional & Conditional Formal Provers
# ---------------------------------------------------------------------------

def _prove_diff_on_domain(
    lhs_sp: sp.Expr,
    rhs_sp: sp.Expr,
    tccs: Sequence[tuple[str, sp.Expr]],
    trig_vars: Sequence[sp.Symbol],
) -> tuple[bool, str, sp.Expr]:
    """Check whether lhs_sp == rhs_sp symbolically on the TCC-constrained domain."""
    lhs_d = lhs_sp.doit()
    rhs_d = rhs_sp.doit()
    diff = sp.simplify(sp.cancel(lhs_d - rhs_d))
    if diff == 0:
        return True, "sympy-ideal+z3-tcc", diff

    if any(k in ("ge0", "gt0") for k, _ in tccs):
        pos_subs = {}
        for kind, arg in tccs:
            arg_d = sp.simplify(arg.doit())
            if kind in ("ge0", "gt0") and isinstance(arg_d, sp.Symbol):
                pos_subs[arg_d] = sp.Symbol(f"_nn_{arg_d.name}", positive=(kind == "gt0"), nonnegative=True)
        if pos_subs:
            diff_pos = sp.simplify(sp.cancel((lhs_d - rhs_d).subs(pos_subs)))
            if diff_pos == 0:
                return True, "sympy-ideal+z3-tcc", sp.Integer(0)

    if trig_vars:
        expr = sp.expand_trig(lhs_d - rhs_d)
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
            return True, "sympy-ideal+z3-tcc", sp.Integer(0)

    return False, "sympy-ideal+z3-tcc", diff


def _normalize_real_symbols(expr: sp.Expr) -> sp.Expr:
    """Unify all free symbols in a SymPy expression to real=True for consistent ring comparison."""
    subs = {s: sp.Symbol(s.name, real=True) for s in expr.free_symbols if not s.is_real}
    return expr.subs(subs) if subs else expr


def prove_algebraic_identity(
    lhs: sp.Expr | str,
    rhs: sp.Expr | str,
    *,
    statement: str = "",
    trig_vars: Sequence[sp.Symbol] = (),
) -> Certificate:
    """Prove algebraic/rational/trig identity AFTER extracting pre-simplification domain TCCs."""
    tccs: list[tuple[str, sp.Expr]] = []
    syms: set[sp.Symbol] = set(_normalize_real_symbols(v) for v in trig_vars)

    if isinstance(lhs, str):
        lhs_sp, t_l, s_l = _ast_to_sympy_and_tccs(lhs)
        tccs.extend(t_l)
        syms.update(s_l)
    else:
        lhs_sp = _normalize_real_symbols(lhs)
        tccs.extend(_sympy_extract_tccs(lhs_sp))
        syms.update(lhs_sp.free_symbols)

    if isinstance(rhs, str):
        rhs_sp, t_r, s_r = _ast_to_sympy_and_tccs(rhs)
        tccs.extend(t_r)
        syms.update(s_r)
    else:
        rhs_sp = _normalize_real_symbols(rhs)
        tccs.extend(_sympy_extract_tccs(rhs_sp))
        syms.update(rhs_sp.free_symbols)

    trig_vars = tuple(_normalize_real_symbols(v) for v in trig_vars)

    ordered_syms = sorted(syms, key=lambda s: s.name)
    var_names = tuple(s.name for s in ordered_syms)
    domain_status, univ_status, domain_witness, singularities, pre_strs = _verify_tccs(tccs, ordered_syms)

    stmt = statement or f"{lhs} = {rhs}"
    lhs_doit = sp.simplify(lhs_sp.doit())
    rhs_doit = sp.simplify(rhs_sp.doit())
    formula_s = f"{lhs_doit} = {rhs_doit}"
    canon_lhs = str(lhs_doit)
    canon_rhs = str(rhs_doit)
    is_reflexive = bool(sp.srepr(lhs_sp) == sp.srepr(rhs_sp))

    if domain_status == "DOMAIN_EMPTY":
        ob = ProofObligation(
            name="domain_nonempty",
            goal=f"Exists x: {' and '.join(pre_strs)}",
            status="DOMAIN_EMPTY",
            result="unsat (empty domain)",
            engine="z3-tcc",
        )
        return Certificate(
            status="REFUTED",
            statement=stmt,
            formula=formula_s,
            precondition=" and ".join(pre_strs) if pre_strs else None,
            engine="z3-tcc-domain-check",
            obligation_status="DOMAIN_EMPTY",
            proposition_kind="algebraic_identity",
            canonical_lhs=canon_lhs,
            canonical_rhs=canon_rhs,
            variables=var_names,
            is_tautological_reflexivity=is_reflexive,
            obligations=(ob.to_dict(),),
            proof_steps=(
                f"Extracted domain TCCs: {' and '.join(pre_strs)}.",
                "Z3/SymPy proved the conjunction of TCCs is unsatisfiable over R; vacuous proof rejected.",
            ),
        )

    if domain_status != "PROVED_TRUE":
        ob = ProofObligation(
            name="domain_nonempty",
            goal=f"Exists x: {' and '.join(pre_strs)}",
            status="SOLVER_UNKNOWN",
            result="unknown (no verified real domain witness)",
            engine="z3-tcc",
        )
        return Certificate(
            status="CONJECTURE_SURVIVED_FALSIFICATION",
            statement=stmt,
            formula=formula_s,
            precondition=" and ".join(pre_strs) if pre_strs else None,
            engine="z3-tcc-domain-check",
            obligation_status="SOLVER_UNKNOWN",
            proposition_kind="algebraic_identity",
            canonical_lhs=canon_lhs,
            canonical_rhs=canon_rhs,
            variables=var_names,
            is_tautological_reflexivity=is_reflexive,
            obligations=(ob.to_dict(),),
            proof_steps=(
                f"Extracted domain TCCs: {' and '.join(pre_strs)}.",
                "Domain non-emptiness could not be constructively witnessed over R; proof withheld.",
            ),
        )

    proved_eq, engine_name, diff = _prove_diff_on_domain(lhs_sp, rhs_sp, tccs, trig_vars)
    if proved_eq:
        if not tccs or (univ_status == "PROVED_TRUE" and not singularities):
            obs = (
                ProofObligation(
                    name="tcc_singularities == empty",
                    goal="Forall x: TCCs(x)",
                    status="PROVED_TRUE",
                    result="unsat (all R)",
                    engine="z3-tcc",
                    witness=domain_witness,
                ).to_dict(),
                ProofObligation(
                    name="cancel(lhs - rhs) == 0",
                    goal=f"{canon_lhs} == {canon_rhs}",
                    status="PROVED_TRUE",
                    result="0",
                    engine=engine_name,
                ).to_dict(),
            )
            return Certificate(
                status="PROVED_UNCONDITIONAL",
                statement=stmt,
                formula=formula_s,
                engine=engine_name,
                obligation_status="PROVED_TRUE",
                proposition_kind="algebraic_identity",
                canonical_lhs=canon_lhs,
                canonical_rhs=canon_rhs,
                variables=var_names,
                is_tautological_reflexivity=is_reflexive,
                obligations=obs,
                proof_steps=(
                    "No domain singularities exist over R.",
                    f"Canonical simplification of ({lhs_doit}) - ({rhs_doit}) yields 0.",
                ),
            )

        pre_text = " and ".join(pre_strs)
        obs = (
            ProofObligation(
                name="domain_nonempty",
                goal=f"Exists x: {pre_text}",
                status="PROVED_TRUE",
                result=f"witness={domain_witness}",
                engine="z3-tcc",
                witness=domain_witness,
            ).to_dict(),
            ProofObligation(
                name=f"singularities_check ({pre_text})",
                goal="Identify domain boundary / singularities",
                status="PROVED_TRUE",
                result=str(singularities) if singularities else f"restricted ({univ_status})",
                engine="z3-tcc",
                witness=singularities,
            ).to_dict(),
            ProofObligation(
                name="cancel(lhs - rhs) == 0 on domain",
                goal=f"({pre_text}) => ({canon_lhs} == {canon_rhs})",
                status="PROVED_TRUE",
                result="0",
                engine=engine_name,
            ).to_dict(),
        )
        return Certificate(
            status="PROVED_CONDITIONAL_DOMAIN",
            statement=f"When ({pre_text}): {stmt}",
            formula=formula_s,
            precondition=pre_text,
            singularities=tuple(singularities),
            engine=engine_name,
            obligation_status="PROVED_TRUE",
            proposition_kind="algebraic_identity",
            canonical_lhs=canon_lhs,
            canonical_rhs=canon_rhs,
            variables=var_names,
            is_tautological_reflexivity=is_reflexive,
            obligations=obs,
            proof_steps=(
                f"Pre-simplification TCCs extracted: {pre_text} (witness={domain_witness}).",
                f"Singularities/boundary witnesses outside domain: {singularities}." if singularities else "Domain positivity/non-zero constraint active.",
                "On the well-defined domain, canonical simplification yields 0.",
            ),
        )

    # Disproved on valid domain witness if possible
    if domain_witness is not None:
        sub_pt = {s: sp.sympify(domain_witness[s.name]) for s in ordered_syms if s.name in domain_witness}
        lv = _eval_real_point(lhs_sp, sub_pt)
        rv = _eval_real_point(rhs_sp, sub_pt)
        if lv is not None and rv is not None and abs(float(lv - rv)) > 1e-12:
            ce = dict(domain_witness)
            ce["lhs"] = float(lv)
            ce["rhs"] = float(rv)
            return Certificate(
                status="REFUTED",
                statement=stmt,
                formula=formula_s,
                precondition=" and ".join(pre_strs) if pre_strs else None,
                singularities=tuple(singularities),
                engine=engine_name,
                obligation_status="PROVED_FALSE",
                proposition_kind="algebraic_identity",
                canonical_lhs=canon_lhs,
                canonical_rhs=canon_rhs,
                variables=var_names,
                is_tautological_reflexivity=is_reflexive,
                counterexamples=(ce,),
                obligations=(
                    ProofObligation(
                        name="identity_check",
                        goal=f"{canon_lhs} == {canon_rhs}",
                        status="PROVED_FALSE",
                        result=f"counterexample={ce}",
                        engine=engine_name,
                        witness=ce,
                    ).to_dict(),
                ),
                proof_steps=(f"Explicit domain counterexample found at {ce}.",),
            )

    return Certificate(
        status="CONJECTURE_SURVIVED_FALSIFICATION",
        statement=stmt,
        formula=formula_s,
        precondition=" and ".join(pre_strs) if pre_strs else None,
        singularities=tuple(singularities),
        engine=engine_name,
        obligation_status="SOLVER_UNKNOWN",
        proposition_kind="algebraic_identity",
        canonical_lhs=canon_lhs,
        canonical_rhs=canon_rhs,
        variables=var_names,
        is_tautological_reflexivity=is_reflexive,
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
    canonical_lhs: str | None = None,
    canonical_rhs: str | None = None,
    variables: Sequence[str] = ("n",),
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

    b_status = "PROVED_TRUE" if base_res == z3.unsat else ("PROVED_FALSE" if base_res == z3.sat else "SOLVER_UNKNOWN")
    s_status = "PROVED_TRUE" if step_res == z3.unsat else ("PROVED_FALSE" if step_res == z3.sat else "SOLVER_UNKNOWN")
    obligations = (
        ProofObligation(
            name=f"base_case (n={n0})",
            goal=f"S({n0}) == {base_val}",
            status=b_status,
            result=str(base_res),
            engine="z3-induction",
        ).to_dict(),
        ProofObligation(
            name=f"inductive_step (n>={n0})",
            goal=f"n >= {n0} /\\ P(n) => P(n+1)",
            status=s_status,
            result=str(step_res),
            engine="z3-induction",
        ).to_dict(),
    )
    if base_res == z3.unsat and step_res == z3.unsat:
        return Certificate(
            status="PROVED_UNCONDITIONAL",
            statement=statement or formula,
            formula=formula,
            engine="z3-induction",
            obligation_status="PROVED_TRUE",
            proposition_kind="sum_induction",
            canonical_lhs=canonical_lhs or f"Sum_{{k={n0}}}^n",
            canonical_rhs=canonical_rhs or formula,
            variables=tuple(variables),
            obligations=obligations,
            proof_steps=(
                f"Base obligation Not(P({n0})) checked by Z3 -> unsat.",
                f"Inductive step (n >= {n0} /\\ P(n) /\\ S(n+1)=S(n)+term(n+1) /\\ Not(P(n+1))) checked by Z3 -> unsat.",
            ),
        )
    overall = "PROVED_FALSE" if (base_res == z3.sat or step_res == z3.sat) else "SOLVER_UNKNOWN"
    return Certificate(
        status="CONJECTURE_SURVIVED_FALSIFICATION",
        statement=statement or formula,
        formula=formula,
        engine="z3-induction",
        obligation_status=overall,
        proposition_kind="sum_induction",
        canonical_lhs=canonical_lhs or f"Sum_{{k={n0}}}^n",
        canonical_rhs=canonical_rhs or formula,
        variables=tuple(variables),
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

    b_status = "PROVED_TRUE" if base_res == z3.unsat else "SOLVER_UNKNOWN"
    s_status = "PROVED_TRUE" if step_res == z3.unsat else "SOLVER_UNKNOWN"
    obligations = (
        ProofObligation(
            name="base_case (n=1)",
            goal="F_2*F_0 - F_1^2 == -1",
            status=b_status,
            result=str(base_res),
            engine="z3-induction",
        ).to_dict(),
        ProofObligation(
            name="inductive_step (n>=1)",
            goal="F_{n+2}*F_n - F_{n+1}^2 == (-1)^{n+1}",
            status=s_status,
            result=str(step_res),
            engine="z3-induction",
        ).to_dict(),
    )
    proved = base_res == z3.unsat and step_res == z3.unsat
    return Certificate(
        status="PROVED_UNCONDITIONAL" if proved else "CONJECTURE_SURVIVED_FALSIFICATION",
        statement="Cassini's Identity: F_{n+1}*F_{n-1} - F_n^2 = (-1)^n for all n >= 1",
        formula="F(n+1)*F(n-1) - F(n)^2 = (-1)^n",
        engine="z3-induction",
        obligation_status="PROVED_TRUE" if proved else "SOLVER_UNKNOWN",
        proposition_kind="sequence_identity",
        canonical_lhs="F(n+1)*F(n-1) - F(n)**2",
        canonical_rhs="(-1)**n",
        variables=("F", "n"),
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
            obligation_status="PROVED_TRUE",
            proposition_kind="universal_smt",
            variables=tuple(var_names),
            obligations=(
                ProofObligation(
                    name="universal_smt",
                    goal=f"Not({formula}) is unsat",
                    status="PROVED_TRUE",
                    result="unsat",
                    engine="z3-smt",
                ).to_dict(),
            ),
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
                obligation_status="PROVED_TRUE",
                proposition_kind="universal_smt",
                variables=tuple(var_names),
                counterexamples=(ce,),
                obligations=(
                    ProofObligation(
                        name="unconditional_counterexample_witnessed",
                        goal=f"Verify unconditional counterexample {ce}",
                        status="PROVED_TRUE",
                        result=str(ce),
                        engine="z3-smt",
                        witness=ce,
                    ).to_dict(),
                    ProofObligation(
                        name=f"conditional_proof ({pre_str})",
                        goal=f"({pre_str}) => ({formula})",
                        status="PROVED_TRUE",
                        result="unsat",
                        engine="z3-smt",
                    ).to_dict(),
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
            obligation_status="PROVED_FALSE",
            proposition_kind="universal_smt",
            variables=tuple(var_names),
            counterexamples=(ce,),
            obligations=(
                ProofObligation(
                    name="universal_smt",
                    goal=formula,
                    status="PROVED_FALSE",
                    result=f"counterexample={ce}",
                    engine="z3-smt",
                    witness=ce,
                ).to_dict(),
            ),
            proof_steps=(f"Refuted by explicit counterexample: {ce}.",),
        )

    return Certificate(
        status="CONJECTURE_SURVIVED_FALSIFICATION",
        statement=statement,
        formula=formula,
        engine="z3-smt",
        obligation_status="SOLVER_UNKNOWN",
        proposition_kind="universal_smt",
        variables=tuple(var_names),
        obligations=(
            ProofObligation(
                name="universal_smt",
                goal=formula,
                status="SOLVER_UNKNOWN",
                result=str(res),
                engine="z3-smt",
            ).to_dict(),
        ),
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
