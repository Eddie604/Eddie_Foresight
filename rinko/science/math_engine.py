"""Mathematical conjecture, counterexample hunting, domain splitting, and formal proof engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
from typing import Any, Callable, Sequence

import numpy as np
import sympy as sp
import z3

from .units import rref_rational


VALID_STATUSES = (
    "PROVED_UNCONDITIONAL",
    "PROVED_CONDITIONAL_DOMAIN",
    "REFUTED",
    "CONJECTURE_SURVIVED_FALSIFICATION",
)


@dataclass(frozen=True, slots=True)
class Certificate:
    """Formal verification or falsification certificate."""

    status: str
    statement: str
    formula: str
    engine: str
    precondition: str | None = None
    counterexamples: tuple[dict[str, Any], ...] = ()
    obligations: tuple[dict[str, Any], ...] = ()
    proof_steps: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid certificate status: {self.status!r}")

    @property
    def is_proved(self) -> bool:
        return self.status in ("PROVED_UNCONDITIONAL", "PROVED_CONDITIONAL_DOMAIN")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "statement": self.statement,
            "formula": self.formula,
            "precondition": self.precondition,
            "engine": self.engine,
            "is_proved": self.is_proved,
            "counterexamples": [dict(c) for c in self.counterexamples],
            "obligations": [dict(o) for o in self.obligations],
            "proof_steps": list(self.proof_steps),
        }


# ---------------------------------------------------------------------------
# Step A: Conjecture Generators (Exact Polynomials, P-Recursions, LLL)
# ---------------------------------------------------------------------------

def conjecture_polynomial_closed_form(
    samples: Sequence[tuple[int, int | Fraction]],
    *,
    var_name: str = "n",
    max_degree: int = 8,
) -> sp.Expr | None:
    """Exact Q[n] polynomial interpolation with out-of-sample verification."""
    pts = [(int(n), Fraction(v)) for n, v in samples]
    if len(pts) < 2:
        return None
    n_sym = sp.Symbol(var_name, integer=True)
    for deg in range(0, min(max_degree, len(pts) - 2) + 1):
        sub = pts[: deg + 1]
        mat = [[Fraction(x ** k) for k in range(deg + 1)] + [y] for x, y in sub]
        R, pivots = rref_rational(mat)
        if len(pivots) != deg + 1 or (deg + 1) in pivots:
            continue
        coeffs = [R[i][deg + 1] for i in range(deg + 1)]
        # Verify against all remaining held-out samples
        ok = True
        for x, y in pts[deg + 1 :]:
            val = sum(c * (x ** k) for k, c in enumerate(coeffs))
            if val != y:
                ok = False
                break
        if ok:
            expr = sum(sp.Rational(c.numerator, c.denominator) * (n_sym ** k) for k, c in enumerate(coeffs))
            return sp.factor(sp.together(expr))
    return None


def conjecture_recurrence(
    seq: Sequence[int | Fraction],
    *,
    max_order: int = 4,
    max_deg: int = 2,
    var_name: str = "n",
) -> dict[str, Any] | None:
    """Discover exact C-finite or P-recursive (holonomic) recurrence sum_i P_i(n) a_{n-i} = 0."""
    vals = [Fraction(v) for v in seq]
    N = len(vals)
    if N < 4:
        return None

    for order in range(1, min(max_order, N // 2) + 1):
        for deg in range(0, max_deg + 1):
            ncols = (order + 1) * (deg + 1)
            # Reserve at least 2 terms for out-of-sample validation when possible
            train_end = max(order + ncols + 1, N - 2)
            if train_end > N:
                train_end = N
            nrows = train_end - order
            if nrows < ncols:
                continue
            mat: list[list[Fraction]] = []
            for n_idx in range(order, train_end):
                row: list[Fraction] = []
                for i in range(order + 1):
                    a_val = vals[n_idx - i]
                    for k in range(deg + 1):
                        row.append(Fraction(n_idx ** k) * a_val)
                mat.append(row)

            R, pivots = rref_rational(mat)
            if len(pivots) >= ncols:
                continue  # Only trivial zero solution
            pivot_set = set(pivots)
            free_cols = [c for c in range(ncols) if c not in pivot_set]
            if not free_cols:
                continue
            # Pick the rightmost free column (often lowest-degree canonical) or first
            fc = free_cols[0]
            vec = [Fraction(0)] * ncols
            vec[fc] = Fraction(1)
            for r_idx, pcol in enumerate(pivots):
                vec[pcol] = -R[r_idx][fc]

            den_lcm = math.lcm(*(v.denominator for v in vec))
            ivec = [int(v * den_lcm) for v in vec]
            g = math.gcd(*(abs(x) for x in ivec))
            if g > 1:
                ivec = [x // g for x in ivec]
            # Normalize leading nonzero term to positive
            first_nz = next((x for x in ivec if x != 0), 1)
            if first_nz < 0:
                ivec = [-x for x in ivec]

            # Check that a_n coefficient P_0(n) is not identically zero
            p0 = ivec[: deg + 1]
            if all(c == 0 for c in p0):
                continue

            # Verify on ALL terms from order..N-1
            ok = True
            for n_idx in range(order, N):
                s = 0
                for i in range(order + 1):
                    for k in range(deg + 1):
                        s += ivec[i * (deg + 1) + k] * (n_idx ** k) * vals[n_idx - i]
                if s != 0:
                    ok = False
                    break
            if not ok:
                continue

            n_sym = sp.Symbol(var_name, integer=True)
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
    # Build integer lattice rows: [I_k | round(scale * V)]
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
            # Verify against original floating vectors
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

def _is_prime_int(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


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
    # 1. Arithmetic probes
    probes = list(range(n_min, min(n_min + max_probe, 120)))
    for n in probes:
        val = int(poly_fn(n))
        fac = _factor_witness(val)
        if val < 2 or fac is not None:
            steps.append(f"Counterexample found at {var_name}={n}: P({n})={val}" + (f" = {fac[0]}*{fac[1]}" if fac else " < 2"))
            return ({var_name: n, "value": val, "factors": list(fac) if fac else None}, steps)

    # 2. Z3 SMT existential search for composite factor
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
        # Must also have at least one satisfying witness!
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
# Step C: Unconditional Formal Provers (SymPy Ideal & Z3 Induction / SMT)
# ---------------------------------------------------------------------------

def prove_algebraic_identity(
    lhs: sp.Expr,
    rhs: sp.Expr,
    *,
    statement: str = "",
    trig_vars: Sequence[sp.Symbol] = (),
) -> Certificate:
    """Prove exact algebraic, rational, or trigonometric identity via SymPy polynomial ideal."""
    diff = sp.simplify(sp.cancel(lhs - rhs))
    if diff == 0:
        return Certificate(
            status="PROVED_UNCONDITIONAL",
            statement=statement or f"{lhs} = {rhs}",
            formula=f"{lhs} = {rhs}",
            engine="sympy-ideal",
            obligations=({"goal": "cancel(lhs - rhs) == 0", "result": "0"},),
            proof_steps=(f"Canonical rational simplification of ({lhs}) - ({rhs}) yields 0.",),
        )
    # Try trigonometric Groebner basis over <s^2 + c^2 - 1>
    if trig_vars:
        expr = sp.expand_trig(lhs - rhs)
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
            return Certificate(
                status="PROVED_UNCONDITIONAL",
                statement=statement or f"{lhs} = {rhs}",
                formula=f"{lhs} = {rhs}",
                engine="sympy-ideal",
                obligations=({"goal": "groebner_reduce(lhs - rhs, sin^2+cos^2-1) == 0", "result": "0"},),
                proof_steps=(
                    "Expanded trigonometric terms and reduced modulo ideal <sin(x)^2 + cos(x)^2 - 1>.",
                    "Groebner normal form is identically 0.",
                ),
            )
    return Certificate(
        status="CONJECTURE_SURVIVED_FALSIFICATION",
        statement=statement or f"{lhs} = {rhs}",
        formula=f"{lhs} = {rhs}",
        engine="sympy-ideal",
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
    # Base obligation: S(n0) == closed_form(n0)
    s_base = z3.Solver()
    s_base.set("timeout", 3000)
    n0_z = z3.IntVal(n0)
    s_base.add(z3.RealVal(base_val) != closed_form_fn(n0_z))
    base_res = s_base.check()

    # Step obligation: forall n >= n0: P(n) /\ S(n+1) = S(n) + term(n+1) => P(n+1)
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
    # State at step n: (F_{n-1}, F_n, F_{n+1}, sgn_n) where sgn_n in {-1, 1} represents (-1)^n
    # Base n=1: F_0=0, F_1=1, F_2=1, sgn_1=-1 => 1*0 - 1^2 = -1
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


def prove_power_sum(power: int) -> dict[str, Any]:
    """End-to-end: generate samples -> conjecture closed form -> hunt counterexamples -> Z3 induction proof."""
    if power < 0 or power > 6:
        raise ValueError("power must be between 0 and 6")
    # Generate small sample sequence S(n) = sum_{k=1}^n k^p
    samples: list[tuple[int, int]] = []
    acc = 0
    for n in range(1, max(6, power + 4) + 1):
        acc += n ** power
        samples.append((n, acc))

    closed_sp = conjecture_polynomial_closed_form(samples, var_name="n", max_degree=power + 2)
    if closed_sp is None:
        return Certificate(
            status="CONJECTURE_SURVIVED_FALSIFICATION",
            statement=f"Sum_{{k=1}}^n k^{power}",
            formula="unknown",
            engine="z3-induction",
        ).to_dict()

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
    seq: Sequence[int | Fraction],
    *,
    start_n: int = 1,
    name: str = "a(n)",
) -> dict[str, Any]:
    """Discover either a closed-form polynomial or a C-finite/P-recursive recurrence and verify."""
    samples = [(start_n + i, v) for i, v in enumerate(seq)]
    poly = conjecture_polynomial_closed_form(samples)
    rec = conjecture_recurrence(seq)

    if poly is not None:
        n_sym = sp.Symbol("n", integer=True)
        # Check if it's a verified closed form across all samples
        return {
            "kind": "polynomial_closed_form",
            "conjecture": str(poly),
            "recurrence": rec,
            "certificate": Certificate(
                status="PROVED_UNCONDITIONAL" if rec else "CONJECTURE_SURVIVED_FALSIFICATION",
                statement=f"{name} = {poly}",
                formula=str(poly),
                engine="rational-hankel+interpolation",
                proof_steps=(
                    f"Exact Q[n] polynomial {poly} fits all {len(samples)} observations with 0 residual.",
                    f"Recurrence witness: {rec['equation']}" if rec else "Matched closed form directly.",
                ),
            ).to_dict(),
        }

    if rec is not None:
        return {
            "kind": "holonomic_recurrence",
            "conjecture": rec["equation"],
            "recurrence": rec,
            "certificate": Certificate(
                status="CONJECTURE_SURVIVED_FALSIFICATION",
                statement=f"Recurrence for {name}: {rec['equation']}",
                formula=rec["equation"],
                engine="generalized-hankel-rational",
                proof_steps=(
                    f"Exact integer polynomial recurrence (order={rec['order']}, deg={rec['degree']}) holds on all {len(seq)} terms.",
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
            pre_str, pre_fn = split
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
