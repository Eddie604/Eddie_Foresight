"""Physical dimensional algebra and exact rational Buckingham Pi reduction."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Iterable, Sequence

import numpy as np

DIM_NAMES = ("M", "L", "T", "I", "Theta")


def _to_frac(v: int | float | str | Fraction) -> Fraction:
    if isinstance(v, Fraction):
        return v
    if isinstance(v, int):
        return Fraction(v, 1)
    if isinstance(v, str):
        return Fraction(v.strip())
    return Fraction(v).limit_denominator(1000)


@dataclass(frozen=True, slots=True)
class Dimension:
    """5-dimensional rational physical dimension vector (M, L, T, I, Theta)."""

    exponents: tuple[Fraction, Fraction, Fraction, Fraction, Fraction] = (
        Fraction(0),
        Fraction(0),
        Fraction(0),
        Fraction(0),
        Fraction(0),
    )

    def __post_init__(self) -> None:
        if len(self.exponents) != 5:
            raise ValueError("Dimension requires exactly 5 exponents (M, L, T, I, Theta)")
        norm = tuple(_to_frac(x) for x in self.exponents)
        object.__setattr__(self, "exponents", norm)

    @classmethod
    def make(
        cls,
        M: int | Fraction = 0,
        L: int | Fraction = 0,
        T: int | Fraction = 0,
        I: int | Fraction = 0,
        Theta: int | Fraction = 0,
    ) -> "Dimension":
        return cls((_to_frac(M), _to_frac(L), _to_frac(T), _to_frac(I), _to_frac(Theta)))

    @property
    def is_dimensionless(self) -> bool:
        return all(e == 0 for e in self.exponents)

    def __mul__(self, other: "Dimension") -> "Dimension":
        return Dimension(tuple(a + b for a, b in zip(self.exponents, other.exponents)))  # type: ignore[arg-type]

    def __truediv__(self, other: "Dimension") -> "Dimension":
        return Dimension(tuple(a - b for a, b in zip(self.exponents, other.exponents)))  # type: ignore[arg-type]

    def __pow__(self, power: int | Fraction) -> "Dimension":
        p = _to_frac(power)
        return Dimension(tuple(a * p for a in self.exponents))  # type: ignore[arg-type]

    def inverse(self) -> "Dimension":
        return Dimension(tuple(-a for a in self.exponents))  # type: ignore[arg-type]

    def pretty(self) -> str:
        if self.is_dimensionless:
            return "1"
        parts = []
        for sym, exp in zip(DIM_NAMES, self.exponents):
            if exp == 0:
                continue
            if exp == 1:
                parts.append(sym)
            else:
                parts.append(f"{sym}^{exp}")
        return " * ".join(parts)

    def to_dict(self) -> dict[str, str]:
        return {name: str(exp) for name, exp in zip(DIM_NAMES, self.exponents)}

    @classmethod
    def from_dict(cls, data: dict[str, int | float | str | Fraction]) -> "Dimension":
        return cls(tuple(_to_frac(data.get(name, 0)) for name in DIM_NAMES))  # type: ignore[arg-type]

    @classmethod
    def parse(cls, spec: "str | Dimension | dict | Sequence") -> "Dimension":
        if isinstance(spec, Dimension):
            return spec
        if isinstance(spec, dict):
            return cls.from_dict(spec)
        if isinstance(spec, (tuple, list)) and len(spec) == 5:
            return cls(tuple(_to_frac(x) for x in spec))  # type: ignore[arg-type]
        if isinstance(spec, str):
            key = spec.strip()
            if key in SI_DIMENSIONS:
                return SI_DIMENSIONS[key]
            if key in ("1", "dimensionless", ""):
                return DIMLESS
            # Support simple "M*L^2*T^-2" or "L / T^2" notation
            exps = [Fraction(0)] * 5
            idx_map = {n: i for i, n in enumerate(DIM_NAMES)}
            idx_map["Θ"] = 4
            sign = 1
            for side in key.split("/"):
                for token in side.replace("*", " ").split():
                    token = token.strip()
                    if not token:
                        continue
                    if "^" in token:
                        base, pw = token.split("^", 1)
                        p = _to_frac(pw)
                    else:
                        base, p = token, Fraction(1)
                    if base not in idx_map:
                        raise ValueError(f"Unknown dimension symbol: {base!r}")
                    exps[idx_map[base]] += sign * p
                sign = -1
            return cls(tuple(exps))  # type: ignore[arg-type]
        raise ValueError(f"Cannot parse Dimension from {spec!r}")


DIMLESS = Dimension.make()
MASS = Dimension.make(M=1)
LENGTH = Dimension.make(L=1)
TIME = Dimension.make(T=1)
CURRENT = Dimension.make(I=1)
TEMP = Dimension.make(Theta=1)
AREA = Dimension.make(L=2)
VOLUME = Dimension.make(L=3)
FREQUENCY = Dimension.make(T=-1)
VELOCITY = Dimension.make(L=1, T=-1)
ACCELERATION = Dimension.make(L=1, T=-2)
FORCE = Dimension.make(M=1, L=1, T=-2)
MOMENTUM = Dimension.make(M=1, L=1, T=-1)
ANGULAR_MOMENTUM = Dimension.make(M=1, L=2, T=-1)
ENERGY = Dimension.make(M=1, L=2, T=-2)
POWER = Dimension.make(M=1, L=2, T=-3)
PRESSURE = Dimension.make(M=1, L=-1, T=-2)
DENSITY = Dimension.make(M=1, L=-3)
SPRING_K = Dimension.make(M=1, T=-2)
CHARGE = Dimension.make(T=1, I=1)
VOLTAGE = Dimension.make(M=1, L=2, T=-3, I=-1)
RESISTANCE = Dimension.make(M=1, L=2, T=-3, I=-2)
CAPACITANCE = Dimension.make(M=-1, L=-2, T=4, I=2)
MAGNETIC_B = Dimension.make(M=1, T=-2, I=-1)
ELECTRIC_E = Dimension.make(M=1, L=1, T=-3, I=-1)
GRAV_G = Dimension.make(M=-1, L=3, T=-2)
SPEED_C = VELOCITY
PLANCK_H = Dimension.make(M=1, L=2, T=-1)
BOLTZMANN_K = Dimension.make(M=1, L=2, T=-2, Theta=-1)
COULOMB_K = Dimension.make(M=1, L=3, T=-4, I=-2)
EPSILON_0 = Dimension.make(M=-1, L=-3, T=4, I=2)
MU_0 = Dimension.make(M=1, L=1, T=-2, I=-2)

SI_DIMENSIONS: dict[str, Dimension] = {
    "dimless": DIMLESS,
    "1": DIMLESS,
    "mass": MASS,
    "length": LENGTH,
    "time": TIME,
    "current": CURRENT,
    "temp": TEMP,
    "temperature": TEMP,
    "area": AREA,
    "volume": VOLUME,
    "frequency": FREQUENCY,
    "velocity": VELOCITY,
    "acceleration": ACCELERATION,
    "force": FORCE,
    "momentum": MOMENTUM,
    "angular_momentum": ANGULAR_MOMENTUM,
    "energy": ENERGY,
    "power": POWER,
    "pressure": PRESSURE,
    "density": DENSITY,
    "spring_k": SPRING_K,
    "charge": CHARGE,
    "voltage": VOLTAGE,
    "resistance": RESISTANCE,
    "capacitance": CAPACITANCE,
    "magnetic_B": MAGNETIC_B,
    "electric_E": ELECTRIC_E,
    "grav_G": GRAV_G,
    "G": GRAV_G,
    "c": SPEED_C,
    "h": PLANCK_H,
    "k_B": BOLTZMANN_K,
    "k_e": COULOMB_K,
    "eps_0": EPSILON_0,
    "mu_0": MU_0,
}

FUNDAMENTAL_CONSTANTS: list[tuple[str, str, Dimension, float]] = [
    ("G", "Newtonian gravitational constant", GRAV_G, 6.67430e-11),
    ("c", "Speed of light in vacuum", SPEED_C, 299792458.0),
    ("h", "Planck constant", PLANCK_H, 6.62607015e-34),
    ("k_B", "Boltzmann constant", BOLTZMANN_K, 1.380649e-23),
    ("k_e", "Coulomb constant 1/(4*pi*eps_0)", COULOMB_K, 8.9875517923e9),
    ("eps_0", "Vacuum permittivity", EPSILON_0, 8.8541878128e-12),
    ("mu_0", "Vacuum permeability", MU_0, 1.25663706212e-6),
]


@dataclass(frozen=True, slots=True)
class VarSpec:
    """Typed physical variable specification."""

    name: str
    dim: Dimension = DIMLESS
    bounds: tuple[float, float] = (0.5, 5.0)
    positive: bool = True

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "dim": self.dim.to_dict(),
            "bounds": list(self.bounds),
            "positive": self.positive,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "VarSpec":
        return cls(
            name=str(d["name"]),
            dim=Dimension.parse(d.get("dim", DIMLESS)),
            bounds=(float(d["bounds"][0]), float(d["bounds"][1])) if "bounds" in d else (0.5, 5.0),
            positive=bool(d.get("positive", True)),
        )


@dataclass(frozen=True, slots=True)
class MissingConstantWitness:
    """Formal proof witness that target dimension is unreachable from input dimensions."""

    target_dim: Dimension
    input_dims: tuple[Dimension, ...]
    deficit_dim: Dimension
    suggested_constants: tuple[str, ...]
    message: str

    def to_dict(self) -> dict:
        return {
            "target_dim": self.target_dim.pretty(),
            "input_dims": [d.pretty() for d in self.input_dims],
            "deficit_dim": self.deficit_dim.pretty(),
            "suggested_constants": list(self.suggested_constants),
            "message": self.message,
        }


def rref_rational(matrix: Sequence[Sequence[Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
    """Exact Gauss-Jordan RREF over Q, returning (rref_matrix, pivot_columns)."""
    if not matrix or not matrix[0]:
        return [], []
    m = len(matrix)
    n = len(matrix[0])
    A = [[_to_frac(matrix[i][j]) for j in range(n)] for i in range(m)]
    pivots: list[int] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        piv = next((i for i in range(r, m) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = Fraction(1, 1) / A[r][c]
        A[r] = [v * inv for v in A[r]]
        for i in range(m):
            if i != r and A[i][c] != 0:
                factor = A[i][c]
                A[i] = [A[i][j] - factor * A[r][j] for j in range(n)]
        pivots.append(c)
        r += 1
    return A, pivots


def _primitive_int_vector(vec: Sequence[Fraction]) -> tuple[int, ...]:
    den_lcm = math.lcm(*(v.denominator for v in vec))
    ints = [int(v * den_lcm) for v in vec]
    g = math.gcd(*(abs(x) for x in ints))
    if g > 1:
        ints = [x // g for x in ints]
    return tuple(ints)


def _format_monomial(names: Sequence[str], exponents: Sequence[Fraction | int]) -> str:
    num = []
    den = []
    for name, exp in zip(names, exponents):
        e = _to_frac(exp)
        if e == 0:
            continue
        if e > 0:
            num.append(name if e == 1 else f"{name}^({e})" if e.denominator != 1 else f"{name}^{e}")
        else:
            ae = -e
            den.append(name if ae == 1 else f"{name}^({ae})" if ae.denominator != 1 else f"{name}^{ae}")
    top = " * ".join(num) if num else "1"
    if not den:
        return top
    bot = " * ".join(den) if len(den) == 1 else "(" + " * ".join(den) + ")"
    return f"{top} / {bot}"


@dataclass(frozen=True, slots=True)
class BuckinghamResult:
    """Result of exact Buckingham Pi dimensional analysis."""

    reachable: bool
    var_specs: tuple[VarSpec, ...]
    target_dim: Dimension
    rank: int
    particular_u: tuple[Fraction, ...]
    nullspace_basis: tuple[tuple[int, ...], ...]
    pi_names: tuple[str, ...]
    target_scale_expr: str
    witness: MissingConstantWitness | None = None

    @property
    def n_pi(self) -> int:
        return len(self.nullspace_basis)

    def scale_factor(self, X: np.ndarray) -> np.ndarray:
        """Compute prod_i x_i^{u_i} for each sample row."""
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        out = np.ones(arr.shape[0], dtype=float)
        for i, exp in enumerate(self.particular_u):
            if exp != 0:
                out = out * np.power(np.abs(arr[:, i]), float(exp))
        return out

    def transform_X(self, X: np.ndarray) -> np.ndarray:
        """Map physical X (N, m) to dimensionless Pi coordinates (N, k)."""
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        n = arr.shape[0]
        if self.n_pi == 0:
            return np.empty((n, 0), dtype=float)
        pis = []
        for vec in self.nullspace_basis:
            col = np.ones(n, dtype=float)
            for i, exp in enumerate(vec):
                if exp != 0:
                    col = col * np.power(arr[:, i], float(exp))
            pis.append(col)
        return np.column_stack(pis)

    def transform_y(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Map physical target y to dimensionless y_tilde = y / prod x_i^{u_i}."""
        y_arr = np.asarray(y, dtype=float)
        return y_arr / self.scale_factor(X)

    def invert_y(self, X: np.ndarray, y_tilde: np.ndarray) -> np.ndarray:
        return np.asarray(y_tilde, dtype=float) * self.scale_factor(X)

    def to_dict(self) -> dict:
        return {
            "reachable": self.reachable,
            "target_dim": self.target_dim.pretty(),
            "rank": self.rank,
            "n_pi": self.n_pi,
            "particular_u": [str(u) for u in self.particular_u],
            "nullspace_basis": [list(v) for v in self.nullspace_basis],
            "pi_names": list(self.pi_names),
            "target_scale_expr": self.target_scale_expr,
            "witness": self.witness.to_dict() if self.witness else None,
        }


def _find_missing_constants(
    D_cols: Sequence[Dimension], target_dim: Dimension
) -> tuple[Dimension, tuple[str, ...]]:
    """Identify the residual dimensional deficit and matching fundamental constants."""
    # Find minimal constant (or inverse) whose addition makes [D | d_const] reach target_dim
    suggestions: list[str] = []
    aug_base = [[d.exponents[r] for d in D_cols] for r in range(5)]
    for name, desc, c_dim, _val in FUNDAMENTAL_CONSTANTS:
        aug = [aug_base[r] + [c_dim.exponents[r], target_dim.exponents[r]] for r in range(5)]
        _, pivots = rref_rational(aug)
        if (len(D_cols) + 1) not in pivots:
            suggestions.append(f"{name} ({desc}, [{c_dim.pretty()}])")
    # Compute exact deficit by solving nearest basis span or direct difference if 0-input
    if not D_cols:
        deficit = target_dim
    else:
        # Take RREF of [D | target_dim] and read off the inconsistent rows
        aug = [aug_base[r] + [target_dim.exponents[r]] for r in range(5)]
        R, pivots = rref_rational(aug)
        # Reconstruct projection residual in dimension space
        # If row r has pivot at last column, target_dim cannot be matched in that component
        inconsistent_exps = []
        col_span = [Fraction(0)] * 5
        for idx, pcol in enumerate(pivots):
            if pcol < len(D_cols):
                for r in range(5):
                    col_span[r] += R[idx][len(D_cols)] * D_cols[pcol].exponents[r]
        deficit = Dimension(tuple(t - s for t, s in zip(target_dim.exponents, col_span)))  # type: ignore[arg-type]
    return deficit, tuple(suggestions)


def buckingham_pi(
    var_specs: Sequence[VarSpec], target_dim: Dimension
) -> BuckinghamResult:
    """Compute exact rational Buckingham Pi coordinates or a MissingConstantWitness."""
    specs = tuple(var_specs)
    m = len(specs)
    D_cols = [v.dim for v in specs]

    if m == 0:
        if target_dim.is_dimensionless:
            return BuckinghamResult(
                reachable=True,
                var_specs=specs,
                target_dim=target_dim,
                rank=0,
                particular_u=(),
                nullspace_basis=(),
                pi_names=(),
                target_scale_expr="1",
            )
        deficit, sugg = _find_missing_constants(D_cols, target_dim)
        msg = (
            f"Target dimension [{target_dim.pretty()}] is unreachable without input variables; "
            f"missing dimensional constant with [{deficit.pretty()}]."
        )
        return BuckinghamResult(
            reachable=False,
            var_specs=specs,
            target_dim=target_dim,
            rank=0,
            particular_u=(),
            nullspace_basis=(),
            pi_names=(),
            target_scale_expr="unreachable",
            witness=MissingConstantWitness(target_dim, (), deficit, sugg, msg),
        )

    # Augmented matrix [D | target_dim] of shape 5 x (m + 1)
    aug = [[specs[j].dim.exponents[r] for j in range(m)] + [target_dim.exponents[r]] for r in range(5)]
    R, pivots = rref_rational(aug)

    if m in pivots:
        deficit, sugg = _find_missing_constants(D_cols, target_dim)
        sugg_str = "; ".join(sugg) if sugg else f"a hidden constant of dimension [{deficit.pretty()}]"
        msg = (
            f"Dimension [{target_dim.pretty()}] cannot be constructed from variables "
            f"({', '.join(f'{v.name}: [{v.dim.pretty()}]' for v in specs)}). "
            f"Unexplained dimensional deficit [{deficit.pretty()}]; likely missing: {sugg_str}."
        )
        return BuckinghamResult(
            reachable=False,
            var_specs=specs,
            target_dim=target_dim,
            rank=len(pivots) - 1,
            particular_u=(),
            nullspace_basis=(),
            pi_names=(),
            target_scale_expr="unreachable",
            witness=MissingConstantWitness(
                target_dim=target_dim,
                input_dims=tuple(v.dim for v in specs),
                deficit_dim=deficit,
                suggested_constants=sugg,
                message=msg,
            ),
        )

    rank = len(pivots)
    u = [Fraction(0)] * m
    for row_idx, pcol in enumerate(pivots):
        u[pcol] = R[row_idx][m]

    pivot_set = set(pivots)
    free_cols = [c for c in range(m) if c not in pivot_set]
    null_basis: list[tuple[int, ...]] = []
    for fc in free_cols:
        vec = [Fraction(0)] * m
        vec[fc] = Fraction(1)
        for row_idx, pcol in enumerate(pivots):
            vec[pcol] = -R[row_idx][fc]
        ivec = _primitive_int_vector(vec)
        if ivec[fc] < 0:
            ivec = tuple(-x for x in ivec)
        null_basis.append(ivec)

    names = [v.name for v in specs]
    pi_names = tuple(_format_monomial(names, vec) for vec in null_basis)
    scale_expr = _format_monomial(names, u)

    return BuckinghamResult(
        reachable=True,
        var_specs=specs,
        target_dim=target_dim,
        rank=rank,
        particular_u=tuple(u),
        nullspace_basis=tuple(null_basis),
        pi_names=pi_names,
        target_scale_expr=scale_expr,
        witness=None,
    )
