"""Rinko v3: Neuro-symbolic physics & mathematics autonomous discovery engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .ast_dsl import Expr, eval_expr, expr_to_str
from .experiment import (
    ActiveExperimenter,
    CandidateTheory,
    ContinualPhysicist,
    LawRecord,
    compare_active_vs_uniform,
    run_earth_to_mars_demo,
)
from .library import ScienceLibrary, run_blind_transfer_study
from .math_engine import (
    MATH_PRESETS,
    Certificate,
    conjecture_polynomial_closed_form,
    conjecture_recurrence,
    discover_and_prove_sequence,
    lll_integer_relation,
    prove_algebraic_identity,
    prove_cassini_z3,
    prove_or_refute_universal,
    prove_power_sum,
    run_math_preset,
)
from .physics import (
    FEYNMAN_BENCHMARKS,
    FEYNMAN_MAP,
    PhysicsDiscoveryResult,
    discover_conservation_laws,
    discover_ode_weak_sindy,
    discover_pareto_symbolic,
    discover_power_law,
    run_missing_constant_demo,
    run_pendulum_ode_demo,
    sample_benchmark_data,
)
from .proposer import EnumerativeProposer, OllamaProposer, parse_safe_expr
from .units import DIMLESS, Dimension, VarSpec, buckingham_pi


class ScienceEngine:
    """Unified v3 facade for noisy physics discovery, formal math proving, and MDL library learning."""

    def __init__(self, library_path: str | Path | None = None) -> None:
        self.library_path = Path(library_path) if library_path else None
        self.library = (
            ScienceLibrary.load(self.library_path)
            if self.library_path and self.library_path.is_file()
            else ScienceLibrary()
        )
        self.continual = ContinualPhysicist()
        self.proposer = EnumerativeProposer()

    def _persist(self) -> None:
        if self.library_path is not None:
            self.library.save(self.library_path)

    def theorize(
        self,
        X: np.ndarray,
        y: np.ndarray,
        var_specs: Sequence[VarSpec],
        target_dim: Dimension,
        *,
        noise_std: float | None = None,
        task_name: str | None = None,
        record_to_library: bool = False,
    ) -> PhysicsDiscoveryResult:
        """Discover a physical law with Buckingham Pi reduction and Pareto-MDL selection."""
        res = discover_pareto_symbolic(
            X,
            y,
            var_specs,
            target_dim,
            noise_std=noise_std,
            concepts=self.library.as_calls(),
        )
        if record_to_library and res.status == "DISCOVERED" and task_name:
            # Parse discovered formula if clean AST is available
            ex = parse_safe_expr(res.sympy_expr, var_specs)
            if ex is not None:
                self.library.record_theorem(task_name, ex)
                self._persist()
        return res

    def prove(self, target: Any, **kwargs: Any) -> dict[str, Any]:
        """Run conjecture-counterexample-proof loop on a preset id, sequence, or power sum."""
        if isinstance(target, str):
            return run_math_preset(target)
        if isinstance(target, int):
            return prove_power_sum(target)
        if isinstance(target, (list, tuple)):
            return discover_and_prove_sequence(target, **kwargs)
        raise TypeError(f"Unsupported prove target: {type(target).__name__}")

    def monitor_law(
        self,
        oracle: Callable[[np.ndarray], float],
        var_specs: Sequence[VarSpec],
        target_dim: Dimension,
        *,
        noise_std: float = 0.01,
        seed: int = 727,
    ) -> dict[str, Any]:
        return self.continual.investigate_law(
            oracle, var_specs, target_dim, noise_std=noise_std, seed=seed
        )

    def consolidate_library(self) -> list[dict[str, Any]]:
        admitted = self.library.wake_sleep_consolidate()
        self._persist()
        return [c.to_dict() for c in admitted]

    def dump(self) -> str:
        return self.library.dump()

    def restore(self, text: str) -> None:
        self.library = ScienceLibrary.restore(text)
        self._persist()


def attach_science(rinko_cls: type) -> None:
    """Attach v3 science properties/methods onto Rinko without altering core.py."""
    if hasattr(rinko_cls, "theorize"):
        return

    @property
    def science(self) -> ScienceEngine:
        if not hasattr(self, "_science"):
            self._science = ScienceEngine()
        return self._science

    def theorize(self, X, y, var_specs, target_dim, **options):
        return self.science.theorize(X, y, var_specs, target_dim, **options)

    def prove(self, target, **options):
        return self.science.prove(target, **options)

    def monitor_law(self, oracle, var_specs, target_dim, **options):
        return self.science.monitor_law(oracle, var_specs, target_dim, **options)

    def dump_science(self) -> str:
        return self.science.dump()

    def restore_science(self, text: str) -> None:
        self.science.restore(text)

    rinko_cls.science = science
    rinko_cls.theorize = theorize
    rinko_cls.prove = prove
    rinko_cls.monitor_law = monitor_law
    rinko_cls.dump_science = dump_science
    rinko_cls.restore_science = restore_science


__all__ = [
    "ScienceEngine",
    "attach_science",
    "Dimension",
    "VarSpec",
    "DIMLESS",
    "buckingham_pi",
    "ScienceLibrary",
    "ActiveExperimenter",
    "CandidateTheory",
    "ContinualPhysicist",
    "LawRecord",
    "Certificate",
    "PhysicsDiscoveryResult",
    "FEYNMAN_BENCHMARKS",
    "FEYNMAN_MAP",
    "MATH_PRESETS",
    "discover_power_law",
    "discover_pareto_symbolic",
    "discover_ode_weak_sindy",
    "discover_conservation_laws",
    "compare_active_vs_uniform",
    "run_blind_transfer_study",
    "run_earth_to_mars_demo",
    "run_missing_constant_demo",
    "run_pendulum_ode_demo",
    "sample_benchmark_data",
    "EnumerativeProposer",
    "OllamaProposer",
]
