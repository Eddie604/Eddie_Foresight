"""Rinko v3: Neuro-symbolic physics & mathematics autonomous discovery engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .ast_dsl import Expr, eval_expr, expr_to_str
from .curiosity import CuriosityEngine, EvolutionEvaluator, ResearchQuestion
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
    parse_exact_sequence,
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
        self.curiosity = CuriosityEngine()
        self.evolution = EvolutionEvaluator()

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
        X_ood: np.ndarray | None = None,
        y_ood: np.ndarray | None = None,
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
        if res.status == "DISCOVERED" and task_name:
            # Always record to session-only ephemeral sandbox; never straight into verified_theorems
            self.library.record_ephemeral(task_name, res.sympy_expr or res.formula, r2=res.r2, mdl_score=res.mdl_score)
            if record_to_library and X_ood is not None and y_ood is not None:
                ex = parse_safe_expr(res.sympy_expr, var_specs)
                if ex is not None:
                    try:
                        self.library.admit_validated_law(
                            task_name,
                            ex,
                            X_ood=X_ood,
                            y_ood=y_ood,
                            noise_sigma=res.noise_sigma_est,
                            delta_mdl_bits=res.delta_mdl_bits,
                            target_dim=target_dim,
                        )
                        self._persist()
                    except ValueError:
                        pass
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

    def invalidate_knowledge(
        self, target: str, *, reason: str = "counterexample", witness: Any = None
    ) -> dict[str, int]:
        res = self.library.invalidate_knowledge(target, reason=reason, witness=witness)
        self._persist()
        return res

    def propose_questions(self) -> list[dict[str, Any]]:
        return [q.to_dict() for q in self.curiosity.propose_agenda(self.library)]

    def evaluate_evolution(self, *, seed: int = 727) -> dict[str, Any]:
        return self.evolution.run_longitudinal_evaluation(seed=seed)

    def dump(self) -> str:
        return self.library.dump()

    def restore(self, text: str) -> None:
        self.library = ScienceLibrary.restore(text)
        self._persist()


__all__ = [
    "ScienceEngine",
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
    "CuriosityEngine",
    "EvolutionEvaluator",
    "ResearchQuestion",
]
