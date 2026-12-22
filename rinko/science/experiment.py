"""Cost-aware VoI active experimentation and Tier 0-3 continual drift recalibration."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Sequence

import numpy as np
from scipy import optimize

from .physics import PhysicsDiscoveryResult, discover_pareto_symbolic
from .units import ACCELERATION, DIMLESS, ENERGY, LENGTH, MASS, SPEED_C, TIME, VELOCITY, Dimension, VarSpec


@dataclass(frozen=True, slots=True)
class CandidateTheory:
    """Competing physical or mathematical theory in the active pool."""

    name: str
    formula: str
    predict_fn: Callable[[np.ndarray], np.ndarray]
    mdl_score: float
    dl: float = 4.0


@dataclass(frozen=True, slots=True)
class ActiveExperimentResult:
    winner: str
    winner_formula: str
    stopped_early: bool
    stop_reason: str
    total_cost: float
    budget_left: float
    n_queries: int
    posterior_weights: dict[str, float]
    trajectory: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "winner": self.winner,
            "winner_formula": self.winner_formula,
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "total_cost": round(float(self.total_cost), 4),
            "budget_left": round(float(self.budget_left), 4),
            "n_queries": self.n_queries,
            "posterior_weights": {k: round(float(v), 6) for k, v in self.posterior_weights.items()},
            "trajectory": [dict(t) for t in self.trajectory],
        }


def _posterior_weights(scores: Sequence[float]) -> np.ndarray:
    arr = np.asarray(scores, dtype=float)
    m = float(np.min(arr))
    # w_k proportional to 2^{-(score_k - min_score)}
    logits = -math.log(2.0) * np.clip(arr - m, 0.0, 60.0)
    w = np.exp(logits)
    s = float(np.sum(w))
    return w / s if s > 0 else np.full(len(arr), 1.0 / len(arr))


class ActiveExperimenter:
    """Value-of-Information (VoI) active experiment designer for continuous/asymmetric-cost domains."""

    def __init__(
        self,
        bounds: Sequence[tuple[float, float]],
        cost_fn: Callable[[np.ndarray], float] | None = None,
        *,
        deploy_horizon: float = 50.0,
        noise_std: float = 0.01,
        seed: int = 727,
    ) -> None:
        self.bounds = [tuple(map(float, b)) for b in bounds]
        self.cost_fn = cost_fn or (lambda _x: 1.0)
        self.deploy_horizon = float(deploy_horizon)
        self.noise_std = float(noise_std)
        self.rng = np.random.default_rng(seed)

    def _latin_hypercube(self, n: int) -> np.ndarray:
        d = len(self.bounds)
        pts = np.empty((n, d), dtype=float)
        for j, (lo, hi) in enumerate(self.bounds):
            perm = self.rng.permutation(n)
            u = (perm + self.rng.uniform(0.0, 1.0, size=n)) / n
            pts[:, j] = lo + u * (hi - lo)
        return pts

    def select_next_point(
        self,
        candidates: Sequence[CandidateTheory],
        weights: np.ndarray,
        budget_left: float,
        *,
        n_lhs: int = 96,
    ) -> tuple[np.ndarray | None, float, float]:
        """Maximize E_w[(M_k(x) - M_bar(x))^2] / C(x) subject to C(x) <= budget_left."""
        pool = self._latin_hypercube(n_lhs)
        # Include boundary corners to aid symmetry-breaking
        lo_vec = np.array([b[0] for b in self.bounds], dtype=float)
        hi_vec = np.array([b[1] for b in self.bounds], dtype=float)
        corners = np.vstack([lo_vec, hi_vec, 0.5 * (lo_vec + hi_vec)])
        grid = np.vstack([pool, corners])

        costs = np.array([float(self.cost_fn(row)) for row in grid], dtype=float)
        feasible = costs <= budget_left + 1e-12
        if not np.any(feasible):
            return None, 0.0, 0.0
        grid = grid[feasible]
        costs = np.maximum(costs[feasible], 1e-6)

        preds = np.column_stack([c.predict_fn(grid) for c in candidates])  # (M, K)
        mean_pred = preds @ weights
        var_pred = np.sum(((preds - mean_pred[:, None]) ** 2) * weights[None, :], axis=1)
        voi_ratio = var_pred / costs
        best_idx = int(np.argmax(voi_ratio))
        x0 = grid[best_idx]

        # Local L-BFGS-B polish around top LHS candidate
        def neg_obj(x_vec: np.ndarray) -> float:
            c_val = float(self.cost_fn(x_vec))
            if c_val > budget_left + 1e-12 or c_val <= 1e-9:
                return 1e12
            p = np.array([float(c.predict_fn(x_vec[None, :])[0]) for c in candidates], dtype=float)
            m = float(np.dot(p, weights))
            v = float(np.dot((p - m) ** 2, weights))
            return -(v / c_val)

        res = optimize.minimize(
            neg_obj,
            x0,
            method="L-BFGS-B",
            bounds=self.bounds,
            options={"maxiter": 25},
        )
        x_best = res.x if res.success and float(self.cost_fn(res.x)) <= budget_left + 1e-12 else x0
        p_best = np.array([float(c.predict_fn(x_best[None, :])[0]) for c in candidates], dtype=float)
        m_best = float(np.dot(p_best, weights))
        var_best = float(np.dot((p_best - m_best) ** 2, weights))
        c_best = float(self.cost_fn(x_best))
        return x_best, var_best / max(1e-9, c_best), float(math.sqrt(max(0.0, var_best)))

    def run(
        self,
        candidates: Sequence[CandidateTheory],
        oracle: Callable[[np.ndarray], float],
        *,
        budget: float = 40.0,
        max_queries: int = 12,
    ) -> ActiveExperimentResult:
        """Iteratively select highest-VoI observations and update Bayesian/MDL posterior."""
        scores = np.array([c.mdl_score for c in candidates], dtype=float)
        weights = _posterior_weights(scores)
        budget_left = float(budget)
        total_cost = 0.0
        trajectory: list[dict[str, Any]] = []
        stopped_early = False
        stop_reason = "max_queries"
        sigma2 = max(1e-8, self.noise_std ** 2)
        min_cost = min(float(self.cost_fn(np.array([b[0] for b in self.bounds]))), 1.0)

        for step in range(max_queries):
            if float(np.max(weights)) >= 0.995:
                stopped_early = True
                stop_reason = "posterior_converged"
                break
            x_next, voi_val, delta_hat = self.select_next_point(candidates, weights, budget_left)
            if x_next is None:
                stopped_early = True
                stop_reason = "budget_exhausted"
                break
            if step > 0 and self.deploy_horizon * delta_hat <= min_cost and float(np.max(weights)) >= 0.92:
                stopped_early = True
                stop_reason = "voi_stopping_rule"
                break

            cost = float(self.cost_fn(x_next))
            y_obs = float(oracle(x_next))
            budget_left -= cost
            total_cost += cost

            # Update log-likelihood + MDL scores
            preds = np.array([float(c.predict_fn(x_next[None, :])[0]) for c in candidates], dtype=float)
            nll_inc = 0.5 * ((y_obs - preds) ** 2) / sigma2
            scores = scores + nll_inc
            weights = _posterior_weights(scores)

            winner_idx = int(np.argmax(weights))
            trajectory.append(
                {
                    "step": step + 1,
                    "x": [round(float(v), 5) for v in x_next],
                    "y_obs": round(y_obs, 6),
                    "cost": round(cost, 4),
                    "budget_left": round(budget_left, 4),
                    "voi_ratio": round(voi_val, 6),
                    "leader": candidates[winner_idx].name,
                    "leader_weight": round(float(weights[winner_idx]), 6),
                }
            )

        winner_idx = int(np.argmax(weights))
        return ActiveExperimentResult(
            winner=candidates[winner_idx].name,
            winner_formula=candidates[winner_idx].formula,
            stopped_early=stopped_early,
            stop_reason=stop_reason,
            total_cost=total_cost,
            budget_left=budget_left,
            n_queries=len(trajectory),
            posterior_weights={c.name: float(w) for c, w in zip(candidates, weights)},
            trajectory=tuple(trajectory),
        )


def compare_active_vs_uniform(
    *,
    seed: int = 727,
    noise_std: float = 0.02,
    budget: float = 60.0,
) -> dict[str, Any]:
    """Compare VoI symmetry-breaking vs uniform random sampling on Relativistic vs Newtonian KE."""
    c_light = 1.0
    mass = 0.08
    bounds = [(0.05, 0.90)]  # velocity v / c

    def newton_fn(X: np.ndarray) -> np.ndarray:
        v = X[:, 0]
        return 0.5 * mass * (v ** 2)

    def lorentz_fn(X: np.ndarray) -> np.ndarray:
        v = X[:, 0]
        return mass * (c_light ** 2) * (1.0 / np.sqrt(1.0 - (v / c_light) ** 2) - 1.0)

    # Asymmetric cost: high-speed particle experiments cost more than low-speed ones
    def cost_fn(x: np.ndarray) -> float:
        v = float(x[0])
        return 1.0 + 4.0 * (v ** 2)

    candidates = [
        CandidateTheory("Newtonian_KE", "0.5 * m * v^2", newton_fn, mdl_score=3.0, dl=3.0),
        CandidateTheory("Relativistic_KE", "m * c^2 * (gamma - 1)", lorentz_fn, mdl_score=4.2, dl=4.2),
    ]

    rng = np.random.default_rng(seed)

    def oracle(x: np.ndarray) -> float:
        y = float(lorentz_fn(x[None, :])[0])
        return y + float(rng.normal(0.0, noise_std))

    # 1. VoI Active Experimentation
    exp = ActiveExperimenter(bounds, cost_fn=cost_fn, deploy_horizon=60.0, noise_std=noise_std, seed=seed)
    active_res = exp.run(candidates, oracle, budget=budget, max_queries=15)

    # 2. Uniform Random Baseline until same confidence (weight >= 0.995) or budget
    rng_u = np.random.default_rng(seed + 1)
    scores_u = np.array([c.mdl_score for c in candidates], dtype=float)
    w_u = _posterior_weights(scores_u)
    cost_u = 0.0
    queries_u = 0
    sigma2 = max(1e-8, noise_std ** 2)
    while float(np.max(w_u)) < 0.995 and queries_u < 40 and cost_u < budget:
        x_u = np.array([rng_u.uniform(bounds[0][0], bounds[0][1])], dtype=float)
        c_val = cost_fn(x_u)
        if cost_u + c_val > budget:
            break
        y_u = float(lorentz_fn(x_u[None, :])[0]) + float(rng_u.normal(0.0, noise_std))
        cost_u += c_val
        queries_u += 1
        preds = np.array([float(c.predict_fn(x_u[None, :])[0]) for c in candidates], dtype=float)
        scores_u = scores_u + 0.5 * ((y_u - preds) ** 2) / sigma2
        w_u = _posterior_weights(scores_u)

    savings = (cost_u - active_res.total_cost) / max(1e-9, cost_u)
    return {
        "true_theory": "Relativistic_KE",
        "active": active_res.to_dict(),
        "uniform": {
            "winner": candidates[int(np.argmax(w_u))].name,
            "total_cost": round(float(cost_u), 4),
            "n_queries": queries_u,
            "winner_weight": round(float(np.max(w_u)), 6),
        },
        "budget_savings_ratio": round(float(savings), 6),
    }


# ---------------------------------------------------------------------------
# Tier 0-3 Continual Physics Monitoring & Fast Constant Recalibration
# ---------------------------------------------------------------------------

@dataclass
class LawRecord:
    name: str
    formula: str
    var_specs: tuple[VarSpec, ...]
    target_dim: Dimension
    skeleton_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]
    params: np.ndarray
    param_names: tuple[str, ...]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.skeleton_fn(np.asarray(X, dtype=float), self.params)


class ContinualPhysicist:
    """Continual physics investigator with Tier 0-3 reuse, recalibration, and rediscovery."""

    def __init__(self) -> None:
        self.book: list[LawRecord] = []

    def register(self, record: LawRecord) -> None:
        self.book.insert(0, record)

    def investigate_law(
        self,
        oracle: Callable[[np.ndarray], float],
        var_specs: Sequence[VarSpec],
        target_dim: Dimension,
        *,
        noise_std: float = 0.01,
        seed: int = 727,
    ) -> dict[str, Any]:
        specs = tuple(var_specs)
        rng = np.random.default_rng(seed)
        queries = 0
        paid_X: list[np.ndarray] = []
        paid_y: list[float] = []

        def ask(x: np.ndarray) -> float:
            nonlocal queries
            y = float(oracle(x))
            queries += 1
            paid_X.append(np.asarray(x, dtype=float))
            paid_y.append(y)
            return y

        # Tier 0: 0-query dimensional signature filter
        sig = tuple(v.dim for v in specs)
        compatible = [rec for rec in self.book if tuple(v.dim for v in rec.var_specs) == sig and rec.target_dim == target_dim]
        if not compatible:
            # Tier 3: Full discovery
            X_full = np.column_stack([rng.uniform(v.bounds[0], v.bounds[1], size=24) for v in specs])
            y_full = np.array([ask(row) for row in X_full], dtype=float)
            res = discover_pareto_symbolic(X_full, y_full, specs, target_dim, noise_std=noise_std)
            return {"mode": "rediscover", "queries": queries, "result": res.to_dict()}

        # Tier 1: 2 cheap sentinel probes
        sentinels = np.column_stack([rng.uniform(v.bounds[0], v.bounds[1], size=2) for v in specs])
        y_sent = np.array([ask(row) for row in sentinels], dtype=float)
        tol = max(0.03, 4.0 * noise_std) * max(1.0, float(np.mean(np.abs(y_sent))))

        for rec in compatible:
            pred = rec.predict(sentinels)
            if float(np.max(np.abs(pred - y_sent))) <= tol:
                return {
                    "mode": "reuse",
                    "queries": queries,
                    "law": rec.name,
                    "formula": rec.formula,
                    "params": [round(float(p), 5) for p in rec.params],
                }

        # Tier 2: Lock symbolic skeleton and recalibrate free environmental constants (<= p + 1 queries)
        for rec in compatible:
            p = len(rec.params)
            # We already have 2 sentinel points; only ask 1 validation point if p <= 2 (total <= 3 queries!)
            val_pt = np.array([rng.uniform(v.bounds[0], v.bounds[1]) for v in specs], dtype=float)
            y_val = ask(val_pt)

            X_fit = np.vstack(paid_X[: max(1, p)])
            y_fit = np.asarray(paid_y[: max(1, p)], dtype=float)

            def loss_fn(theta: np.ndarray) -> float:
                pred_f = rec.skeleton_fn(X_fit, theta)
                return float(np.mean((pred_f - y_fit) ** 2))

            opt = optimize.minimize(loss_fn, rec.params, method="Nelder-Mead", options={"maxiter": 200})
            new_params = opt.x
            val_pred = float(rec.skeleton_fn(val_pt[None, :], new_params)[0])
            val_tol = max(0.05, 5.0 * noise_std) * max(1.0, abs(y_val))
            if abs(val_pred - y_val) <= val_tol:
                updated = LawRecord(
                    name=rec.name,
                    formula=rec.formula,
                    var_specs=rec.var_specs,
                    target_dim=rec.target_dim,
                    skeleton_fn=rec.skeleton_fn,
                    params=new_params,
                    param_names=rec.param_names,
                )
                self.register(updated)
                return {
                    "mode": "recalibrate",
                    "queries": queries,
                    "law": rec.name,
                    "formula": rec.formula,
                    "old_params": [round(float(v), 5) for v in rec.params],
                    "new_params": [round(float(v), 5) for v in new_params],
                    "param_names": list(rec.param_names),
                    "validation_error": round(abs(val_pred - y_val), 6),
                }

        # Tier 3: Full rediscovery reusing already-paid points
        n_more = max(4, 24 - len(paid_X))
        X_more = np.column_stack([rng.uniform(v.bounds[0], v.bounds[1], size=n_more) for v in specs])
        y_more = np.array([ask(row) for row in X_more], dtype=float)
        X_all = np.vstack([np.vstack(paid_X[: -n_more or None]), X_more])
        y_all = np.asarray(paid_y, dtype=float)
        res = discover_pareto_symbolic(X_all, y_all, specs, target_dim, noise_std=noise_std)
        return {"mode": "rediscover", "queries": queries, "result": res.to_dict()}


def run_earth_to_mars_demo(seed: int = 727) -> dict[str, Any]:
    """Demonstrate Tier-2 3-query recalibration of s = 0.5 * g * t^2 from Earth (9.81) to Mars (3.71)."""
    specs = (VarSpec("t", TIME, (0.5, 4.0)),)
    cp = ContinualPhysicist()
    cp.register(
        LawRecord(
            name="free_fall",
            formula="0.5 * g * t^2",
            var_specs=specs,
            target_dim=LENGTH,
            skeleton_fn=lambda X, params: 0.5 * params[0] * (X[:, 0] ** 2),
            params=np.array([9.81]),
            param_names=("g",),
        )
    )
    rng = np.random.default_rng(seed)

    def mars_oracle(x: np.ndarray) -> float:
        t = float(x[0])
        return 0.5 * 3.71 * (t ** 2) + float(rng.normal(0.0, 0.005))

    return cp.investigate_law(mars_oracle, specs, LENGTH, noise_std=0.005, seed=seed)
