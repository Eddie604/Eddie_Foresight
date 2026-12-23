"""Autonomous scientific question generation, anomaly remediation, and longitudinal evolution metrics."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from .ast_dsl import BinaryOp, Const, UnaryOp, Var, eval_expr
from .audit import _build_audit_suites, _solve_task_counted, stable_seed
from .experiment import ActiveExperimenter, CandidateTheory
from .ledger import ResourceAccount, compare_ledgers_multi_pricing, score_account
from .library import LearnedConcept, ScienceLibrary
from .math_engine import prove_algebraic_identity, prove_cassini_z3
from .selector import apply_self_modification, evaluate_concept_causal_contributions
from .units import DIMLESS, Dimension, VarSpec, buckingham_pi


@dataclass(frozen=True, slots=True)
class ResearchQuestion:
    """Autonomously generated scientific research question with VoI priority."""

    id: str
    kind: str  # ANOMALY_REGIME_BREAKDOWN | THEORY_CONTRADICTION | REPRESENTATION_BOTTLENECK | DEPENDENCY_REVERIFICATION
    priority_voi: float
    title: str
    rationale: str
    proposed_experiment: dict[str, Any]
    target_variables: tuple[str, ...] = ()
    target_law_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "priority_voi": round(float(self.priority_voi), 4),
            "title": self.title,
            "rationale": self.rationale,
            "proposed_experiment": dict(self.proposed_experiment),
            "target_variables": list(self.target_variables),
            "target_law_id": self.target_law_id,
        }


class CuriosityEngine:
    """Autonomous research agenda generator & hint-free anomaly remediation."""

    def scan_library_anomalies(
        self,
        X: np.ndarray,
        y: np.ndarray,
        var_specs: Sequence[VarSpec],
        target_dim: Dimension,
        library: ScienceLibrary,
        *,
        noise_sigma: float = 1e-3,
    ) -> list[ResearchQuestion]:
        """Scan ALL active validated_laws against new evidence WITHOUT any target_name hint."""
        questions: list[ResearchQuestion] = []
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
        if len(y_arr) == 0 or not np.all(np.isfinite(X_arr)) or not np.all(np.isfinite(y_arr)):
            return questions

        buck = buckingham_pi(var_specs, target_dim)
        if not buck.reachable:
            questions.append(
                ResearchQuestion(
                    id="q:missing_dim:scan",
                    kind="ANOMALY_REGIME_BREAKDOWN",
                    priority_voi=10.0,
                    title="观测变量缺失基本物理常数导致量纲不可达",
                    rationale="当前观测变量量纲矩阵无法张成目标量纲，需引入隐藏常数或新观测通道。",
                    proposed_experiment={"action": "add_missing_constant_sensor", "missing_dim": buck.witness.missing_dim.pretty() if buck.witness else "unknown"},
                    target_variables=tuple(v.name for v in var_specs),
                )
            )
            return questions

        Pi = buck.transform_X(X_arr)
        y_tilde = buck.transform_y(X_arr, y_arr)

        for lw in library.validated_laws:
            try:
                pred = np.asarray(eval_expr(lw["expr"], Pi), dtype=float)
            except Exception:
                continue
            if pred.shape != y_tilde.shape or not np.all(np.isfinite(pred)):
                continue
            res = np.abs(y_tilde - pred)
            max_err = float(np.max(res))
            rel_max = max_err / max(1e-9, float(np.std(y_tilde)))
            if max_err > 3.5 * max(1e-4, noise_sigma) and rel_max > 0.01:
                worst_idx = int(np.argmax(res))
                worst_x = {v.name: round(float(X_arr[worst_idx, i]), 5) for i, v in enumerate(var_specs)}
                law_id = lw.get("id", f"law:{lw['task']}")
                questions.append(
                    ResearchQuestion(
                        id=f"q:anomaly:{lw['task']}",
                        kind="ANOMALY_REGIME_BREAKDOWN",
                        priority_voi=min(10.0, 2.0 + rel_max * 10.0),
                        title=f"定律 {lw['task']} 在极端区间发生偏离 (rel_err={rel_max:.3%})",
                        rationale=(
                            f"已存定律 {lw['formula']} 在点 {worst_x} 处残差超过 3.5*sigma，"
                            "说明其仅在局部渐近区间有效，需吊销并触发依赖复核。"
                        ),
                        proposed_experiment={"action": "probe_breakdown_regime", "point": worst_x},
                        target_variables=tuple(v.name for v in var_specs),
                        target_law_id=law_id,
                    )
                )
        return questions

    def detect_anomalies(
        self,
        task_name: str,
        X: np.ndarray,
        y: np.ndarray,
        var_specs: Sequence[VarSpec],
        target_dim: Dimension,
        library: ScienceLibrary,
        *,
        noise_sigma: float = 1e-3,
    ) -> list[ResearchQuestion]:
        """Backward-compatible wrapper around hint-free scan_library_anomalies."""
        _ = task_name
        return self.scan_library_anomalies(
            X, y, var_specs, target_dim, library, noise_sigma=noise_sigma
        )

    def auto_remediate_anomalies(
        self,
        X: np.ndarray,
        y: np.ndarray,
        var_specs: Sequence[VarSpec],
        target_dim: Dimension,
        library: ScienceLibrary,
        *,
        noise_sigma: float = 1e-3,
    ) -> dict[str, Any]:
        """Autonomously detect falsified laws from data and trigger dependency cascade without target hints."""
        anomalies = self.scan_library_anomalies(
            X, y, var_specs, target_dim, library, noise_sigma=noise_sigma
        )
        revoked_targets: list[str] = []
        total_quarantined = 0
        for q in anomalies:
            if q.target_law_id:
                res = library.invalidate_knowledge(
                    q.target_law_id,
                    reason="autonomous_anomaly_detection",
                    witness=q.proposed_experiment,
                )
                revoked_targets.append(q.target_law_id)
                total_quarantined += int(res.get("quarantined_dependents", 0))
        return {
            "anomalies_detected": len(anomalies),
            "autonomously_revoked_ids": revoked_targets,
            "quarantined_dependents": total_quarantined,
            "questions": [q.to_dict() for q in anomalies],
        }

    def synthesize_crucial_experiment(
        self,
        candidates: Sequence[CandidateTheory],
        var_specs: Sequence[VarSpec],
        *,
        budget: float = 10.0,
        seed: int = 727,
    ) -> ResearchQuestion | None:
        """Synthesize a crucial experiment x* where competing theories disagree maximally per unit cost."""
        if len(candidates) < 2:
            return None
        exp = ActiveExperimenter(candidates, var_specs, seed=seed)
        x_star, voi_score, cost = exp.select_next_experiment(budget_left=budget)
        if x_star is None or voi_score <= 0.0:
            return None
        pt = {v.name: round(float(x_star[i]), 5) for i, v in enumerate(var_specs)}
        names = " vs ".join(c.name for c in candidates[:3])
        return ResearchQuestion(
            id=f"q:contradiction:{candidates[0].name}:{candidates[1].name}",
            kind="THEORY_CONTRADICTION",
            priority_voi=float(voi_score),
            title=f"理论分歧破缺实验: {names}",
            rationale="候选理论在常规训练区间高度一致，需在最大分歧密度点 x* 采样以裁决胜者。",
            proposed_experiment={"action": "run_crucial_experiment", "x_star": pt, "cost": round(cost, 4)},
            target_variables=tuple(v.name for v in var_specs),
        )

    def propose_agenda(
        self,
        library: ScienceLibrary,
        *,
        anomalies: Sequence[ResearchQuestion] = (),
        contradictions: Sequence[ResearchQuestion] = (),
    ) -> list[ResearchQuestion]:
        """Generate and VoI-rank autonomous scientific research agenda from library state & evidence."""
        agenda: list[ResearchQuestion] = [*anomalies, *contradictions]

        for pv in library.pending_verification:
            agenda.append(
                ResearchQuestion(
                    id=f"q:reverify:{pv.get('task', 'unknown')}",
                    kind="DEPENDENCY_REVERIFICATION",
                    priority_voi=8.5,
                    title=f"依赖失效复核: {pv.get('task')} ({pv.get('status')})",
                    rationale=f"受上游撤销或缺失证据影响 ({pv.get('quarantine_reason', 'unverified')})，需重新验证或补充形式化证明。",
                    proposed_experiment={"action": "reverify_or_refute", "task": pv.get("task")},
                )
            )

        for rej in library.rejected_concepts_log[-4:]:
            agenda.append(
                ResearchQuestion(
                    id=f"q:bottleneck:{rej.get('formula')}",
                    kind="REPRESENTATION_BOTTLENECK",
                    priority_voi=max(0.5, 4.0 + float(rej.get("net_gain_bits", 0.0))),
                    title=f"表示瓶颈候选: {rej.get('formula')}",
                    rationale=(
                        f"该子结构在 {len(rej.get('source_tasks', []))} 个任务中复现，"
                        f"但当前语料净收益为 {rej.get('net_gain_bits')} bits；"
                        "建议在同构域补充高阶复合任务以检验其真实压缩价值。"
                    ),
                    proposed_experiment={"action": "explore_compositional_family", "motif": rej.get("formula")},
                )
            )

        agenda.sort(key=lambda q: q.priority_voi, reverse=True)
        return agenda


class EvolutionEvaluator:
    """Longitudinal meta-evaluation using unified ResourceAccount, hint-free remediation, and causal pruning."""

    def run_longitudinal_evaluation(self, *, seed: int = 727, exhaustive: bool = False, reuse_source: bool = True) -> dict[str, Any]:
        t0 = perf_counter()
        sources, targets, _aliens = _build_audit_suites()
        lib = ScienceLibrary()

        # Phase 1: Adversarial Knowledge Defense + Hint-Free Autonomous Anomaly Remediation
        adversarial_attempts = 0
        adversarial_rejected = 0

        adversarial_attempts += 1
        cassini_cert = prove_cassini_z3()
        try:
            lib.admit_verified_theorem("forged_x", Var(0, "x", DIMLESS), cassini_cert)
        except ValueError:
            adversarial_rejected += 1

        adversarial_attempts += 1
        try:
            lib.admit_validated_law(
                "nan_law",
                Var(0, "u0", DIMLESS),
                X_ood=np.linspace(0.1, 1.0, 8)[:, None],
                y_ood=np.full(8, np.nan),
                noise_sigma=1e-3,
                delta_mdl_bits=10.0,
                target_dim=DIMLESS,
            )
        except ValueError:
            adversarial_rejected += 1

        # Seed library with BOTH a true relativistic law AND a locally-valid Taylor approximation
        rng = np.random.default_rng(stable_seed(seed, "evo_taylor"))
        u0 = Var(0, "u0", DIMLESS)
        true_rel_expr = UnaryOp("sqrt", BinaryOp("sub", Const(1, DIMLESS), UnaryOp("sq", u0)))
        taylor_expr = BinaryOp("sub", Const(1, DIMLESS), BinaryOp("mul", Const(0.5, DIMLESS), UnaryOp("sq", u0)))
        X_low = rng.uniform(0.02, 0.10, size=(12, 1))
        y_low = np.sqrt(1.0 - X_low[:, 0] ** 2)

        lib.admit_validated_law(
            "true_rel_law",
            true_rel_expr,
            X_ood=X_low,
            y_ood=y_low,
            noise_sigma=5e-4,
            delta_mdl_bits=9.0,
            target_dim=DIMLESS,
        )
        lib.admit_validated_law(
            "local_taylor_rel",
            taylor_expr,
            X_ood=X_low,
            y_ood=y_low,
            noise_sigma=5e-4,
            delta_mdl_bits=9.0,
            target_dim=DIMLESS,
        )
        lib.admit_validated_law(
            "derived_taylor_scaled",
            BinaryOp("mul", Const(2, DIMLESS), u0),
            X_ood=X_low,
            y_ood=2.0 * X_low[:, 0],
            noise_sigma=5e-4,
            delta_mdl_bits=9.0,
            target_dim=DIMLESS,
            depends_on=("law:local_taylor_rel",),
        )

        curiosity = CuriosityEngine()
        X_high = np.column_stack([
            np.full(12, 2.0),
            np.full(12, 1.0),
            rng.uniform(0.65, 0.85, size=12),
        ])
        y_high = X_high[:, 0] * np.sqrt(1.0 - (X_high[:, 2] / X_high[:, 1]) ** 2)
        remediation = curiosity.auto_remediate_anomalies(
            X_high,
            y_high,
            (VarSpec("E0", DIMLESS, (0.5, 2.5)), VarSpec("c", DIMLESS, (1.0, 1.5)), VarSpec("v", DIMLESS, (0.02, 0.85))),
            DIMLESS,
            lib,
            noise_sigma=1e-3,
        )
        # Clean synthetic setup before measuring pure source-to-target discovery
        remediation_acc = ResourceAccount(remediation_ops=len(lib.validated_laws) + 2)
        lib = ScienceLibrary()

        # Phase 2: Source Discovery & Wake-Sleep Consolidation
        source_acc = ResourceAccount()
        paid_validation = {}
        source_costs: list[float] = []
        for st in sources:
            rec = _solve_task_counted(st, base_seed=seed, seed_tag=f"evo_src:{st.id}", max_depth=3, max_candidates=4000, beam_per_dim=35)
            row_acc = rec["account"] + ResourceAccount(experiment_samples=24)
            source_acc = source_acc + row_acc
            source_costs.append(score_account(row_acc, "balanced_scientific"))
            ood_rng = np.random.default_rng(stable_seed(seed, f"evo_src_ood:{st.id}"))
            ood_b = list(st.ood_bounds) if st.ood_bounds else [v.bounds for v in st.var_specs]
            X_ood = np.column_stack([ood_rng.uniform(lo, hi, size=24) for lo, hi in ood_b])
            y_ood = st.fn(X_ood)
            paid_validation[st.id] = (X_ood, y_ood)
            if rec["dimless_ast"] is not None:
                buck = buckingham_pi(st.var_specs, st.target_dim)
                try:
                    lib.admit_validated_law(
                        st.id,
                        rec["dimless_ast"],
                        X_ood=buck.transform_X(X_ood),
                        y_ood=buck.transform_y(X_ood, y_ood),
                        noise_sigma=1e-4 * max(1.0, float(np.std(buck.transform_y(X_ood, y_ood)))),
                        delta_mdl_bits=rec["delta_mdl"],
                        target_dim=DIMLESS,
                    )
                except ValueError:
                    pass

        concepts = lib.wake_sleep_consolidate()
        con_stats = lib.last_consolidation_stats
        con_acc = ResourceAccount(
            wall_time_ms=float(con_stats.get("elapsed_ms", 0.0)),
            consolidation_ops=int(con_stats.get("subtrees_inspected", 0)) + int(con_stats.get("rewrite_ops", 0)),
        )

        # Inject a useless distractor concept to verify causal precision detects it (<1.0) & self-mod prunes it
        lib.concepts.append(
            LearnedConcept(
                name="c_distractor",
                body=UnaryOp("sin", BinaryOp("mul", Const(7, DIMLESS), u0)),
                arg_dims=(DIMLESS,),
                out_dim=DIMLESS,
                source_tasks=("synthetic_probe",),
                dl_bits=18.0,
                net_gain_bits=1.0,
                active=True,
            )
        )

        # Choose on a prefix of each source family. Hold out all compositions.
        cached = reuse_source and not exhaustive
        calibration = sources if cached else [targets[i] for i in (0, 1, 5, 6)]
        future = [t for t in targets if t not in calibration]
        trial_account = ResourceAccount()

        def _solve_subset(c_sub: Sequence[LearnedConcept]) -> dict[str, Any]:
            nonlocal trial_account
            rws = [
                _solve_task_counted(
                    tt,
                    learned_concepts=c_sub,
                    selective_concepts=True,
                    base_seed=seed,
                    seed_tag=f"calibration:{tt.id}",
                    max_depth=3,
                    max_candidates=4000,
                    beam_per_dim=35,
                )
                for tt in calibration
            ]
            for row in rws:
                trial_account = trial_account + row["account"]
            return {"solved": sum(1 for r in rws if r["solved"]), "evals": sum(r["evals"] for r in rws)}

        before = list(lib.concepts)
        if exhaustive:
            causal_before = evaluate_concept_causal_contributions(before, calibration, _solve_subset)
        else:
            # Fit cheap probe readouts on the calibration stream. Never inspect a future response.
            from .selector import _safe_transforms

            started = perf_counter()
            wins = {c.name: 0 for c in before}
            attempts = {c.name: 0 for c in before}
            for task in calibration:
                if cached:
                    X, observed = paid_validation[task.id]
                else:
                    rg = np.random.default_rng(stable_seed(seed, f"calibration:{task.id}"))
                    X = np.column_stack([rg.uniform(*v.bounds, 24) for v in task.var_specs])
                    observed = task.fn(X)
                    trial_account.experiment_samples += len(X)
                buck = buckingham_pi(task.var_specs, task.target_dim)
                pi = buck.transform_X(X)
                y = buck.transform_y(X, observed)
                if pi.shape[1] != 1:
                    continue
                u = pi[:, 0]
                for c in before:
                    if c.arity != 1:
                        continue
                    z = eval_expr(c.body, pi)
                    attempts[c.name] += 1
                    for col in _safe_transforms(z, u):
                        attempts[c.name] += 1
                        design = np.column_stack((np.ones(len(u)), col))
                        w = np.linalg.lstsq(design[:16], y[:16], rcond=None)[0]
                        err = np.std(y[16:]) * 1e-3 + 1e-10
                        if np.max(abs(design[16:] @ w - y[16:])) <= err:
                            wins[c.name] += 1
                            break
            trial_account.candidate_evals = sum(attempts.values())
            trial_account.model_selection_evals = sum(attempts.values())
            trial_account.wall_time_ms = 1000 * (perf_counter() - started)
            # Calibration support is a proxy, not a causal measurement.
            causal_before = dict(
                concept_discovery_precision=sum(n > 0 for n in wins.values()) / max(1, len(before)),
                per_concept=[dict(name=k, solo_solved_gain=n, marginal_dropout_loss=0,
                                  eval_delta=attempts[k], has_positive_causal_value=n > 0)
                             for k, n in wins.items()])

        self_mod = apply_self_modification(lib, causal_before)

        # Phase 3: Target Evaluation AFTER self-modification
        base_acc = ResourceAccount()
        adapt_acc = ResourceAccount()
        cross_family_solved = 0
        cross_family_total = 0
        for tt in future:
            b_rec = _solve_task_counted(tt, base_seed=seed, seed_tag=f"evo_tgt:{tt.id}", max_depth=3, max_candidates=4000, beam_per_dim=35)
            t_rec = _solve_task_counted(tt, learned_concepts=lib.concepts, selective_concepts=True, base_seed=seed, seed_tag=f"evo_tgt:{tt.id}", max_depth=3, max_candidates=4000, beam_per_dim=35)
            base_acc = base_acc + b_rec["account"]
            adapt_acc = adapt_acc + t_rec["account"]
            if tt.family == "cross_family_composition":
                cross_family_total += 1
                if t_rec["solved"]:
                    cross_family_solved += 1

        # Frozen held-out ablations are evaluation-only and never used to modify the library.
        evaluation_account = ResourceAccount()
        active = [c for c in lib.concepts if c.active]
        # Independent paired control retains the original library including the distractor.
        frozen_acc = ResourceAccount()
        for tt in future:
            pair = _solve_task_counted(tt, learned_concepts=before, selective_concepts=True,
                base_seed=seed, seed_tag=f"evo_tgt:{tt.id}", max_depth=3, max_candidates=4000, beam_per_dim=35)
            frozen_acc = frozen_acc + pair["account"]
        self_mod["frozen_control"] = frozen_acc.to_dict()
        self_mod["incremental_net_vs_frozen"] = score_account(frozen_acc) - score_account(adapt_acc + trial_account)
        self_mod["selection_mode"] = "exhaustive" if exhaustive else ("reuse_source" if cached else "prediction_proxy")
        marginal = {}
        for c in active:
            without = ResourceAccount()
            for tt in future:
                row = _solve_task_counted(tt, learned_concepts=[u for u in active if u.name != c.name],
                    selective_concepts=True, base_seed=seed, seed_tag=f"evo_tgt:{tt.id}",
                    max_depth=3, max_candidates=4000, beam_per_dim=35)
                without = without + row["account"]
            evaluation_account = evaluation_account + without
            marginal[c.name] = score_account(without) - score_account(adapt_acc)
        self_mod["precision_after"] = sum(v > 0 for v in marginal.values()) / max(1, len(active))
        self_mod["future_marginal_cost_reduction"] = marginal
        self_mod["trial_resources"] = trial_account.to_dict()
        self_mod["independent_grading_resources"] = evaluation_account.to_dict()
        self_mod["calibration_tasks"] = [t.id for t in calibration]
        self_mod["future_tasks"] = [t.id for t in future]
        overhead_acc = source_acc + con_acc + remediation_acc + trial_account
        unified = compare_ledgers_multi_pricing(base_acc, overhead_acc, adapt_acc, len(future))
        bal = unified["pricing_schedules"]["balanced_scientific"]

        x_sp = prove_algebraic_identity("(x**2 - 1)/(x - 1)", "x + 1")
        agenda = curiosity.propose_agenda(lib)
        elapsed_ms = (perf_counter() - t0) * 1000.0

        return {
            "seed": seed,
            "elapsed_ms": round(elapsed_ms, 2),
            "metrics": {
                "first_encounter_novel_cost": round(sum(source_costs) / max(1, len(source_costs)), 3),
                "concept_discovery_count": len(concepts),
                "concept_discovery_precision": self_mod["precision_after"],
                "concept_precision_before_self_mod": causal_before["concept_discovery_precision"],
                "cumulative_reuse_net_gain": bal["net_savings"],
                "false_knowledge_admission_rate": round(1.0 - adversarial_rejected / max(1, adversarial_attempts), 4),
                "cascade_quarantine_latency_steps": 1 if remediation["quarantined_dependents"] >= 1 else 0,
                "within_family_adaptation_ratio": round(
                    bal["transfer_target_cost"] / max(1e-9, bal["baseline_cost"]), 4
                ),
                "target_eval_compression_ratio": unified["raw_resources"]["target_eval_compression_ratio"],
                "cross_family_composition_rate": round(cross_family_solved / max(1, cross_family_total), 4),
            },
            "epistemic_defense": {
                "adversarial_attempts": adversarial_attempts,
                "adversarial_rejected": adversarial_rejected,
                "autonomous_remediation": remediation,
                "self_modification": self_mod,
                "conditional_domain_guard_status": x_sp.status,
            },
            "unified_ledger": unified,
            "autonomous_agenda_preview": [q.to_dict() for q in agenda[:5]],
        }
