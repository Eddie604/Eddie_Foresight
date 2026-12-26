from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np

from rinko import kernel, shared_dynamics
from rinko.cognition import ResearchDesk


def history(r):
    return [
        dict(role="assistant", text=r["answer"][:1600], research_id=r["research_id"])
    ]


class KernelTests(TestCase):
    def test_feedback_pauses_failed_generator(self):
        with TemporaryDirectory() as temp:
            db = Path(temp) / "memory.json"
            desk = ResearchDesk(db)
            data = Path("studies/public_observations/wake.csv").read_text("utf-8-sig")
            first = desk.ask(data)
            next_ = desk.ask("请预测未来12步。", history(first))
            e = next_["evidence"]
            h = e["horizon"]
            self.assertNotEqual(h["selected"], "original")
            self.assertEqual(e["forecast"]["model_id"], e["lineage"]["model"])
            self.assertIn("experiment", h)
            baseline = e["original_forecast"]
            # Force a counterexample with a known winner, not a physical measurement.
            observations = "核对后续观测\nt,A,B\n" + "\n".join(
                f"{t},{a},{b}" for t, (a, b) in zip(baseline["times"], baseline["rows"])
            )
            graded = ResearchDesk(db).ask(observations, history(next_))
            revision = graded["evidence"]["prospective_validation"]["revision"]
            self.assertTrue(revision["lost"])
            self.assertEqual(revision["target"], baseline["model_id"])
            restarted = ResearchDesk(db)
            self.assertTrue(restarted.bank["method_outcomes"][-1]["lost"])
            more = restarted.ask("预测未来12步。", history(graded))
            checked = more["evidence"]["horizon"]
            self.assertNotEqual(checked["selected"], h["selected"])
            if (
                h["selected"] in checked["trials"]
                and "card" in checked["trials"][h["selected"]]
            ):
                self.assertEqual(checked["rollback"]["method"], h["selected"])

    def test_units_and_immutable_replay(self):
        desk = ResearchDesk()
        first = desk.ask(
            "t[s],speed[m/s]\n" + "\n".join(f"{i},{np.sin(i / 5)}" for i in range(48))
        )
        evidence = first["evidence"]["research"]
        self.assertEqual(evidence["units"], {"t[s]": "s", "speed[m/s]": "m/s"})
        _, state, _ = desk.notebook.previous(history(first))
        self.assertEqual(kernel.resolve(state), state["programs"])
        state["programs"].clear()
        with self.assertRaises(ValueError):
            kernel.resolve(state)

    def test_field_identity_is_not_an_audit_runtime(self):
        t = np.arange(70) * 0.1
        f = shared_dynamics.discover(t, np.sin(t)[:, None], ["d"])
        original = kernel.identity(f)
        f["audit"]["milliseconds"] += 19
        self.assertEqual(original, kernel.identity(f))
        f["time_unit"] *= 2
        self.assertNotEqual(original, kernel.identity(f))

    def test_history_and_budget_have_causal_effects(self):
        def contest(history):
            a = kernel.ticket("A", [1.0], 1, "all")
            b = kernel.ticket("B", [1.001], 1, "all")
            return kernel.decide([a, b], history=history)["selected"]

        self.assertEqual(contest([]), "A")
        self.assertEqual(contest([dict(method="A", lost=True)]), "B")
        self.assertEqual(kernel.plan(300, 1, [0], True)["budget"], 0)
        self.assertLess(
            kernel.plan(300, 1, [1], True, [dict(method="residual", lost=True)])[
                "budget"
            ],
            kernel.plan(300, 1, [1], True)["budget"],
        )

    def test_static_frozen_values_and_recipe(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "db.json"
            for i in range(2):
                x = np.linspace(-1, 1, 70)
                y = (2 + i) * x * x - 0.4 * x + 0.1
                first = ResearchDesk(path).ask(
                    "静态分析\nU,V\n" + "\n".join(f"{a},{b}" for a, b in zip(x, y))
                )
                fit = first["evidence"]["static_model"]
                self.assertEqual(fit["method"], "residual")
                if i:
                    self.assertEqual(fit["basis_model"]["prior_status"], "offered")
                test = x[fit["fit_rows"] :]
                prompt = "预测 U 分别为" + "、".join(map(str, test)) + " 时的 V 值"
                q = ResearchDesk(path).ask(prompt, history(first))["evidence"]
                self.assertEqual(q["lineage"]["model"], fit["model_id"])
                pred = np.array([r["y"] for r in q["static_query"]["rows"]])
                self.assertAlmostEqual(
                    np.sqrt(np.mean((pred - y[-len(test) :]) ** 2)), fit["holdout_rmse"]
                )
