"""End-to-end research turns with opaque server-held programs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from rinko.cognition import ResearchDesk
from rinko.goal_model import requirements, schedule


def history(reply):
    return [
        dict(
            role="assistant",
            text=reply["answer"][:1600],
            research_id=reply["research_id"],
        )
    ]


def observations(a, b):
    return "t,U,V\n" + "\n".join(
        f"{i},{np.cos(i / 5):.12g},{np.sin(i / 5):.12g}" for i in range(a, b)
    )


class TestWorkflow(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.file = Path(directory.name) / "desk.json"
        self.desk = ResearchDesk(self.file)
        self.first = self.desk.ask(
            "这是一组无标签测量，研究每个变量的演化。\n" + observations(0, 44)
        )
        self.assertEqual("observations", self.first["kind"])
        self.history = history(self.first)

    def test_restart_replay_no_fit(self):
        restarted = ResearchDesk(self.file)
        with (
            patch("rinko.research_table.study", side_effect=AssertionError),
            patch("rinko.projection.compete", side_effect=AssertionError),
        ):
            turn = restarted.ask(
                "仅取最后两行，向后推演十三步，检查数值奇点。", self.history
            )
            ev = turn["evidence"]
            f = ev["forecast"]
            self.assertEqual(self.first["evidence"]["lineage"]["model"], f["model_id"])
            self.assertTrue(all(ev["checks"].values()))
            self.assertEqual(f["times"], list(range(44, 57)))
            np.testing.assert_allclose(
                f["initial"], [[np.cos(i / 5), np.sin(i / 5)] for i in [42, 43]]
            )
            replay = restarted.ask("步长改为0.25，向前递推6步。", history(turn))
            self.assertEqual(replay["evidence"]["forecast"]["times"][-1], 44.5)
            self.assertEqual(
                replay["evidence"]["lineage"]["parent"], turn["research_id"]
            )

    def test_revise_grade_and_reuse(self):
        r = self.desk.ask(
            "预测未来8步，建立中间变量、连续方程并对比修改前后的长期表现。",
            self.history,
        )
        e = r["evidence"]
        self.assertTrue(e["checks"]["coverage"])
        self.assertEqual(e["comparison"]["prefix_rows"], 36)
        self.assertEqual(e["alternative"]["times"], e["forecast"]["times"])
        with (
            patch("rinko.research_table.study", side_effect=AssertionError),
            patch("rinko.shared_dynamics.discover", side_effect=AssertionError),
        ):
            graded = self.desk.ask(
                "新的实测结果，检查上次预测。\n" + observations(44, 52), history(r)
            )
            self.assertEqual(graded["evidence"]["prospective_validation"]["n"], 8)
            revised = self.desk.ask("用修正模型，从末两行外推5步", history(graded))
            f = revised["evidence"]["forecast"]
            self.assertEqual(f["model_id"], e["alternative"]["model_id"])
            self.assertEqual(f["times"], [52, 53, 54, 55, 56])
            self.assertTrue(revised["evidence"]["checks"]["coverage"])
            orig = self.desk.ask("从末两行外推5步", self.history)
            self.assertEqual(orig["evidence"]["forecast"]["origin"], 43)

    def test_incomplete_goals(self):
        for prompt in ["向前推7步或9步", "向前推0步", "预测5000步"]:
            r = self.desk.ask(prompt, self.history)
            self.assertNotIn("forecast", r["evidence"])
            self.assertFalse(r["evidence"]["checks"]["request"])
        e = self.desk.ask("外推36步并比较修改前后的长期预测。", self.history)[
            "evidence"
        ]
        self.assertFalse(e["checks"]["coverage"])
        self.assertEqual(e["comparison"]["steps"], 32)
        self.assertEqual(len(e["forecast"]["rows"]), 36)

    def test_context_integrity_and_constraints(self):
        self.history[-1]["text"] = "unrelated"
        self.assertIsNone(self.desk.notebook.previous(self.history))
        self.assertNotIn(
            "forecast", schedule(requirements("不要预测，只构造连续模型。", 11))
        )
        self.assertEqual(requirements("接着往后计算4个间隔")["horizon"], 4)
        self.assertIsNone(requirements("这是一组数据，用上一轮的两条公式")["horizon"])

    def test_change_goal_and_return(self):
        r = self.desk.ask("先别推演，改成研究静态关系，解释 U", self.history)
        self.assertEqual(r["evidence"]["mode"], "regression")
        again = self.desk.ask(
            "不要重复上次的 12 步报告。把刚才的公式推进 19 步。", history(r)
        )
        self.assertEqual(again["metrics"]["predicted"], 19)
        self.assertEqual(
            again["evidence"]["forecast"]["model_id"],
            self.first["evidence"]["lineage"]["model"],
        )
        r = self.desk.ask("重新估计系数再预测7步", history(again))
        self.assertIn("refit", r["evidence"]["plan"])
        self.assertEqual(r["metrics"]["predicted"], 7)
        self.assertEqual(
            requirements("Simulate the next 13 observations from the last two points.")[
                "horizon"
            ],
            13,
        )

    def test_independent_clocks_and_pairing(self):
        r = self.desk.ask(
            "按原公式计算未来，采样间隔依次为[0.12,0.17,0.2,0.09]", self.history
        )
        ev = r["evidence"]
        np.testing.assert_allclose(
            ev["forecast"]["times"], [43.12, 43.29, 43.49, 43.58]
        )
        self.assertEqual(ev["paired"]["model_id"], ev["forecast"]["model_id"])
        self.assertEqual(
            ev["paired"]["single"]["rows"][0], ev["paired"]["free"]["rows"][0]
        )
        self.assertEqual(len(ev["paired"]["actual"]), 4)
        self.assertIn("validation", r["metrics"]["phases_ms"])
        invalid = self.desk.ask("预测7步，步长分别为[1,2,1]", self.history)
        self.assertFalse(invalid["evidence"]["checks"]["request"])
        graded = self.desk.ask("检验原式的多步误差和单步误差", self.history)
        self.assertEqual(graded["evidence"]["plan"], ["load", "paired", "check"])
        self.assertNotIn("forecast", graded["evidence"])

    def test_free_path_sees_no_new_truth(self):
        e = self.desk.ask("沿用原式向前推7步", self.history)

        def ingest(delta):
            obs = observations(44, 51).splitlines()
            obs[1] = f"44,{delta},0.17"
            result = self.desk.ask("核对后续观测\n" + "\n".join(obs), history(e))
            return result["evidence"]["prospective_validation"]["paired"]

        before, after = ingest(0), ingest(1)
        self.assertEqual(before["free"]["rows"], after["free"]["rows"])
        self.assertEqual(after["free"]["rows"], e["evidence"]["forecast"]["rows"])
        self.assertNotEqual(before["single"]["rows"][1], after["single"]["rows"][1])
        self.assertNotEqual(before["free"]["rmse"], after["free"]["rmse"])

    def test_counterexample_and_experiment(self):
        q = "调用刚才的公式外推九步，排查数值奇异性，构造中间变量与连续模型，比较新旧模型。"
        e = self.desk.ask(q, self.history)["evidence"]
        self.assertTrue(e["checks"]["coverage"])
        self.assertIn("limits", e["continuous"]["diagnostics"])
        self.assertGreaterEqual(e["stress"]["diagnostics"]["tested_variants"], 3)
        self.assertIn("experiment", e)
        self.assertIn("summary", e["experiment"])
        self.assertEqual(e["paired"]["model_id"], e["model_id"])
        self.assertGreater(len(e["stress"]["tests"]), 3)
