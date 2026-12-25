"""Application-level static query contracts with held-out response coordinates."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from rinko import static_query as sq
from rinko.cognition import ResearchDesk


def data(x="radius", y="height", linear=False):
    xs = np.linspace(0.4, 3.8, 32)
    ys = 1.3 * xs + 2 if linear else 1.21 * xs**-0.31
    return f"静态分析并预测 {y}\n{x},{y}\n" + "\n".join(
        f"{a:.12g},{b:.12g}" for a, b in zip(xs, ys)
    )


def history(result):
    return [
        dict(
            role="assistant",
            text=result["answer"][:1600],
            research_id=result["research_id"],
        )
    ]


class QueryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "desk.json"
        self.desk = ResearchDesk(self.path)

    def test_frozen_after_restart_repeats_and_domain(self):
        first = self.desk.ask(data())
        frozen = first["evidence"]["static_model"]
        self.assertEqual(frozen["method"], "log/log")
        with (
            patch("rinko.research_table.study", side_effect=AssertionError),
            patch.object(sq, "choose", side_effect=AssertionError),
        ):
            turn = ResearchDesk(self.path).ask(
                "预测 radius 分别为2.4、0、1、-3、2.4、4.1 时的height值", history(first)
            )
            q = turn["evidence"]["static_query"]
            self.assertEqual(q["model_id"], frozen["model_id"])
            self.assertEqual(
                first["evidence"]["lineage"]["dataset"],
                turn["evidence"]["lineage"]["dataset"],
            )
            self.assertEqual([r["x"] for r in q["rows"]], [2.4, 0, 1, -3, 2.4, 4.1])
            self.assertEqual(q["rows"][0], q["rows"][4])
            self.assertEqual(q["rows"][1]["status"], "domain_error")
            self.assertIsNone(q["rows"][3]["y"])
            self.assertTrue(q["rows"][-1]["extrapolated"])
            self.assertAlmostEqual(q["rows"][2]["y"], 1.21, places=7)
            replay = self.desk.ask("计算 radius=1 时的 height", history(turn))
            self.assertEqual(replay["evidence"]["static_query"]["rows"], [q["rows"][2]])

    def test_binding_and_refit(self):
        first = self.desk.ask(data("P", "Q", True))
        frozen = first["evidence"]["static_model"]
        self.assertNotEqual(frozen["method"], "log/log")
        changed = self.desk.ask("重新拟合后预测 P 取值 3.0、1.2 时的 Q", history(first))
        self.assertTrue(changed["evidence"]["static_query"]["refit"])
        new = self.desk.ask("换一组数据\n" + data("P", "Q"), history(changed))
        self.assertNotEqual(
            new["evidence"]["static_model"]["training_id"], frozen["training_id"]
        )
        self.assertNotEqual(
            new["evidence"]["lineage"]["dataset"],
            first["evidence"]["lineage"]["dataset"],
        )

    def test_vectors_are_not_interchangeable_with_observations(self):
        self.assertEqual(
            sq.points("预测温度分别为2.1、3和4时的响应", "温度", "响应"), [2.1, 3, 4]
        )
        self.assertEqual(
            sq.points("predict mass at z2=[3e-2, 2, 1]", "z2", "mass"), [0.03, 2, 1]
        )
        for text in [
            "研究新数据并预测 X=2,3,5,7",
            "预测 Y=1,2,3",
            "预测 Y\nX,Y\n1,2\n2,3\n3,4",
            "1 2 3 4",
        ]:
            self.assertIsNone(sq.points(text, "X", "Y"))
