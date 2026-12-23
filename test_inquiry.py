"""End-to-end tests through the same controller as /api/cognition."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rinko.cognition import ResearchDesk
from rinko.local_language import plan


def turn(desk, q, h):
    a = desk.ask(q, h[-8:])
    h.extend([dict(role="user", text=q), dict(role="assistant", text=a["answer"])])
    return a


class TestInquiry(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict("os.environ", RINKO_LOCAL_MODEL="off")
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_counterexample_memory_reload(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "state.json"
            h = []
            a = turn(ResearchDesk(p), "找规律 (0,0) (1,1) (2,4)", h)["evidence"][
                "experiment"
            ]
            self.assertEqual(a["status"], "hypothesis")
            for _ in range(2):
                x = a["query"]
                expected = x**2 + x * (x - 1) * (x - 2)
                a = turn(ResearchDesk(p), f"实测为 {expected}", h)["evidence"][
                    "experiment"
                ]
            self.assertEqual(a["status"], "empirical")
            self.assertEqual(len(a["counterexamples"]), 1)
            self.assertEqual(a["checks"], 1)
            b = turn(ResearchDesk(p), "估计 x=3.5 时是多少", h)
            self.assertAlmostEqual(
                b["evidence"]["prediction"], 3.5**2 + 3.5 * 2.5 * 1.5
            )
            c = ResearchDesk(p).ask("另一组 (0,3) (1,5) (2,11) (3,33)")
            self.assertTrue(c["evidence"]["experiment"]["reused"])
            self.assertEqual(c["evidence"]["experiment"]["checks"], 0)

    def test_holdout_and_counterfactual(self):
        prompts = []
        desk = ResearchDesk()
        desk.planner = "qwen2.5:0.5b"

        def mock(name, m, context, h):
            prompts.append(m)
            return dict(action="research", proposals=["inc sq"], reply="未经证据的断言")

        with patch("rinko.local_language.plan", side_effect=mock):
            a = desk.ask("检查 (0,1)(1,4)(2,9)(3,16)(4,123456)")
        self.assertNotIn("123456", prompts[0])
        self.assertNotIn("未经证据", a["answer"])
        self.assertEqual(
            a["evidence"]["experiment"]["counterexamples"][0]["actual"], 123456
        )
        self.assertFalse(desk.bank["concepts"])

    def test_planner_adds_executable_structure(self):
        desk = ResearchDesk()
        desk.planner = "qwen2.5:0.5b"
        q = "看一下 " + " ".join(
            f"({x},{math.sin(x) * x})" for x in [0.17, 0.38, 1.6, 1.98, 2.4, 2.9, 3.5]
        )
        with patch(
            "rinko.local_language.plan",
            return_value=dict(action="research", proposals=["sin mul"]),
        ):
            a = desk.ask(q)["evidence"]["experiment"]
        self.assertEqual(a["candidates"][0]["code"], "sin mul")
        self.assertEqual(a["status"], "empirical")
        with patch("rinko.local_language._request", side_effect=TimeoutError):
            self.assertIn("error", plan(desk.planner, "你好", "", []))

    def test_simulated_probe(self):
        h = []
        desk = ResearchDesk()
        r = turn(desk, "研究单摆周期和摆长的关系", h)
        q = r["evidence"]["experiment"]["query"]
        probe = turn(desk, "继续模拟", h)
        test = probe["evidence"]["experiment"]["tests"][-1]
        self.assertTrue(test["requested"])
        self.assertAlmostEqual(test["actual"], 2 * math.pi * math.sqrt(q / 9.81))
        self.assertNotIn("证明成立", probe["answer"])

    def test_columns_and_repeated_input(self):
        h = []
        desk = ResearchDesk()
        a = turn(desk, "x=0,1,2; y=1,4,9", h)
        self.assertIn("query", a["evidence"]["experiment"])
        before = json.dumps(desk.bank)
        with self.assertRaises(ValueError):
            turn(desk, "(1,23)", h)
        self.assertEqual(json.dumps(desk.bank), before)
