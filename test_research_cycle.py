"""Cross-turn admission, retention, numerical rejection and memory checks."""

import json
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rinko import Rinko
from rinko.cognition import ResearchDesk
from rinko.concepts import learn, predict
from rinko.research_cycle import priors
from rinko.goal_model import requirements, extend


def history(turn):
    return [
        dict(
            role="assistant",
            text=turn["answer"][:1600],
            research_id=turn["research_id"],
        )
    ]


class CycleTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.json"
        self.x = np.random.default_rng(75).uniform(-1, 1, (90, 2))
        a, b = self.x.T
        z = np.cos(a + b + 0.4 * a * b)
        self.y = np.c_[a + z, b - z]

    def test_residual_grows_distinct_mixed_slot(self):
        model = learn(self.x, self.y)
        self.assertEqual(model["decision"], "accepted")
        self.assertEqual(model["queries"], 0)
        self.assertEqual(model["diagnosis"], "unobserved")
        self.assertIn("grow", [s["stage"] for s in model["trace"]])
        self.assertEqual(len(model["rule"]["terms"]), 3)
        self.assertIn("tail_candidate", model["validation"]["reserved"])
        self.assertLessEqual(model["attempts"], 384)
        self.assertLess(np.max(abs(predict(model, self.x) - self.y)), 1e-4)
        changed = self.y.copy()
        changed[-15:] = predict(model["baseline"], self.x[-15:])
        rejected = learn(self.x, changed)
        self.assertEqual(rejected["proposal"], model["rule"])
        self.assertEqual(rejected["decision"], "rolled_back")
        self.assertIn("reserved", rejected["vetoes"])

    def test_table_one_named_row_reversal_survives_restart(self):
        text = "输入 a,b 输出 C,D，找出共同作用和共享中间量。\na,b,C,D\n"
        text += "\n".join(",".join(map(str, row)) for row in np.c_[self.x, self.y])
        first = ResearchDesk(self.path).ask(text)
        model = first["evidence"]["induction"]["model"]
        self.assertIn("补测共享对象", first["answer"])
        desk = ResearchDesk(self.path)
        stale = desk.ask(
            "补测共享对象\na,b,C,D\n" + text.splitlines()[2], history(first)
        )
        self.assertFalse(stale["evidence"]["checks"]["fresh"])
        point = np.array([model["challenge"]["x"]])
        a, b = point[0]
        c, d = predict(model["baseline"], point)[0]
        msg = f"补测共享对象\nb,D,C,a\n{b},{d},{c},{a}"
        check = desk.ask(msg, history(stale))
        self.assertEqual(check["evidence"]["review"]["decision"], "withdrawn")
        self.assertNotIn(model["rule"], ResearchDesk(self.path).bank["generators"])

    def test_continue_protects_and_grades_frozen_forecasts(self):
        desk = ResearchDesk(self.path)
        data = Path(__file__).with_name("studies").joinpath("public61.csv").read_text()
        first = desk.ask(data)
        follow = desk.ask("继续研究", history(first))
        e = follow["evidence"]
        self.assertEqual(e["forecast"]["requested"], 12)
        self.assertTrue(e["checks"]["coverage"])
        self.assertTrue(e["interpretation"]["autonomous"])
        pause = desk.ask("接着验证", history(follow))
        self.assertTrue(pause["evidence"]["checks"]["preserved"])
        # A constructed acknowledgement checks routing, not scientific accuracy.
        pred = e["alternative"]
        labels = "t,A,B\n" + "\n".join(
            f"{t},{a},{b}" for t, (a, b) in zip(pred["times"], pred["rows"])
        )
        replay = ResearchDesk(self.path)
        for _ in range(2):
            receipt = replay.ask(labels, history(pause))
            self.assertEqual(receipt["evidence"]["preferred"], "modified")
        bank = ResearchDesk(self.path).bank
        self.assertEqual(len(bank["operator_feedback"]), 1)
        self.assertEqual(priors(bank, {})["hints"], ["sin"])

    def test_failed_prospective_window_triggers_new_fit_on_continue(self):
        desk = ResearchDesk(self.path)
        src = Path(__file__).with_name("studies").joinpath("public61.csv").read_text()
        first = desk.ask(src)
        held = desk.ask("外推6步", history(first))
        feedback = desk.ask(
            "t,A,B\n"
            + "\n".join(f"{12 + 0.2 * i:.1f},{i / 3},{-i / 2}" for i in range(1, 7)),
            history(held),
        )
        revised = desk.ask("继续研究", history(feedback))
        self.assertIn("rebuild", revised["evidence"]["plan"])
        self.assertEqual(
            revised["evidence"]["previous_model_id"],
            first["evidence"]["lineage"]["model"],
        )
        self.assertEqual(revised["evidence"]["forecast"]["origin"], 13.2)
        self.assertEqual(desk.notebook.previous(history(revised))[1]["fit_rows"], 67)

    def test_planner_prunes_unknown_terms_and_only_affects_search(self):
        plan = requirements("预测未来20步，寻找共享中间变量并比较长期误差")
        answer = {
            "tools": ["construct"],
            "operators": ["python", "tanh", "cos", "tanh"],
        }
        with patch(
            "rinko.local_language._request",
            return_value={"message": {"content": json.dumps(answer)}},
        ):
            extend(plan, "qwen2.5:0.5b", "研究共同作用", {"names": ["p", "q"]})
        self.assertEqual(priors({}, plan)["hints"], ["tanh", "cos"])
        self.assertEqual(plan["horizon"], 20)
        with patch("rinko.local_language._request", side_effect=OSError):
            extend(plan, "qwen2.5:0.5b", "研究共同作用", {"names": ["p", "q"]})
        self.assertEqual(priors({}, plan)["hints"], [])

    def test_pooled_veto_labels_never_refit(self):
        for arm in ("uniform", "coverage"):
            calls = []

            def oracle(a, b):
                calls.append([a, b])
                z = np.sin(a + b)
                return [a + z, b - z] if len(calls) <= 24 else [1e3, -1e3]

            a, b = self.x.T
            z = np.sin(a + b)
            m = Rinko().induce(
                self.x,
                np.c_[a + z, b - z],
                oracle=oracle,
                bounds=[[-1, 1]] * 2,
                epsilon=0,
                acquisition=arm,
            )
            self.assertEqual(len(calls), 40)
            self.assertEqual(m["decision"], "rolled_back")
            self.assertIsNone(m["rule"])
            self.assertTrue(m["vetoes"])
            self.assertEqual(m["diagnosis"], "additive_refuted")
            self.assertLess(np.max(abs(predict(m, self.x))), 10)
