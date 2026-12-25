"""End-to-end representation lineage and prospective grading."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np

from rinko.cognition import ResearchDesk
from rinko import horizon


def history(r):
    return [
        dict(role="assistant", text=r["answer"][:1600], research_id=r["research_id"])
    ]


class RepresentationTests(unittest.TestCase):
    def test_reuse_after_restart_and_validation(self):
        def table(start, n):
            return "t,P,Q\n" + "\n".join(
                f"{i},{np.cos(i * 0.39)},{np.sin(i * 0.39)}"
                for i in range(start, start + n)
            )

        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "bank.json"
            desk = ResearchDesk(db)
            first = desk.ask(table(0, 110))
            chosen = desk.ask("预测未来29步", history(first))
            evidence = chosen["evidence"]
            self.assertEqual(
                evidence["original_forecast"]["model_id"],
                first["evidence"]["lineage"]["model"],
            )
            stored = evidence["forecast"]
            self.assertEqual(len(stored["rows"]), 29)
            with patch("rinko.horizon.evaluate", side_effect=AssertionError):
                replay = ResearchDesk(db).ask(
                    "沿用上次选中的表示，预测接下来7步。", history(chosen)
                )
            other = replay["evidence"]["forecast"]
            self.assertEqual(other["model_id"], stored["model_id"])
            np.testing.assert_allclose(other["rows"], stored["rows"][:7])
            feedback = desk.ask("验证预测\n" + table(110, 7), history(replay))
            v = feedback["evidence"]["prospective_validation"]
            self.assertEqual(v["n"], 7)
            self.assertIn("original", v["scores"])
            if evidence["horizon"]["selected"] != "original":
                self.assertIn("representation", v["scores"])

    def test_relative_translation(self):
        t = np.arange(104, dtype=float)
        x = np.column_stack((np.cos(0.4 * t), np.sin(0.4 * t)))
        m = horizon._fit("relative", t, x, ["p", "q"], [])

        def predict(xx):
            return np.array(horizon.replay(m, t, xx, [1.0] * 12)["rows"])

        np.testing.assert_allclose(predict(x + 12), predict(x) + 12, atol=1e-9)
        np.testing.assert_allclose(
            predict(x)[:, 0], np.cos(0.4 * np.arange(104, 115)), atol=1e-8
        )
