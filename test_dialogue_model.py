import json
import unittest

from rinko.dialogue_model import ACTIONS, OPS, WIDTH, infer


class TestDialogueModel(unittest.TestCase):
    def test_contract(self):
        r = infer("研究这些数据 (1,2) (3,4) (4,5)")
        self.assertIn(r["action"], ACTIONS)
        self.assertEqual(len(r["embedding"]), WIDTH)
        self.assertEqual(len(set(r["proposals"])), 8)
        for program in r["proposals"]:
            self.assertTrue(set(program.split()) <= set(OPS))
            self.assertLessEqual(len(program.split()), 4)
        json.dumps(r, allow_nan=False)
        self.assertEqual(infer("")["action"], "other")

    def test_bilingual(self):
        for msg, want in [
            ("你好", "greet"),
            ("explain your decision", "explain"),
            ("你学到了什么", "recall"),
            ("预测一下 x=8", "predict"),
            ("实测 (3,5)", "observe"),
        ]:
            self.assertEqual(infer(msg)["action"], want)

    def test_context(self):
        self.assertEqual(infer("4", "等待测量")["action"], "observe")
        self.assertEqual(infer("4", "已验证 sq")["action"], "predict")
        a = infer("继续研究", "已验证 sq")
        b = infer("继续研究", "反例，否定 sq")
        self.assertNotEqual(a["embedding"], b["embedding"])
        self.assertNotEqual(a["proposals"], b["proposals"])

    def test_autoregression(self):
        for cue, want in [
            ("三次", "sq mul"),
            ("加一再开方", "inc sqrt"),
            ("平移的倒数", "inc inv"),
        ]:
            r = infer("研究这些数据 " + cue)
            self.assertIn(want, r["proposals"][:3])
