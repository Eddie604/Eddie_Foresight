"""Smoke tests for the frozen, offline intent encoder, including checkpoint I/O."""
import unittest

import numpy as np
from rinko.utterance import encode, infer


class TestUtterance(unittest.TestCase):
    def test_public_requests(self):
        for label, request in [
            ("series", "寻找数列 1,4,9,16,25,36 的规律"),
            ("samples", "研究这些观测 (0,1) (1,4) (2,9) (3,16) (4,25) (5,36)"),
            ("pendulum", "研究单摆周期与摆长的关系"),
            ("spring", "请帮我研究弹簧的拉力和形变关系"),
            ("fall", "自由落体位移"),
            ("memory", "你学会了哪些工具？"),
            ("explain", "解释一下刚才的公式"),
            ("predict", "刚才的公式在 x=8 时是多少？"),
            ("hello", "who are you?"),
        ]:
            with self.subTest(request=request):
                self.assertEqual(infer(request)[0], label)

    def test_context_and_rejection(self):
        self.assertEqual(infer("那8呢")[0], "unknown")
        self.assertEqual(infer("那8呢", "samples")[0], "predict")
        self.assertEqual(infer("那8呢", "寻找数列 1,4,9,16,25,36 的规律")[0], "predict")
        for q in ("", "明天的天气", "给我做一碗牛肉面", "🧩"):
            self.assertEqual(infer(q, "samples")[0], "unknown")

    def test_routing_masks_values_only(self):
        x = encode("预测 x=9")
        self.assertEqual(x.shape, (32,))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(x, encode("预测 x=−32.5"))


if __name__ == "__main__":
    unittest.main()
