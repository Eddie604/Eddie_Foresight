import json
import unittest
import numpy as np

from rinko.cognition import ResearchDesk
from rinko.observations import parse
from studies.table_challenge import trajectory


class TestDataEntry(unittest.TestCase):
    def setUp(self):
        self.desk = ResearchDesk()

    def test_shapes_and_encodings(self):
        rows = [[i / 10, i**2, -i] for i in range(29)]
        for text in [
            "分析这些数据\n" + json.dumps(rows),
            "有没有相互作用？\n" + json.dumps([dict(zip("txy", row)) for row in rows]),
            "t x y\n" + "\n".join(f"{t:.1e}  {x}  {y}" for t, x, y in rows),
            "\n".join(f"t={t}, x={x}, y={y}" for t, x, y in rows),
            "t,x,y\n" + "\n".join(f"{t},{x},{y}" for t, x, y in rows),
            "请分析时间序列\n" + "\n".join(f"({t}, {x}, {y})" for t, x, y in rows),
            "t=[%s]\nx=[%s]\ny=[%s]" % tuple(",".join(map(str, c)) for c in zip(*rows)),
            "t,x,y\n"
            + "\n".join(f"{t}，{x}，{y}" for t, x, y in rows).replace("，", ","),
        ]:
            np.testing.assert_allclose(parse(text).data, rows)
            ans = self.desk.ask(text)
            self.assertEqual(ans["metrics"]["rows"], len(rows))
            json.dumps(ans, allow_nan=False)

    def test_fullwidth_and_prose(self):
        r = self.desk.ask(
            "以下是测量值：" + trajectory(39).split("\n", 1)[1].replace(",", "，")
        )
        self.assertEqual(r["metrics"]["rows"], 39)

    def test_no_integer_misroute(self):
        for n in (23, 61, 117, 3100):
            r = self.desk.ask(
                "请独立研究这组双变量时间序列，提出可验证的物理假设。\n" + trajectory(n)
            )
            self.assertEqual(r["kind"], "observations")
            self.assertEqual(r["metrics"]["rows"], n)
            self.assertEqual(set(r["evidence"]["models"]), {"A", "B"})
            self.assertNotIn("整数", r["answer"])
        self.assertEqual(
            self.desk.ask("寻找数列 1,4,9,16,25,36 的规律")["kind"], "series"
        )
        self.assertEqual(
            self.desk.ask("数列 0.2,1.4,2.1,4.4,7.8")["kind"], "observations"
        )

    def test_integrity(self):
        for msg in [
            "t,x\n0,2\n1,3\n2,\n3,4",
            "x,y\n1,2\n2,3\nbad\n4,5",
            "x=[1,2,3]\ny=[1,2]",
            "t,x\n0,2\n1,3\n2,NaN\n3,4",
        ]:
            self.assertEqual(
                self.desk.ask(msg)["evidence"]["verification"], "解析未通过"
            )
        result = self.desk.ask("t,x\n0,2\n1,2\n1,3\n2,3")
        self.assertEqual(result["evidence"]["invalid_time_rows"], [2, 3])

    def test_followup(self):
        msg = "请分析观测\n" + trajectory(45)
        r = self.desk.ask(msg)
        history = [
            dict(role="user", text=msg),
            dict(role="assistant", text=r["answer"]),
        ]
        b = self.desk.ask("用刚才的数据只预测 B", history)
        self.assertEqual(list(b["evidence"]["models"]), ["B"])
        c = self.desk.ask("我更关心同一时刻的关系，解释 A", history)
        self.assertEqual(c["evidence"]["mode"], "regression")
        self.assertEqual(list(c["evidence"]["models"]), ["A"])

    def test_heldout_shock_does_not_rewrite_model(self):
        prefix = trajectory(101)
        rows = prefix.splitlines()
        for i in range(90, len(rows)):
            t = rows[i].split(",")[0]
            rows[i] = f"{t},{10 + i},{1 - i}"
        a = self.desk.ask(prefix)["evidence"]
        b = self.desk.ask("\n".join(rows))["evidence"]
        for key in a["models"]:
            self.assertEqual(a["models"][key]["rhs"], b["models"][key]["rhs"])
            self.assertTrue(a["models"][key]["supported"])
            self.assertFalse(b["models"][key]["supported"])
        self.assertEqual(a["flow"]["equations"], b["flow"]["equations"])
        self.assertEqual(a["flow"]["status"], "supported")
        self.assertEqual(b["flow"]["status"], "failed")

    def test_nonlinear_interaction(self):
        x, z = np.random.default_rng(4).normal(size=(2, 121))
        y = x * z + 2 * x
        r = self.desk.ask(
            "估计产量是否可行？\n"
            + json.dumps(dict(气温=x.tolist(), 产量=y.tolist(), 湿度=z.tolist()))
        )
        self.assertLess(r["evidence"]["models"]["产量"]["rmse"], 1e-7)

    def test_noise_rejection(self):
        x = np.random.default_rng(2).normal(size=(238, 3))
        r = self.desk.ask("时间序列中有规律吗？\n" + json.dumps(x.tolist()))
        self.assertFalse(any(m["supported"] for m in r["evidence"]["models"].values()))
        self.assertNotEqual(r["evidence"]["flow"]["status"], "supported")
