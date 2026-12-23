import json
import tempfile
import unittest
from pathlib import Path
from threading import Thread
from urllib.request import Request, urlopen
import numpy as np
from rinko.cognition import ResearchDesk
from rinko.server import server
from rinko.workbench import solve, execute, apply
from rinko.programs import decode


class TestCognition(unittest.TestCase):
    def test_no_test_replay_or_mutation(self):
        x = np.arange(1.0, 7.0)
        bank = {}
        bad = solve(x, x * x, ([8, 9], [64, 82]), bank=bank)
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["counterexample"]["actual"], 82.0)
        self.assertEqual(bank, {})
        with self.assertRaises(ValueError):
            solve(x, x * x, ([2, 3], [4, 9]), bank=bank)

    def test_order_and_budget(self):
        x = np.arange(1.0, 7.0)
        h, _ = decode(x, x * x)
        np.testing.assert_allclose(h, decode(x[::-1], (x * x)[::-1])[0], atol=2e-5)
        self.assertEqual(solve(x, x * x, cap=1)["candidates"], 1)

    def test_epistemic(self):
        desk = ResearchDesk()
        self.assertEqual(
            desk.ask("证明 (x^2-1)/(x-1) = x+1")["evidence"]["precondition"], "x != 1"
        )
        r = desk.ask("寻找数列 1,4,9,16,25,36 的规律")
        self.assertEqual(r["evidence"]["exact_check"], "EMPIRICAL_FIT")
        self.assertNotIn(
            "prediction", desk.ask("刚才的公式在 x=8 时是多少？")["evidence"]
        )

    def test_live_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lib.json"
            with server(0, science_library_path=path) as http:
                t = Thread(target=http.serve_forever, daemon=True)
                t.start()

                def ask(q, h=None):
                    body = json.dumps(dict(message=q, history=h or [])).encode()
                    req = Request(
                        f"http://127.0.0.1:{http.server_port}/api/cognition",
                        body,
                        {"Content-Type": "application/json"},
                    )
                    with urlopen(req, timeout=20) as response:
                        return json.load(response)

                try:
                    q = "研究这些观测 (0,1) (1,4) (2,9) (3,16) (4,25) (5,36)"
                    a = ask(q)
                    h = [
                        dict(role="user", text=q),
                        dict(role="assistant", text=a["answer"]),
                    ]
                    self.assertAlmostEqual(
                        ask("刚才的公式在 x=8 时是多少？", h)["evidence"]["prediction"],
                        81,
                    )
                    self.assertEqual(
                        ask("研究单摆周期与摆长的关系")["metrics"]["queries"], 10
                    )
                finally:
                    http.shutdown()
                    t.join()
            restored = ResearchDesk(path.with_suffix(".cognition.local.json"))
            self.assertEqual(len(restored.bank["rows"]), 2)

    def test_extension(self):
        bank = {}
        x = np.linspace(0.2, 1.2, 12)
        for seq in [("inc", "sq"), ("inc", "sq", "sin"), ("sin", "inc", "sq")]:
            y = execute(seq, x)
            r = solve(x[:8], y[:8], (x[8:], y[8:]), bank=bank, cap=1200)
            self.assertTrue(r["passed"])
        self.assertIn(["inc", "sq"], bank["rules"])
        y = execute(("inc", "sq", "sin", "inc", "sq"), x)
        r = solve(x[:8], y[:8], (x[8:], y[8:]), bank=bank, learn=False)
        self.assertTrue(r["passed"])
        np.testing.assert_allclose(apply(r["tool"], x), y)
