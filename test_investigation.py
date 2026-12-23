import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rinko import Rinko, admission
from rinko.cognition import ResearchDesk
from rinko.records import fingerprint
import numpy as np

BOX = [[-2, 2], [-1, 1]]


def instrument(a, b):
    return [np.sin(a * b) + b, np.cos(b) + a * a]


def turns(r):
    return [dict(role="assistant", text=r["answer"], research_id=r["research_id"])]


class Investigation(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(77).uniform(-1, 1, (28, 2))
        self.y = np.asarray(instrument(*self.x.T)).T
        self.opt = dict(bounds=BOX, epsilon=0.001, queries=11, seed=42)

    def test_frozen_grade_before_refit(self):
        s = admission.start(self.x, self.y, **self.opt)
        before = json.dumps(s, allow_nan=False)
        p = s["pending"]["x"]
        deployed = Rinko.evaluate_induced(s, p)
        np.testing.assert_allclose(deployed, s["admission"]["frozen_output"])
        y = np.asarray(instrument(*np.asarray(p).T)).T
        t = admission.feedback(json.loads(before), y)
        np.testing.assert_allclose(
            np.mean((deployed - y) ** 2, axis=0) ** 0.5,
            t["admission"]["batches"][0]["rmse"],
        )
        self.assertEqual(t["diagnosis"]["fitted_rows"], 36)
        self.assertEqual(len(t["pending"]["x"]), 3)
        self.assertEqual(json.dumps(s, allow_nan=False), before)
        for bad in (y[:7], y[:, :1], y * np.nan):
            with self.assertRaises(ValueError):
                admission.feedback(s, bad)

    def test_budget_and_controls(self):
        traces = {}
        for arm in [
            "guarded",
            "adaptive",
            "fixed",
            "no_rules",
            "random",
            "guarded_coverage",
        ]:
            trace = []

            def f(a, b):
                trace.append((a, b))
                return instrument(a, b)

            s = Rinko().investigate_response(
                self.x, self.y, arm=arm, oracle=f, **self.opt
            )
            self.assertEqual(s["stats"]["fitted"], 39)
            self.assertEqual(len(trace), 11)
            self.assertEqual(len(set(trace)), 11)
            self.assertTrue(all(abs(a) <= 2 and abs(b) <= 1 for a, b in trace))
            self.assertNotIn("pending", s)
            traces[arm] = trace
        self.assertEqual(traces["guarded"], traces["adaptive"])
        self.assertNotEqual(traces["guarded"], traces["random"])

    def test_incomplete_input(self):
        for opts in (
            dict(queries=129),
            dict(bounds=[[-0.1, 0.1]] * 2),
            dict(epsilon=-1),
            dict(seed=-2),
        ):
            with self.assertRaises(ValueError):
                admission.start(self.x, self.y, **(self.opt | opts))
        state = admission.start(self.x, self.y, bounds=BOX, queries=0)
        self.assertNotIn("pending", state)
        self.assertEqual(state["stats"]["fitted"], 28)
        with self.assertRaises(ValueError):
            admission.feedback(state, self.y)

    def test_missing_direction_and_new_information(self):
        x = self.x.copy()
        x[:, 1] = x[:, 0]
        s = admission.start(x, self.y, **self.opt)
        self.assertEqual(s["diagnosis"]["rank"], 2)
        self.assertGreater(max(abs(a - b) for a, b in s["pending"]["x"]), 1)
        self.assertEqual(admission.feedback(s, self.y[:8])["diagnosis"]["rank"], 3)
        other = admission.start(self.x, np.zeros_like(self.y), **self.opt)
        first = admission.start(self.x, self.y, **self.opt)
        self.assertNotEqual(first["pending"]["x"], other["pending"]["x"])

    def test_memory_and_isolation(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "lab.json"
            desk = ResearchDesk(path)
            planned = desk.investigate(self.x, self.y, **self.opt)
            self.assertFalse(path.exists())
            saved = desk.investigate(self.x, self.y, oracle=instrument, **self.opt)
            self.assertTrue(saved["memory_saved"])
            self.assertFalse(desk._save_productions(planned, fingerprint({})))
            fresh = ResearchDesk(path)
            self.assertEqual(
                fresh.investigate(self.x, self.y, **self.opt)["memory"], saved["memory"]
            )
            data = path.read_bytes()
            fresh.investigate(self.x, self.y, oracle=instrument, memory={}, **self.opt)
            fresh.investigate(
                self.x, self.y, oracle=instrument, arm="fixed", **self.opt
            )
            self.assertEqual(path.read_bytes(), data)

    def test_manual_one_row_recovery(self):
        msg = "设计主动实验，预算1次，范围[-2,2] [-1,1]\na,b,c,d\n"
        rows = "\n".join(
            ",".join(map(str, v)) for v in np.column_stack([self.x, self.y]).tolist()
        )
        with TemporaryDirectory() as d:
            path = Path(d) / "lab.json"
            a = ResearchDesk(path).ask(msg + rows)
            desk = ResearchDesk(path)
            p = a["evidence"]["points"][0]
            bad = desk.ask("实验结果\na,b,d,c\n0,0,1,1", turns(a))
            self.assertFalse(bad["evidence"]["checks"]["accepted"])
            self.assertEqual(bad["evidence"]["frozen"], a["evidence"]["frozen"])
            b = desk.ask(
                "实验结果\na,b,c,d\n" + ",".join(map(str, [*p, *instrument(*p)])),
                turns(bad),
            )
            self.assertTrue(b["evidence"]["checks"]["completed"])
            self.assertEqual(desk.bank["productions"]["rounds"], 1)
            self.assertEqual(b["metrics"]["queries"], 1)
            self.assertNotIn(
                "points", desk.ask(msg.replace("a,b,c,d", "t,b,c,d") + rows)["evidence"]
            )


class RevisionTests(unittest.TestCase):
    def test_learnt_condition_and_control(self):
        from rinko.revision import specialize, accepts

        rows = [dict(expr=["sin", i], reward=0.1) for i in (0, 1)]
        self.assertIsNone(specialize(rows))
        rows += [dict(expr=["sin", ["sub", 1, 0]], reward=-0.2)]
        cond = specialize(rows)
        self.assertIsNotNone(cond)
        self.assertEqual([accepts(cond, r["expr"]) for r in rows], [True, True, False])
        self.assertIsNone(specialize([rows[0], rows[0], rows[2]]))

    def test_known_veto_does_not_consume_an_extra_measurement(self):
        from rinko import revision
        from studies.independent_active import scenario, LIMIT

        _, _, _, eps, f, x, y, noise, _, _, _, seed = scenario(5)

        def run(learner):
            values = iter(noise)
            state = learner(
                x,
                y,
                oracle=lambda a, b: f(np.array([a, b])) + next(values),
                epsilon=eps,
                bounds=[[-LIMIT, LIMIT]] * 2,
                seed=seed,
            )
            self.assertIsNone(next(values, None))
            return state

        r = run(revision.run)
        old = run(admission.run)
        self.assertTrue(r["revisions"])
        self.assertEqual(r["x"], old["x"])
        self.assertEqual(r["model"], old["model"])
        self.assertEqual(r["admission"], old["admission"])
        self.assertNotIn(
            "supported",
            [item["status"] for item in r["revisions"] if item["round"] == 5],
        )
