"""Rinko owns a solver, its evolving experience and the observation budget."""

from dataclasses import dataclass, asdict
from importlib import import_module
import random
import json
import numpy as np


@dataclass(frozen=True, slots=True)
class Identity:
    id: str = "rinko"
    name: str = "凛子"
    romanized: str = "Rinko"
    protocol: str = "rinko.session/1"


MODELS = ("tri", "probe", "court", "kernel", "rules", "transplant")
TASKS = ("boundary", "switch", "pair")


def native(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def point(x):
    if (
        not isinstance(x, (list, tuple))
        or len(x) != 8
        or any(type(z) != int or z not in (0, 1, 2) for z in x)
    ):
        raise ValueError("每个输入需要 8 个三值坐标")
    return tuple(x)


def label(y):
    if type(y) != int or y not in (0, 1):
        raise ValueError("标签必须是 0 或 1")
    return y


class Rinko:
    identity = Identity()
    credits = 18

    def __init__(self, model="tri", path=0, generation=16, prior=False):
        if model not in MODELS or path not in range(3) or generation not in range(17):
            raise ValueError("未知求解器或训练快照")
        self.model = model
        self.round = 0
        module = import_module(
            "research.solvers." + ("tri" if model == "transplant" else model)
        )
        if model == "transplant":
            from .snapshots import bank

            self.solver = module.Solver("freeze")
            self.solver.M = list(bank[path]["M"][generation])
            if prior:
                self.solver.K = np.array(bank[path]["K"])
        else:
            self.solver = module.Solver()

    @property
    def workshop(self):
        """Research objects live separately from the Triad task state."""
        from .discovery import Workshop

        if not hasattr(self, "_workshop"):
            self._workshop = Workshop()
        return self._workshop

    def discover(self, alphabet_size, experiment, **options):
        """Ask a repeatable black box questions and induce an executable tool."""
        return self.workshop.discover(alphabet_size, experiment, **options)

    def restore_workshop(self, text):
        from .discovery import Workshop

        self._workshop = Workshop.restore(text)

    @property
    def investigator(self):
        """Continual monitoring has its own task history and budget."""
        from .continual import Researcher

        if not hasattr(self, "_investigator"):
            self._investigator = Researcher()
        return self._investigator

    def investigate(self, alphabet_size, experiment, **options):
        return self.investigator.investigate(alphabet_size, experiment, **options)

    def investigate_checked(self, alphabet_size, experiment, **options):
        """Derive checks from the state graph, repair on a witness and commit on success."""
        from .inspection import inspect

        return inspect(self.investigator, alphabet_size, experiment, **options)

    def restore_investigator(self, text):
        from .continual import Researcher

        self._investigator = Researcher.restore(text)

    @property
    def memory(self):
        return {
            "agent": asdict(self.identity),
            "model": self.model,
            "round": self.round,
            "terms": getattr(self.solver, "M", []),
            "evidence": len(getattr(self.solver, "log", [])),
        }

    def solve(self, axes, initial, observe, targets):
        """Only observe is visible during fitting. Targets are supplied afterwards."""
        j, k = axes
        if (
            type(j) != int
            or type(k) != int
            or j == k
            or not (0 <= j < 8 and 0 <= k < 8)
        ):
            raise ValueError("选择两条不同的轴")
        data = {point(x): label(y) for x, y in initial}
        if len(data) != 16 or len(initial) != 16 or any(x[j] != x[k] for x in data):
            raise ValueError("需要 16 个互异且两轴相等的初始观测")
        ledger = []
        seen = set(data)
        left = self.credits

        def ask(x):
            nonlocal left
            z = point(tuple(map(int, x)))
            cost = 1 if z[j] == z[k] else 3
            if z in seen or cost > left:
                raise ValueError("重复观测或超出预算")
            y = label(observe(z, cost))
            left -= cost
            seen.add(z)
            ledger.append(dict(input=z, price=cost, label=y, left=left))
            return y

        trace = self.solver.fit(j, k, data.copy(), ask)
        batch = [point(x) for x in targets(left, frozenset(seen))]
        if not batch or any(x[j] == x[k] or x in seen for x in batch):
            raise ValueError("评分行须两轴不同，且未被购买")
        predictions = self.solver.predict(batch)
        self.round += 1
        return dict(
            **self.memory,
            axes=[j, k],
            predictions=predictions,
            trace=trace,
            credits=self.credits - left,
            observations=ledger,
            inputs=batch,
        )

    def demo(self, seed=727, task="boundary"):
        if task not in TASKS or type(seed) != int or not 0 <= seed < 2**31:
            raise ValueError("无效实验配置")
        rng = random.Random(seed)

        def sample():
            return tuple(rng.randrange(3) for _ in range(8))

        def device(x):
            if task == "boundary":
                return int(x[3] + x[2] > x[4] or x[0] > x[6])
            if task == "switch":
                return int(x[1] > x[5] if x[0] == x[6] else x[2] != x[7])
            return int((x[0] + x[3] + x[6]) % 3 == x[1])

        initial = {}
        while len(initial) < 16:
            x = sample()
            if x[0] == x[6]:
                initial[x] = device(x)

        def test(left, seen):
            out = {}
            while len(out) < 96:
                x = sample()
                if x[0] != x[6] and x not in seen:
                    out[x] = None
            return out

        result = self.solve((0, 6), list(initial.items()), lambda x, c: device(x), test)
        labels = [device(x) for x in result["inputs"]]
        errors = sum(a != b for a, b in zip(labels, result["predictions"]))
        return dict(
            **result,
            demo_only=True,
            seed=seed,
            task=task,
            labels=labels,
            errors=errors,
            initial=list(initial.items()),
        )
