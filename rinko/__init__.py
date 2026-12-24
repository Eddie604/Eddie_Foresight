import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
from .core import Rinko as _CoreRinko  # noqa: E402 - set BLAS threads before importing NumPy


class Rinko(_CoreRinko):
    """Static Rinko agent extending the SHA-256 locked Triad/Discovery core with v3 Science."""

    @property
    def science(self):
        if not hasattr(self, "_science"):
            from .science import ScienceEngine

            self._science = ScienceEngine()
        return self._science

    def ask(self, message, history=()):
        """Run a local research turn. Reuse this agent for in-memory learning."""
        if not hasattr(self, "_desk"):
            from .cognition import ResearchDesk
            self._desk = ResearchDesk()
        return self._desk.ask(message, history)

    @staticmethod
    def world_cycle(**options):
        """Start a budgeted inquiry with an optional earlier memory snapshot."""
        from .world_cycle import WorldCycle
        options.setdefault("mode", "tools")
        return WorldCycle(**options)

    def investigate_response(self, x, y, **options):
        """Plan or execute bounded experiments. A supplied oracle measures one point."""
        if not hasattr(self, "_desk"):
            from .cognition import ResearchDesk
            self._desk = ResearchDesk()
        return self._desk.investigate(x, y, **options)

    def induce(self,x,y,**options):
        """Fit multiple responses, optionally using explicit bounded experiments."""
        if not hasattr(self,"_desk"):
            from .cognition import ResearchDesk
            self._desk=ResearchDesk()
        return self._desk.induce(x,y,**options)

    @staticmethod
    def evaluate_induced(model,x):
        from .induction import predict
        return predict(model,x)

    def review_induced(self, model, x, y):
        """Return the version to deploy after checking newly observed responses."""
        if not hasattr(self, "_desk"):
            from .cognition import ResearchDesk
            self._desk = ResearchDesk()
        return self._desk.review_induced(model, x, y)

    def trial(self, X, y, state=None, *, seed=None):
        """Commit a numerical forecast. Pass observe()'s state to the next trial."""
        from .feedback import trial

        return trial(X, y, state, seed=seed)

    def theorize(self, X, y, var_specs, target_dim, **options):
        return self.science.theorize(X, y, var_specs, target_dim, **options)

    def prove(self, target, **options):
        return self.science.prove(target, **options)

    def monitor_law(self, oracle, var_specs, target_dim, **options):
        return self.science.monitor_law(oracle, var_specs, target_dim, **options)

    def dump_science(self) -> str:
        return self.science.dump()

    def restore_science(self, text: str) -> None:
        self.science.restore(text)

    def propose_questions(self) -> list[dict]:
        return self.science.propose_questions()

    def evaluate_evolution(self, *, seed: int = 727) -> dict:
        return self.science.evaluate_evolution(seed=seed)
