"""Dual-mode hypothesis proposer: deterministic enumerator + optional local Ollama math model."""

from __future__ import annotations

import ast
from fractions import Fraction
import json
from typing import Any, Sequence
import urllib.error
import urllib.request

import numpy as np

from .ast_dsl import BinaryOp, Const, Expr, Pow, TypedEnumerator, UnaryOp, Var, infer_dim
from .units import DIMLESS, Dimension, VarSpec


class EnumerativeProposer:
    """Deterministic, zero-LLM bottom-up typed proposer with observational pruning."""

    def __init__(self, *, max_depth: int = 3, max_candidates: int = 800) -> None:
        self.max_depth = max_depth
        self.max_candidates = max_candidates

    def propose(
        self,
        X_obs: np.ndarray,
        var_specs: Sequence[VarSpec],
        target_dim: Dimension,
        *,
        concepts: Sequence[Any] = (),
        counterexamples: Sequence[dict[str, Any]] = (),
    ) -> list[Expr]:
        del counterexamples
        enum = TypedEnumerator(
            [v.dim for v in var_specs],
            [v.name for v in var_specs],
            concepts=concepts,
        )
        exprs, _ = enum.enumerate(
            X_obs,
            target_dim=target_dim,
            max_depth=self.max_depth,
            max_candidates=self.max_candidates,
        )
        return exprs


def parse_safe_expr(text: str, var_specs: Sequence[VarSpec]) -> Expr | None:
    """Safely parse a mathematical expression string via ast.parse (never eval)."""
    name_to_idx = {v.name: i for i, v in enumerate(var_specs)}
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError:
        return None

    def _conv(node: ast.AST) -> Expr:
        if isinstance(node, ast.Expression):
            return _conv(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, int):
                return Const(Fraction(node.value, 1), DIMLESS)
            return Const(float(node.value), DIMLESS)
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return Const(3.141592653589793, DIMLESS, symbol="pi")
            if node.id in name_to_idx:
                idx = name_to_idx[node.id]
                return Var(idx, node.id, var_specs[idx].dim)
            raise ValueError(f"Unknown symbol {node.id}")
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return UnaryOp("neg", _conv(node.operand))
            if isinstance(node.op, ast.UAdd):
                return _conv(node.operand)
            raise ValueError("Unsupported unary op")
        if isinstance(node, ast.BinOp):
            l = _conv(node.left)
            r = _conv(node.right)
            if isinstance(node.op, ast.Add):
                return BinaryOp("add", l, r)
            if isinstance(node.op, ast.Sub):
                return BinaryOp("sub", l, r)
            if isinstance(node.op, ast.Mult):
                return BinaryOp("mul", l, r)
            if isinstance(node.op, ast.Div):
                return BinaryOp("div", l, r)
            if isinstance(node.op, ast.Pow):
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                    return Pow(l, Fraction(node.right.value).limit_denominator(12))
                raise ValueError("Non-constant exponent")
            raise ValueError("Unsupported binary op")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            fn = node.func.id
            if fn in ("sin", "cos", "exp", "log", "sqrt"):
                return UnaryOp(fn, _conv(node.args[0]))
            raise ValueError(f"Unsupported function {fn}")
        raise ValueError(f"Disallowed AST node {type(node).__name__}")

    try:
        expr = _conv(tree)
        infer_dim(expr)
        return expr
    except Exception:
        return None


class OllamaProposer:
    """Optional offline local LLM proposer (e.g. qwen2.5-math:7b via Ollama) with deterministic fallback."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5-math:7b",
        *,
        timeout: float = 4.0,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout = float(timeout)
        self.fallback = EnumerativeProposer()

    def build_prompt(
        self,
        X_obs: np.ndarray,
        y_obs: np.ndarray,
        var_specs: Sequence[VarSpec],
        target_dim: Dimension,
        counterexamples: Sequence[dict[str, Any]] = (),
    ) -> str:
        vars_desc = ", ".join(f"{v.name}: [{v.dim.pretty()}]" for v in var_specs)
        rows = [
            f"({', '.join(f'{float(x):.4g}' for x in row)}) -> {float(y):.5g}"
            for row, y in zip(X_obs[:8], y_obs[:8])
        ]
        ce_txt = json.dumps(list(counterexamples)[:5], ensure_ascii=False) if counterexamples else "none"
        return (
            f"Variables: {vars_desc}\n"
            f"Target dimension: [{target_dim.pretty()}]\n"
            f"Sample observations:\n" + "\n".join(rows) + "\n"
            f"Falsified counterexamples to avoid: {ce_txt}\n"
            "Propose up to 16 dimensionally consistent Python math expressions (one per line, using +, -, *, /, **, sin, cos, exp, log, sqrt, pi)."
        )

    def propose(
        self,
        X_obs: np.ndarray,
        y_obs: np.ndarray,
        var_specs: Sequence[VarSpec],
        target_dim: Dimension,
        *,
        concepts: Sequence[Any] = (),
        counterexamples: Sequence[dict[str, Any]] = (),
    ) -> list[Expr]:
        prompt = self.build_prompt(X_obs, y_obs, var_specs, target_dim, counterexamples)
        candidates: list[Expr] = []
        try:
            payload = json.dumps(
                {"model": self.model, "prompt": prompt, "stream": False}
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{self.endpoint}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw = str(data.get("response", ""))
                for line in raw.splitlines():
                    cleaned = line.strip().lstrip("-*0123456789. ").strip("`")
                    if not cleaned:
                        continue
                    ex = parse_safe_expr(cleaned, var_specs)
                    if ex is not None and infer_dim(ex) == target_dim:
                        candidates.append(ex)
                        if len(candidates) >= 16:
                            break
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass

        if not candidates:
            return self.fallback.propose(
                X_obs, var_specs, target_dim, concepts=concepts, counterexamples=counterexamples
            )
        return candidates
