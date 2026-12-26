"""Local dialogue controller. All actions work on bounded data, never execute user source."""

import json
import copy
import os
import re
import threading
import unicodedata
from pathlib import Path
from time import perf_counter

import numpy as np
from .utterance import encode, infer
from .workbench import apply, explore, formula, render, solve, neural_readout

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
PAIRS = re.compile(r"\(\s*(" + NUMBER + r")\s*[,;]\s*(" + NUMBER + r")\s*\)")
SIM = {
    "pendulum": (
        "小角度单摆",
        "摆长 m",
        "周期 s",
        lambda x: 2 * np.pi * np.sqrt(x / 9.81),
    ),
    "spring": ("理想弹簧", "伸长量 m", "弹力大小 N", lambda x: 12 * x),
    "fall": ("静止释放的自由落体", "时间 s", "位移 m", lambda x: 4.905 * x * x),
}


class ResearchDesk:
    def __init__(self, path=None, *, planner="off",adaptive=True):
        self.adaptive=bool(adaptive)
        from .local_language import select

        self.planner = select(planner)
        self.lock = threading.Lock()
        self.path = Path(path) if path else None
        self.bank = {}
        self.context = {}
        from .records import Notebook

        self.notebook = Notebook(self.path)
        if self.path and self.path.exists():
            self.bank = json.loads(self.path.read_text(encoding="utf8"))

    def _commit(self, bank):
        if self.path:
            tmp = self.path.with_suffix(".pending")
            tmp.write_text(json.dumps(bank, allow_nan=False), encoding="utf8")
            os.replace(tmp, self.path)
        self.bank = bank

    def investigate(self, x, y, **options):
        """Use an isolated memory for controls and explicit memory overrides."""
        from .revision import run
        from .records import fingerprint

        persist = options.get("arm", "guarded") == "guarded" and "memory" not in options
        if persist:
            with self.lock:
                options["memory"] = copy.deepcopy(self.bank.get("productions", {}))
        state = run(x, y, **options)
        if persist and state["queries"] and not state.get("pending"):
            with self.lock:
                state["memory_saved"] = self._save_productions(
                    state, fingerprint(options["memory"])
                )
        return state

    def _save_productions(self, state, base):
        from .records import fingerprint

        if fingerprint(self.bank.get("productions", {})) != base:
            return False
        self._commit(dict(self.bank, productions=copy.deepcopy(state["memory"])))
        return True

    def induce(self, x, y, **options):
        """Explicit intervention interface. No oracle is inferred from a table."""
        with self.lock:
            return self._induce(x, y, **options)

    def _induce(self, x, y, **options):
        from .induction import evolve
        from .cost import timed

        library = self.bank.get("generators", [])
        options.setdefault("memory", library)
        model = timed("induction", evolve, x, y, **options)
        if model["decision"] == "accepted":
            r = model["rule"]
            library = [old for old in library if old != r] + [r]
            self._commit(dict(self.bank, generators=library[-12:]))
        return model

    def review_induced(self, model, x, y):
        """Audit new labels with both versions frozen and exclude a losing rule."""
        with self.lock:
            return self._review_induced(model, x, y)

    def _review_induced(self, model, x, y):
        from .revocation import review

        selected = review(model, x, y)
        bank = dict(self.bank)
        bank["generator_reviews"] = (
            bank.get("generator_reviews", []) + [selected["review"]]
        )[-64:]
        if selected["decision"] == "withdrawn":
            bank["generators"] = [
                r for r in bank.get("generators", []) if r != selected["retired"]
            ]
        self._commit(bank)
        return selected

    def ask(self, message, history=()):
        from .observations import MAX_CHARS

        if not isinstance(message, str) or not 0 < len(message.strip()) <= MAX_CHARS:
            raise ValueError(
                "研究问题和数据合计应为 1 到 200 万个字符。没有截取部分数据。"
            )
        if (
            not isinstance(history, (tuple, list))
            or len(history) > 16
            or any(
                not isinstance(i, dict) or not isinstance(i.get("text"), str)
                for i in history
            )
        ):
            raise ValueError("无效的会话记录。")
        with self.lock:
            start = perf_counter()
            from .inquiry import respond

            from .cost import meter

            with meter() as costs:
                answer = respond(
                    self,
                    unicodedata.normalize("NFKC", message).replace("−", "-"),
                    history,
                )
            answer["metrics"].update(costs)
            answer["metrics"]["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)
            return answer

    def _legacy(self, m, history):
        prev = next(
            (i["text"] for i in reversed(history) if i.get("role") == "user"), ""
        )
        ref = next(
            (
                self.context[i["text"]]
                for i in reversed(history)
                if i.get("role") == "assistant" and i["text"] in self.context
            ),
            None,
        )
        kind, confidence = infer(m, prev)
        points = PAIRS.findall(m)
        numbers = re.findall(NUMBER, m)
        if points and len(points) < 5:
            raise ValueError("拟合公式至少需要五组观测。")
        if len(points) >= 5:
            kind = "samples"
        elif len(numbers) >= 5 and re.search(r"数列|序列|sequence", m, re.I):
            kind = "series"
        elif ref and re.search(r"(?:x|n)\s*=", m, re.I) and numbers:
            kind = "predict"
        metrics = {"confidence": round(confidence, 4)}
        steps = []
        evidence = {}

        def reply(answer):
            return dict(
                answer=answer,
                kind=kind,
                metrics=metrics,
                steps=steps,
                evidence=evidence,
            )

        if re.match(r"^(证明|验证恒等式|prove)\s*", m, re.I) and m.count("=") == 1:
            import ast
            from .science.math_engine import prove_algebraic_identity

            kind = "proof"
            metrics.clear()
            sides = (
                re.sub(r"^(证明|验证恒等式|prove)\s*", "", m, flags=re.I)
                .replace("^", "**")
                .split("=")
            )

            # Univariate, degree-bounded polynomials and rational identities only.
            def degree(node):
                if isinstance(node, ast.Name) and node.id == "x":
                    return 1
                if (
                    isinstance(node, ast.Constant)
                    and type(node.value) is int
                    and 0 <= node.value <= 999
                ):
                    return 0
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                    return degree(node.operand)
                if isinstance(node, ast.BinOp):
                    if (
                        isinstance(node.op, ast.Pow)
                        and isinstance(node.right, ast.Constant)
                        and type(node.right.value) is int
                        and 1 <= node.right.value <= 5
                    ):
                        return max(1, degree(node.left)) * node.right.value
                    if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                        return degree(node.left) + degree(node.right)
                raise ValueError("这里只支持关于 x 的短有理恒等式。")

            for side in sides:
                if len(side) > 60 or not re.fullmatch(r"[ x0-9()+*/-]+", side):
                    raise ValueError("例如，证明 (x^2-1)/(x-1) = x+1")
                try:
                    if (
                        side.count("**") > 3
                        or degree(ast.parse(side.strip(), mode="eval").body) > 10
                    ):
                        raise ValueError("表达式次数过高。")
                except SyntaxError as exc:
                    raise ValueError("请检查公式括号和运算符。") from exc
            cert = prove_algebraic_identity(*sides)
            evidence.update(
                verification=cert.status,
                precondition=cert.precondition,
                obligations=cert.to_dict()["obligations"],
            )
            steps.extend(["在化简前提取定义域", "检查等式和证明条件"])
            if cert.is_proved:
                return reply(
                    "恒等式成立。"
                    + ("条件为 " + cert.precondition if cert.precondition else "")
                )
            return reply("未得到有效证明。请检查定义域和等式。")
        if kind == "series" and not re.search(
            r"数列|递推|整数序列|下一项|sequence", m, re.I
        ):
            return reply(
                "我还不能确定要解释的变量。可以把现象和原始观测一起发来，我会先检查数据结构和可检验的关系。"
            )
        if kind == "memory":
            evidence["数值学习轮数"] = self.bank.get("feedback", {}).get("tick", 0)
            rows = self.bank.get("rows", [])
            evidence["programs"] = [render(r["code"]) for r in rows]
            evidence["rules"] = [" → ".join(r) for r in self.bank.get("rules", [])]
            return reply(
                f"本地保留了 {len(rows)} 个通过留出检查的公式结构和 {len(evidence['rules'])} 条可复用指令片段。系数会在每道题重新拟合。"
            )
        if kind in ("predict", "explain"):
            if not ref:
                return reply(
                    "当前对话没有可用的公式。先给我至少五组 (x,y) 观测，或让我研究单摆。"
                )
            tool, unit, summary = ref
            evidence.update(formula=formula(tool), verification=summary)
            if kind == "explain":
                steps.extend(
                    [
                        "根据观测预测程序指令",
                        "执行候选并拟合系数",
                        "用未参与拟合的数据检验一次",
                    ]
                )
                return reply(
                    f"我选中了 {formula(tool)}。{summary}。有限观测仍可能支持别的规律。"
                )
            if not numbers:
                return reply("请给出代入值，例如 x=8。")
            x = float(numbers[-1])
            if not np.isfinite(x) or abs(x) > 1e8 or (unit and x < 0):
                return reply("这个输入超出了当前研究范围。")
            y = float(apply(tool, x))
            if not np.isfinite(y):
                return reply("该点超出了公式的实数定义域。")
            evidence["prediction"] = y
            return reply(
                f"代入 x = {x:g}，模型给出 {y:.10g}{(' ' + unit) if unit else ''}。这是候选公式的预测。"
            )
        if kind == "hello":
            return reply(
                "我是凛子。给我一组观测或数列，我会尝试找出公式并检验它。也可以问我单摆、弹簧或自由落体的问题。"
            )
        if kind not in (*SIM, "series", "samples"):
            return reply(
                "我还无法可靠理解这个请求。可以试试「研究单摆周期与摆长的关系」或「寻找数列 1,4,9,16,25,36 的规律」。"
            )
        unit = ""
        label = "观测"
        if kind in SIM:
            label, x_name, unit, oracle = SIM[kind]
            x, y = explore(oracle, np.linspace(0.1, 1.9, 41))
            xx = np.array([0.235, 1.124, 2.13])
            yy = oracle(xx)
            steps.append("模拟实验中，用候选分歧和预测头选择四次追加测量")
            evidence["variables"] = dict(x=x_name, y=unit)
            label += "模拟"
        else:
            if kind == "series":
                if (
                    not 5 <= len(numbers) <= 32
                    or any(not re.fullmatch(r"-?\d{1,9}", n) for n in numbers)
                    or "/" in m
                ):
                    return reply(
                        "目前无法确认这些数字是否构成完整的整数数列。请说明数字代表的观测量和研究目标。"
                    )
                y = np.array([int(n) for n in numbers], float)
                x = np.arange(1, len(y) + 1, dtype=float)
                label = "数列（从第 1 项开始）"
            else:
                if not 5 <= len(points) <= 64:
                    return reply(
                        "请给出 5 到 64 组观测，例如 (0,1) (1,4) (2,9) (3,16) (4,25)。"
                    )
                x, y = np.array(points, float).T
            if (
                len(set(x)) != len(x)
                or not np.isfinite([x, y]).all()
                or max(abs(x)) > 1e8
                or max(abs(y)) > 1e12
            ):
                return reply("需要互不重复、有限且量级合适的横坐标和有限观测。")
            xx, yy = x[-2:], y[-2:]
            x, y = x[:-2], y[:-2]
            steps.append("按输入顺序留出最后两个点")
        # Independent diagnostic. Neither the holdout nor this prediction guides candidate choice.
        previous_tools = [row["code"] for row in self.bank.get("rows", [])]
        if previous_tools:
            pred = neural_readout(x, y, xx, previous_tools)
            base = neural_readout(x, y, xx, [])
            if np.isfinite(pred).all() and np.max(abs(pred)) < 1e100:
                evidence["历史工具预测误差"] = round(float(np.mean(abs(pred - yy))), 7)
                evidence["基础网络预测误差"] = round(float(np.mean(abs(base - yy))), 7)
                steps.append("用历史程序扩展隐藏层，在相同留出点比较平均绝对误差")
        from .feedback import trial, EXPERTS

        # Commit all numeric predictions before exposing the validation responses.
        panel = trial(x, y, self.bank.get("feedback"))
        target = re.search(r"(?:估计|估算|预测)\s*x\s*=\s*(" + NUMBER + ")", m, re.I)
        estimate = ""
        state, check = panel.observe(xx, yy)
        solves = sum(a.audit["solves"] for a in panel.models)
        if kind == "samples" and target:
            q = float(target.group(1))
            if not abs(q) <= 1e8:
                raise ValueError("预测坐标超出范围。")
            full = trial(np.r_[x, xx], np.r_[y, yy], self.bank.get("feedback"))
            solves += sum(a.audit["solves"] for a in full.models)
            value = float((np.asarray(state["weights"]) @ full.members([q]))[0])
            steps.append("完成验证后，用全部观测重拟合数值模型，估计指定坐标")
            evidence["numeric_estimate"] = value
            estimate = f"数值模型在 x={q:g} 时估计为 {value:.7g}，仅供参考。"
        audit = panel.models[-1].audit
        evidence["数值模型"] = {
            "留出均方根误差": check["rmse"],
            "各方法误差": dict(zip(EXPERTS, check["member_rmse"])),
            "本轮权重": panel.weights.tolist(),
            "下轮权重": state["weights"],
            "构造规则": audit["rules"],
            "学习规则": audit["update"],
            "下轮学习规则": audit["winner"],
        }
        metrics["kernel_solves"] = solves
        steps.append("比较三种数值预测，用留出误差更新下一轮权重")
        bank = copy.deepcopy(self.bank)
        bank["feedback"] = state
        r = solve(x, y, (xx, yy), bank=bank, language=encode(m, prev), cap=120)
        steps.extend(
            [
                "注意力编码观测并预测指令，和基础枚举交替搜索",
                "执行候选，拟合线性系数，独立检查一次",
            ]
        )
        metrics.update(queries=len(x) + len(xx), candidates=r["candidates"])
        evidence.update(
            observations=np.column_stack([x, y]).round(8).tolist(),
            proposals=r["top"],
            counterexample=r["counterexample"],
        )
        tool = r["tool"]
        if not r["passed"]:
            if tool:
                evidence["formula"] = formula(tool)
            evidence["verification"] = "未通过或训练拟合不足"
            self._commit(bank)
            return reply(
                estimate
                + f"在 {r['candidates']} 个候选内未找到通过检验的公式。我没有把这次结果写入工具库。"
            )
        evidence["formula"] = formula(tool)
        evidence["holdout"] = np.column_stack([xx, yy]).round(8).tolist()
        summary = f"{len(xx)} 个留出点通过数值检验，尚无全域证明"
        if kind == "series":
            from .science.math_engine import discover_and_prove_sequence

            seq = discover_and_prove_sequence([int(n) for n in numbers])
            evidence["exact_check"] = seq["certificate"]["status"]
            evidence["independent_conjecture"] = seq.get("conjecture")
            steps.append("另用原有精确数列引擎归纳整组数据")
        if kind in SIM:
            from .science.physics import discover_power_law
            from .science.units import VarSpec, LENGTH, TIME, FORCE

            # Independent dimensional check with explicit instrument units.
            dx, dy = {
                "pendulum": (LENGTH, TIME),
                "fall": (TIME, LENGTH),
                "spring": (LENGTH, FORCE),
            }[kind]
            check = discover_power_law(x[:, None], y, [VarSpec("x", dx)], dy)
            evidence["dimensional_status"] = check.status
            if check.status == "MISSING_CONSTANT":
                summary += "。带单位的物理定律还需要额外的有量纲常数"
        evidence["verification"] = summary
        evidence["tool"] = render(tool["code"])
        self._commit(bank)
        result = reply(
            estimate
            + f"{label}支持 y = {formula(tool)}。{summary}。可以继续问我「x=8 时是多少」。"
        )
        self.context[result["answer"]] = (tool, unit, summary)
        if len(self.context) > 48:
            self.context.pop(next(iter(self.context)))
        return result
