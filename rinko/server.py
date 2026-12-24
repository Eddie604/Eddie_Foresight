"""Local-only workbench. Sessions live in this process and are never uploaded."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from threading import Lock, Timer
from collections import OrderedDict
from pathlib import Path
import secrets
import json
import webbrowser
import copy
from . import Rinko
from .core import MODELS, TASKS, native
from .snapshots import bank


MODEL_META = [
    {
        "id": "tri",
        "name": "Triad · 在线构造",
        "short": "Triad",
        "summary": "在线构造三值坐标与组合评分项，结合残留拟合与保留实验更新评价权重。",
        "default": True,
    },
    {
        "id": "probe",
        "name": "Probe · 分歧实验",
        "short": "Probe",
        "summary": "在冻结表示之间探测高分歧点，按信息价值与预算决定是否购买验证标签。",
        "default": False,
    },
    {
        "id": "court",
        "name": "Court · 表示选择",
        "short": "Court",
        "summary": "基于反例覆盖构造新二进制坐标，并以延迟审核阈值决定是否切换表示。",
        "default": False,
    },
    {
        "id": "kernel",
        "name": "Kernel · 核预测",
        "short": "Kernel",
        "summary": "在坐标投影后验上构造正定核模型，结合条件方差选择观测。",
        "default": False,
    },
    {
        "id": "rules",
        "name": "Rules · 规则搜索",
        "short": "Rules",
        "summary": "在固定语法规则库上评分与加权平均；首次启动会构建约 80 MiB 只读规则表。",
        "default": False,
    },
    {
        "id": "transplant",
        "name": "Transplant · 冻结迁移",
        "short": "Transplant",
        "summary": "加载源训练路径（路径 0–2、代数 0–16）的冻结评分程序进行评估。",
        "default": False,
    },
]

TASK_META = [
    {
        "id": "boundary",
        "name": "边界判断",
        "formula": "int(x[3] + x[2] > x[4] or x[0] > x[6])",
        "summary": "比较局部三值坐标和与绑定轴大小关系（演示模拟任务）。",
        "demo_only": True,
    },
    {
        "id": "switch",
        "name": "条件切换",
        "formula": "int(x[1] > x[5] if x[0] == x[6] else x[2] != x[7])",
        "summary": "依据绑定轴是否相等在两条不同判定规则之间切换（演示模拟任务）。",
        "demo_only": True,
    },
    {
        "id": "pair",
        "name": "三值组合",
        "formula": "int((x[0] + x[3] + x[6]) % 3 == x[1])",
        "summary": "检验多轴三值模 3 和与第二坐标的同余关系（演示模拟任务）。",
        "demo_only": True,
    },
]

TEXT_MIME = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
    ".svg": "image/svg+xml",
    ".json": "application/json",
    ".webmanifest": "application/json",
}

BIN_MIME = {
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


class Lab:
    def __init__(self):
        self.runs = OrderedDict()
        self.lock = Lock()

    def run(self, d):
        name, task, seed = d["model"], d["task"], d["seed"]
        path = d.get("path", 0)
        generation = d.get("generation", 16)
        prior = d.get("prior", False)
        if (
            name not in MODELS
            or task not in TASKS
            or type(seed) is not int
            or not 0 <= seed < 2**31
            or type(path) is not int
            or path not in range(3)
            or type(generation) is not int
            or generation not in range(17)
            or type(prior) is not bool
        ):
            raise ValueError("请检查配置")
        if name != "transplant":
            path, generation, prior = 0, 16, False
        session = d.get("session")
        with self.lock:
            if not session:
                session = secrets.token_hex(16)
                agent = Rinko(name, path, generation, prior)
            else:
                if session not in self.runs:
                    raise ValueError("会话已过期，请开始新实验")
                old, previous, old_path, old_gen, old_prior = self.runs[session]
                if (
                    previous != task
                    or name != old.model
                    or old.round != d.get("round")
                    or old_path != path
                    or old_gen != generation
                    or old_prior != prior
                ):
                    raise ValueError("请刷新页面重新开始")
                agent = copy.deepcopy(old)
            report = agent.demo(seed, task)
            answer = json.dumps(
                dict(session=session, result=report), default=native, allow_nan=False
            ).encode()
            self.runs[session] = (agent, task, path, generation, prior)
            self.runs.move_to_end(session)
            if len(self.runs) > 12:
                self.runs.popitem(last=False)
            return answer


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def local(self):
        host = self.headers.get("Host")
        if host not in (
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        ):
            return False
        return self.headers.get("Origin") in (None, "http://" + host)

    def reply(self, body, mime="application/json", status=200, binary=False):
        self.send_response(status)
        content_type = mime if binary else f"{mime}; charset=utf-8"
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; worker-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _read_research_text(self, filename):
        try:
            target = files("research").joinpath(filename)
            return target.read_text(encoding="utf-8")
        except Exception:
            return None

    def _serve_web(self, path):
        if path == "/":
            parts = ["index.html"]
        else:
            raw = path.lstrip("/")
            if not raw or "\\" in raw:
                return self.send_error(404)
            parts = raw.split("/")
            if any(p in ("", ".", "..") for p in parts):
                return self.send_error(404)
        try:
            target = files("rinko").joinpath("web", *parts)
            if not target.is_file():
                return self.send_error(404)
            data = target.read_bytes()
        except Exception:
            return self.send_error(404)
        name = parts[-1].lower()
        dot = name.rfind(".")
        ext = name[dot:] if dot != -1 else ""
        if ext in BIN_MIME:
            return self.reply(data, BIN_MIME[ext], binary=True)
        if ext in TEXT_MIME:
            return self.reply(data, TEXT_MIME[ext], binary=False)
        return self.reply(data, "application/octet-stream", binary=True)

    def do_GET(self):
        if not self.local():
            return self.send_error(403)
        path = self.path.split("?")[0]
        if path == "/identity":
            return self.reply(json.dumps(Rinko().memory["agent"]).encode())
        if path == "/review":
            return self.reply(
                files("research").joinpath("实验复核.html").read_bytes(), "text/html"
            )
        if path == "/api/meta":
            payload = {
                "agent": Rinko().memory["agent"],
                "project": "Foresight",
                "architecture": "Triad",
                "credits_budget": Rinko.credits,
                "initial_samples": 16,
                "target_samples": 96,
                "bound_axes": [0, 6],
                "models": MODEL_META,
                "tasks": TASK_META,
                "snapshots": bank,
            }
            return self.reply(json.dumps(payload, ensure_ascii=False).encode())
        if path == "/api/research-report":
            report_md = self._read_research_text("Foresight-自主认知闭环与成本边界.md")
            readme_md = self._read_research_text("README.md")
            payload = {
                "title": "自主认知闭环与成本边界",
                "available": report_md is not None,
                "markdown": report_md
                or "当前运行包未附带完整研究报告 Markdown 文件，请查看原始仓库 `research/` 目录或打开 `/review` 实验复核。",
                "readme": readme_md or "",
            }
            return self.reply(json.dumps(payload, ensure_ascii=False).encode())
        if path == "/api/science/presets":
            return self.reply(self.server.science_lab.presets())
        if path == "/api/science/library":
            return self.reply(self.server.science_lab.library_state())
        return self._serve_web(path)

    def do_POST(self):
        if not self.local() or self.headers.get_content_type() != "application/json":
            return self.send_error(403)
        path = self.path.split("?")[0]
        if path == "/run":
            max_len = 2048
        elif path == "/api/cognition":
            max_len = 12 * 1024 * 1024
        elif path.startswith("/api/science/"):
            max_len = 262144
        else:
            return self.send_error(404)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= max_len:
                return self.send_error(413)
            req = json.loads(self.rfile.read(n))
            if path == "/run":
                body = self.server.lab.run(req)
            elif path == "/api/cognition":
                if not isinstance(req, dict):
                    raise ValueError("Expected an object")
                result = self.server.desk.ask(req["message"], req.get("history", []))
                body = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
            elif path == "/api/science/theorize":
                body = self.server.science_lab.theorize(req)
            elif path == "/api/science/prove":
                body = self.server.science_lab.prove(req)
            elif path == "/api/science/consolidate":
                body = self.server.science_lab.consolidate()
            elif path == "/api/science/library/import":
                body = self.server.science_lab.import_library(req)
            elif path == "/api/science/library/reset":
                body = self.server.science_lab.reset_library()
            else:
                return self.send_error(404)
        except (ValueError, KeyError, TypeError, RecursionError, json.JSONDecodeError) as e:
            return self.reply(json.dumps(dict(error=str(e))).encode(), status=400)
        self.reply(body)


class ScienceLab:
    """Local-only Rinko v3 science workbench state and API handler."""

    def __init__(self, library_path: str | Path | None = ".rinko_science_library.json"):
        self.lock = Lock()
        self.library_path = Path(library_path) if library_path else None
        self._engine = None

    @property
    def engine(self):
        if self._engine is None:
            from .science import ScienceEngine

            self._engine = ScienceEngine(library_path=self.library_path)
        return self._engine

    def presets(self) -> bytes:
        from .science import FEYNMAN_BENCHMARKS, MATH_PRESETS

        payload = {
            "physics": [
                {
                    "id": b.id,
                    "name": b.name,
                    "true_formula": b.true_formula,
                    "target_dim": b.target_dim.pretty(),
                    "variables": [
                        {"name": v.name, "dim": v.dim.pretty()} for v in b.var_specs
                    ],
                }
                for b in FEYNMAN_BENCHMARKS
            ],
            "math": MATH_PRESETS,
        }
        return json.dumps(payload, ensure_ascii=False).encode()

    def library_state(self) -> bytes:
        with self.lock:
            return self.engine.dump().encode("utf-8")

    def theorize(self, d: dict) -> bytes:
        import numpy as np
        from .science import (
            FEYNMAN_MAP,
            Dimension,
            VarSpec,
            compare_active_vs_uniform,
            run_blind_transfer_study,
            run_earth_to_mars_demo,
            run_missing_constant_demo,
            run_pendulum_ode_demo,
            sample_benchmark_data,
        )

        mode = str(d.get("mode", "feynman"))
        seed = int(d.get("seed", 727))
        noise_std = float(d.get("noise_std") or 0.0) if "noise_std" in d else 0.01

        with self.lock:
            if mode == "feynman":
                pid = str(d.get("preset_id", "pendulum_t"))
                if pid not in FEYNMAN_MAP:
                    raise ValueError(f"Unknown physics preset: {pid}")
                bench = FEYNMAN_MAP[pid]
                X, y = sample_benchmark_data(
                    bench,
                    n_samples=int(d.get("n_samples", 32)),
                    noise_std=noise_std,
                    seed=seed,
                )
                from .science.confirmation import partition

                # The preset declares relative measurement noise. Estimate its
                # scale only on fit rows, never from the reserved responses.
                fit = partition(X, y, "iid")[2]
                sigma = noise_std * max(1.0e-6, float(np.std(y[fit])))
                record = bool(d.get("record_to_library", False))
                audit_x, audit_y = (
                    sample_benchmark_data(
                        bench, n_samples=64, noise_std=noise_std, seed=seed + 100003
                    )
                    if record
                    else (None, None)
                )
                res = self.engine.theorize(
                    X,
                    y,
                    bench.var_specs,
                    bench.target_dim,
                    noise_std=sigma,
                    X_ood=audit_x,
                    y_ood=audit_y,
                    task_name=bench.id,
                    record_to_library=record,
                )
                out = {
                    "mode": mode,
                    "preset": {
                        "id": bench.id,
                        "name": bench.name,
                        "true_formula": bench.true_formula,
                    },
                    "result": res.to_dict(),
                }
            elif mode == "missing_constant":
                out = {"mode": mode, "result": run_missing_constant_demo()}
            elif mode == "pendulum_ode":
                out = {
                    "mode": mode,
                    "result": run_pendulum_ode_demo(noise_std=noise_std, seed=seed),
                }
            elif mode == "active_vs_uniform":
                out = {
                    "mode": mode,
                    "result": compare_active_vs_uniform(
                        seed=seed, noise_std=max(0.005, noise_std)
                    ),
                }
            elif mode == "earth_to_mars":
                out = {"mode": mode, "result": run_earth_to_mars_demo(seed=seed)}
            elif mode == "blind_transfer":
                out = {"mode": mode, "result": run_blind_transfer_study(seed=seed)}
            elif mode == "evolution_eval":
                out = {
                    "mode": mode,
                    "result": self.engine.evaluate_evolution(seed=seed),
                }
            elif mode == "curiosity_agenda":
                out = {
                    "mode": mode,
                    "result": {"questions": self.engine.propose_questions()},
                }
            elif mode == "custom":
                var_specs = [VarSpec.from_dict(v) for v in d["var_specs"]]
                target_dim = Dimension.parse(d.get("target_dim", "1"))
                X = np.asarray(d["X"], dtype=float)
                y = np.asarray(d["y"], dtype=float)
                res = self.engine.theorize(
                    X,
                    y,
                    var_specs,
                    target_dim,
                    noise_std=d.get("noise_std"),
                    task_name=d.get("task_name"),
                    sampling=d.get("sampling", "iid"),
                    X_ood=d.get("X_ood"),
                    y_ood=d.get("y_ood"),
                    record_to_library=bool(d.get("record_to_library", False)),
                )
                out = {"mode": mode, "result": res.to_dict()}
            else:
                raise ValueError(f"Unknown theorize mode: {mode!r}")
            return json.dumps(out, ensure_ascii=False, default=native, allow_nan=False).encode()

    def prove(self, d: dict) -> bytes:
        from .science.math_engine import parse_exact_sequence

        with self.lock:
            if "sequence" in d:
                seq = parse_exact_sequence(d["sequence"])
                start_n = d.get("start_n", 1)
                if isinstance(start_n, bool) or not isinstance(start_n, int):
                    raise ValueError("start_n must be an integer")
                res = self.engine.prove(seq, start_n=start_n, name=str(d.get("name", "a(n)")))
            elif "power" in d:
                pwr = d["power"]
                if isinstance(pwr, bool) or not isinstance(pwr, int):
                    raise ValueError("power must be an exact integer")
                res = self.engine.prove(pwr)
            else:
                pid = str(d.get("preset_id", "sum_squares"))
                res = self.engine.prove(pid)
            return json.dumps({"result": res}, ensure_ascii=False, allow_nan=False).encode()

    def consolidate(self) -> bytes:
        with self.lock:
            admitted = self.engine.consolidate_library()
            lib_obj = json.loads(self.engine.dump())
            return json.dumps({"admitted": admitted, "library": lib_obj}, ensure_ascii=False).encode()

    def import_library(self, d: dict) -> bytes:
        from .science.library import MAX_IMPORT_BYTES, ScienceLibrary

        with self.lock:
            if isinstance(d, dict) and "schema" in d:
                raw_bytes = json.dumps(d, ensure_ascii=False).encode("utf-8")
                if len(raw_bytes) > MAX_IMPORT_BYTES:
                    raise ValueError(f"Library import exceeds {MAX_IMPORT_BYTES} bytes")
                lib = ScienceLibrary.from_dict(d)
                self.engine.library = lib
                self.engine._persist()
            elif isinstance(d, dict) and isinstance(d.get("json_text"), str):
                self.engine.restore(d["json_text"])
            else:
                raise ValueError("Expected exported library JSON object with 'schema'")
            return self.engine.dump().encode("utf-8")

    def reset_library(self) -> bytes:
        from .science import ScienceLibrary

        with self.lock:
            self.engine.library = ScienceLibrary()
            if self.library_path and self.library_path.is_file():
                self.library_path.unlink()
            return self.engine.dump().encode("utf-8")


def server(port=0, science_library_path=".rinko_science_library.json", *, planner="off"):
    http = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    from .cognition import ResearchDesk

    path = Path(science_library_path).with_suffix(".cognition.local.json") if science_library_path else None
    http.desk = ResearchDesk(path, planner=planner)
    http.lab = Lab()
    http.science_lab = ScienceLab(library_path=science_library_path)
    return http


def serve(port=0, open_browser=True):
    with server(port, planner="auto") as http:
        url = f"http://127.0.0.1:{http.server_port}/"
        print("Rinko | " + url + " | Ctrl+C to stop", flush=True)
        if open_browser:
            Timer(0.4, webbrowser.open, args=[url]).start()
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
