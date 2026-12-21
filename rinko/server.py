"""Local-only workbench. Sessions live in this process and are never uploaded."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from threading import Lock, Timer
from collections import OrderedDict
import secrets, json, webbrowser, copy
from .core import Rinko, MODELS, TASKS, native


class Lab:
    def __init__(self):
        self.runs = OrderedDict()
        self.lock = Lock()

    def run(self, d):
        name, task, seed = d["model"], d["task"], d["seed"]
        if (
            name not in MODELS
            or task not in TASKS
            or type(seed) != int
            or not 0 <= seed < 2**31
        ):
            raise ValueError("请检查配置")
        session = d.get("session")
        with self.lock:
            if not session:
                session = secrets.token_hex(16)
                agent = Rinko(name)
            else:
                if session not in self.runs:
                    raise ValueError("会话已过期，请开始新实验")
                old, previous = self.runs[session]
                if previous != task or name != old.model or old.round != d.get("round"):
                    raise ValueError("请刷新页面重新开始")
                agent = copy.deepcopy(old)
            report = agent.demo(seed, task)
            answer = json.dumps(
                dict(session=session, result=report), default=native, allow_nan=False
            ).encode()
            self.runs[session] = (agent, task)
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

    def reply(self, body, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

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
        types = {
            "/": ("index.html", "text/html"),
            "/ui.js": ("ui.js", "text/javascript"),
            "/ui.css": ("ui.css", "text/css"),
            "/icon.svg": ("icon.svg", "image/svg+xml"),
        }
        if path not in types:
            return self.send_error(404)
        fn, mime = types[path]
        self.reply(files("rinko").joinpath("web").joinpath(fn).read_bytes(), mime)

    def do_POST(self):
        if not self.local() or self.headers.get_content_type() != "application/json":
            return self.send_error(403)
        if self.path != "/run":
            return self.send_error(404)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 2048:
                return self.send_error(413)
            req = json.loads(self.rfile.read(n))
            body = self.server.lab.run(req)
        except (ValueError, KeyError, TypeError) as e:
            return self.reply(json.dumps(dict(error=str(e))).encode(), status=400)
        self.reply(body)


def server(port=0):
    http = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    http.lab = Lab()
    return http


def serve(port=0, open_browser=True):
    with server(port) as http:
        url = f"http://127.0.0.1:{http.server_port}/"
        print("Rinko | " + url + " | Ctrl+C to stop", flush=True)
        if open_browser:
            Timer(0.4, webbrowser.open, args=[url]).start()
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
