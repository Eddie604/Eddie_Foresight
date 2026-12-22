import argparse, json
from . import Rinko
from .core import MODELS, native


def main():
    ap = argparse.ArgumentParser(
        prog="rinko", description="凛子 Rinko · Eddie Foresight"
    )
    ap.add_argument("--model", choices=MODELS, default="tri")
    choices = ap.add_mutually_exclusive_group()
    choices.add_argument("--pipe", action="store_true")
    choices.add_argument("--ui", action="store_true")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--path", type=int, choices=range(3), default=0)
    ap.add_argument("--generation", type=int, choices=range(17), default=16)
    ap.add_argument("--prior", action="store_true")
    ap.add_argument("--seed", type=int, default=727)
    a = ap.parse_args()
    if a.ui:
        from .server import serve

        return serve(a.port, not a.no_browser)
    o = Rinko(a.model, a.path, a.generation, a.prior)

    def send(obj):
        print(
            json.dumps(obj, ensure_ascii=True, default=native, allow_nan=False),
            flush=True,
        )

    if not a.pipe:
        return send(o.demo(a.seed))

    def observe(z, cost):
        send(dict(ask=z, price=cost))
        return json.loads(input())

    def targets(left, seen):
        send(dict(ready=True, credits_left=left))
        return json.loads(input())

    while True:
        try:
            d = json.loads(input())
        except EOFError:
            return
        send(o.solve(d["axes"], d["initial"], observe, targets))


if __name__ == "__main__":
    main()
