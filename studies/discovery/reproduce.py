"""Recompute new files; compare time-independent program decisions and proof records."""

import gzip, json, subprocess, sys
from pathlib import Path
from .study import ROOT


def strip(x):
    if isinstance(x, dict):
        return {
            k: strip(v)
            for k, v in x.items()
            if k not in ("cost", "ms", "fit_ms", "run_ms")
        }
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def check_delivery():
    import hashlib

    root = ROOT.parents[1]
    for name, expected in json.loads((ROOT / "delivery.json").read_bytes()).items():
        raw = (root / name).read_bytes()
        if not name.endswith(".gz"):
            raw = raw.replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Study file differs from delivery: {name}")


def main():
    if not __debug__:
        raise RuntimeError("Reproduce without -O so evidence checks remain enabled.")
    check_delivery()
    for name, a, b in [
        ("study", "results", "replay"),
        ("followup", "followup", "followup-replay"),
        ("inspection", "inspection", "inspection-replay"),
    ]:
        subprocess.run(
            [sys.executable, "-B", "-m", "studies.discovery." + name], check=True
        )

        def load(p):
            with gzip.open(ROOT / (p + ".json.gz"), "rt", encoding="utf8") as f:
                return json.load(f)

        aa = load(a)
        bb = load(b)
        assert len(aa) == len(bb)
        for x, y in zip(aa, bb):
            assert strip(x) == strip(y), (x["group"], x["mode"])
        print("MATCH", a, sum(len(x["rows"]) for x in aa), flush=True)


if __name__ == "__main__":
    main()
