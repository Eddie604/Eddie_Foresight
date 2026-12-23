"""Rebuild a standalone Chinese report using unrounded models from the first run."""

from dynamics import *
from controls import MAPS, sequence
from formulas import CASES, sp
import hashlib

root = Path(__file__).resolve().parent


def read(f):
    return [
        json.loads(v)
        for v in (root / "first" / (f + ".jsonl")).read_text().splitlines()
    ]


def chart_ode(r):
    f, h, x, alt, degree, d = SYSTEMS[r["system"]]
    x, alt = r["initial"], r["other"]
    d = d or len(x)
    truth = solve(f, x, h, N + H)[:, :d]
    other = solve(f, alt, h, 2 + H)[:, :d]
    u = truth[:N]
    i = list(SYSTEMS).index(r["system"])
    u = u + np.random.default_rng([881, i, r["trial"]]).normal(size=u.shape) * r[
        "noise"
    ] * u.std(0)
    m = r["model"]
    out = []
    for s, target, key in [
        (u[-2:], truth[N:], "future"),
        (other[:2], other[2:], "transfer"),
    ]:
        p = sd.simulate(m, s, np.full(H + 1, h))["rows"]
        assert len(p) == r[key]["completed"]
        if len(p) == H:
            np.testing.assert_allclose(
                error(p, target, truth[:N].std(0)), r[key]["200"], rtol=1e-7, atol=1e-10
            )
        out.append([target[:, 0].round(7).tolist(), [round(q[0], 7) for q in p]])
    c = r.get("coeff")

    def show(d):
        return "  ".join(f"{k} {q:+.6g}" for k, q in d.items() if abs(q) >= 1e-4)

    if c:
        eq = "原坐标系数表 · 小于 0.0001 的项仅在此处省略\n" + "\n".join(
            f"{j + 1}  {show(q)}" for j, q in enumerate(c["estimated"])
        )
    else:
        eq = "\n".join(
            [
                m["object"]["expression"],
                *[k + " = " + v for k, v in m["equations"].items()],
                str(m["object"]["coordinates"]),
                m["object"]["clock"],
            ]
        )
    return dict(
        s=r["system"],
        t=r["trial"],
        n=r["noise"],
        dt=h,
        order=r["order"],
        trueorder=r["true_order"],
        ms=r["fit_ms"],
        sim=r["forecast_ms"],
        field=r.get("field"),
        a=r["future"]["200"],
        b=r["transfer"]["200"],
        c=c["passed"] if c else None,
        eq=eq,
        curves=out,
    )


def assemble():
    ode = [chart_ode(r) for r in read("ode")]
    static = [
        dict(
            s=r["name"],
            t=r["truth"],
            n=r["noise"],
            e=r["engine"],
            ms=r["ms"],
            a=r["inside"]["nrmse"],
            b=r["outside"]["nrmse"],
            eq=r["formula"],
            c=r["structure_pass"],
            ok=r["claimed"],
        )
        for r in read("synthetic")
    ]
    obs = {d["name"]: d for d in json.loads((root / "observed.json").read_text())}
    real = [
        dict(
            s=r["name"],
            sp=r["split"],
            e=r["engine"],
            ms=r["ms"],
            a=r["test"]["nrmse"],
            base=r["poly3"]["nrmse"],
            eq=r["formula"],
            idx=r["test_ids"],
            pred=r["test"]["pred"],
            ok=r["claimed"],
        )
        for r in read("observed")
    ]
    maps = []
    for r in read("maps"):
        f, x, y = MAPS[r["system"]]
        t = sequence(f, y, 200)[1:]
        p = r["transfer"]["rows"]
        maps.append(
            dict(
                s=r["system"],
                n=r["noise"],
                ms=r["ms"],
                one=r["one_step"],
                h=r["transfer"]["prefix_ok"],
                eq="\n".join(x["formula"] for x in r["models"]),
                curves=[t[:, 0].round(8).tolist(), [q[0] for q in p]],
            )
        )
    return dict(ode=ode, static=static, obs=obs, real=real, maps=maps)


if __name__ == "__main__":
    data = assemble()
    text = (
        (root / "template.html")
        .read_text()
        .replace(
            "__DATA__",
            json.dumps(
                data, ensure_ascii=False, allow_nan=False, default=native
            ).replace("</", "<\\/"),
        )
    )
    Path(sys.argv[1]).write_text(text)
