"""Read observations before routing intent. Only user text can supply measurements."""

from dataclasses import dataclass
import json
import re

import numpy as np

MAX_CHARS = 2_000_000
NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
VALUE = re.compile(NUM)
SEP = re.compile(r"[,;|、\s]+")
CELL = re.compile(rf"([^\W\d]\w{{0,30}})\s*[:=]\s*({NUM})(?![\w.])")
ROW = re.compile(r"[\[(]([^\[\]()\n]+)[])]")
VECTOR = re.compile(r"(?<!\w)([^\W\d]\w{0,30})\s*[:=]\s*\[([^\[\]]+)\]")
CLOCK = re.compile(
    r"^(?:t|time|timestamp|时刻|时间戳?|秒|时间点|采样时间)(?:$|[\s_(/\[])", re.I
)
TEMPORAL = re.compile(
    r"时间|时序|动力学|轨迹|演化|动态|振动|振荡|演变|未来|预测下一步|微分|采样|周期|滞后|time[ -]?series|dynam|trajectory|forecast|oscillat|tempor|t\s*,\s*x",
    re.I,
)
INTEGER_TASK = re.compile(r"数列|整数序列|整数列|sequence|递推|下一项", re.I)


@dataclass
class Observations:
    goal: str
    names: list[str]
    data: np.ndarray
    layout: str
    explicit_names: bool


def _table(goal, names, rows, layout):
    if not rows:
        raise ValueError("观测为空。")
    d = len(rows[0])
    if not 1 <= d <= 32 or len(rows) > 100000 or len(rows) * d > 500000:
        raise ValueError("单次支持 1–32 列、最多 10 万行及 50 万个数值，未截取数据。")
    for i, row in enumerate(rows, 1):
        if len(row) != d:
            raise ValueError(
                f"第 {i} 条记录有 {len(row)} 列，首条有 {d} 列。请核对缺失值。"
            )
    try:
        data = np.asarray(rows, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("观测中含非数值或缺失项。") from error
    if data.ndim != 2 or not np.isfinite(data).all() or np.max(abs(data)) > 1.0e30:
        raise ValueError("需要有限的观测值。请检查空值、数量级与单位。")
    explicit = bool(names)
    if not names:
        names = (
            ["y"]
            if d == 1
            else ["x", "y"]
            if d == 2
            else [f"v{i + 1}" for i in range(d)]
        )
    names = [str(s).strip(" \"'") for s in names]
    if (
        len(names) != d
        or len(set(names)) != d
        or any(not s or len(s) > 64 for s in names)
    ):
        raise ValueError("列数与表头不符，或列名重复、为空、过长。")
    return Observations(goal.strip()[:2400], names, data, layout, explicit)


def _columns(goal, names, cols, layout):
    if len({len(c) for c in cols}) != 1:
        raise ValueError("各测量序列长度不同，不能直接对齐。")
    return _table(goal, names, list(zip(*cols)), layout)


def _json(text):
    start = re.search(r"(?:^|[\n:])\s*(?=[\[{])", text)
    if not start:
        return
    try:
        obj, n = json.JSONDecoder().raw_decode(text, start.end())
    except (ValueError, RecursionError):
        return
    goal = text[: start.start()] + " " + text[n:]
    if re.match(r"^\s*[,;]?\s*[\[(]", text[n:]):
        return
    names = None
    if isinstance(obj, dict):
        if (
            "data" in obj
            and isinstance(obj["data"], list)
            and obj["data"]
            and isinstance(obj["data"][0], (list, dict))
        ):
            names = obj.get("columns")
            goal += " " + str(obj.get("question", ""))
            obj = obj["data"]
        elif obj and all(isinstance(c, list) for c in obj.values()):
            return _columns(goal, list(obj), list(obj.values()), "JSON 列")
    if isinstance(obj, list) and len(obj) >= 3:
        if isinstance(obj[0], dict):
            names = names or list(obj[0])
            if any(not isinstance(row, dict) or set(row) != set(names) for row in obj):
                raise ValueError("JSON 观测的字段不一致。")
            obj = [[row[k] for k in names] for row in obj]
        if all(isinstance(row, list) for row in obj):
            return _table(goal, names, obj, "JSON 行")
        if all(type(v) in (int, float) for v in obj):
            if (
                INTEGER_TASK.search(goal)
                and all(type(v) is int for v in obj)
                and len(obj) <= 32
            ):
                return
            return _table(goal, None, [[v] for v in obj], "一维数组")


def _numbers(s):
    s = s.strip().strip("|").strip()
    if re.search(r"[,|;]\s*[,|;]", s) or s.startswith(",") or s.endswith(","):
        return
    tokens = SEP.split(s)
    if all(VALUE.fullmatch(t.strip('"')) for t in tokens):
        return [t.strip('"') for t in tokens]


def _header(line):
    s = line.strip().strip("|").strip().lstrip("#").strip()
    if not s or len(s) > 2000:
        return
    parts = re.split(r"\s*[,;|\t]\s*", s) if re.search(r"[,;|\t]", s) else s.split()
    if len(parts) > 1 and all(
        re.fullmatch(r"""["']?\w[\w./()^\-°% \[\]]{0,40}["']?""", p)
        and not VALUE.fullmatch(p)
        for p in parts
    ):
        return parts


def parse(text, *, minimum_rows=3):
    text = text.strip().lstrip("\ufeff")
    if not re.search(r"\d", text):
        return
    text = re.sub(r"(?m)^\s*" + chr(96) + r"{3}[^\n]*$", "", text)
    obj = _json(text)
    if obj:
        return obj
    vec = list(VECTOR.finditer(text))
    if vec:
        vals = [_numbers(a[2]) for a in vec]
        if all(vals) and (len(vec) > 1 or len(vals[0]) >= 4):
            return _columns(VECTOR.sub("", text), [a[1] for a in vec], vals, "命名向量")
    rows, positions, prose, bad = [], [], [], []
    interruptions = []
    header = labels = None
    before = ""
    for i, raw in enumerate(text.splitlines(), 1):
        s = raw.strip()
        if not s or s.startswith(chr(96) * 3) or re.fullmatch(r"[ |:\-]+", s):
            continue
        numeric = _numbers(s)
        if (
            numeric is None
            and not positions
            and ":" in s
            and len(s.split(":", 1)[0]) > 4
        ):
            prefix, tail = s.split(":", 1)
            possible = _numbers(tail)
            if possible and len(possible) >= 2:
                prose.append(prefix)
                numeric = possible
        cells = CELL.findall(s) if "=" in s or ":" in s else []
        if len(cells) >= 2 and not re.search(r"\d\s*,\s*\d", s):
            keys = [k for k, v in cells]
            if labels and labels != keys:
                raise ValueError(f"第 {i} 行的字段或顺序发生变化。")
            labels = keys
            numeric = [v for k, v in cells]
        if numeric:
            if not positions:
                header = _header(before)
            positions.append(i)
            rows.append(numeric)
        else:
            if positions and not s.startswith("#"):
                interruptions.append(i)
            before = s
            prose.append(s)
            if re.match(r"^[|]?\s*(?:[-+.]?\d|[Nn]a[Nn]|null|NA\b)", s) and re.search(
                "[,|;\t]", s
            ):
                bad.append(i)
    goal = "\n".join(prose)
    if len(rows) >= minimum_rows or (len(rows) >= 2 and bad):
        if (
            header
            and len(header) != len(rows[0])
            and not any(CLOCK.search(k) for k in header)
        ):
            header = None
        if interruptions and interruptions[0] < positions[-1]:
            raise ValueError(
                f"第 {interruptions[0]} 行中断数据表，未忽略不完整的记录。"
            )
        if bad:
            raise ValueError(f"第 {bad[0]} 行有缺失或非数值，未跳过该行。")
        if (
            header
            and len(header) != len(rows[0])
            and not any(CLOCK.search(k) for k in header)
        ):
            header = None
        return _table(goal, labels or header, rows, "逐行观测")
    arrays = [(m, _numbers(m[1])) for m in ROW.finditer(text)]
    valid = [(m, v) for m, v in arrays if v and len(v) >= 2]
    if len(valid) >= 3:
        if any(not v and re.match(r"\s*[-+.\d]", m[1]) for m, v in arrays):
            raise ValueError("括号内有不完整的数值行，未跳过该行。")
        names = next(
            (_header(m[1]) for m, v in arrays if not v and _header(m[1])), None
        )
        prefix = text[: valid[0][0].start()].strip().splitlines()
        if not names and prefix:
            possible = _header(prefix[-1])
            if possible and len(possible) == len(valid[0][1]):
                names = possible
        return _table(ROW.sub("", text), names, [v for m, v in valid], "括号观测")
    if len(valid) == 2 and min(len(v) for _, v in valid) >= 4:
        return _columns(ROW.sub("", text), None, [v for _, v in valid], "并列向量")
    segments = text.split(";")
    if len(segments) >= 3:
        blocks = [_numbers(s) for s in segments]
        if all(blocks) and min(map(len, blocks)) >= 2:
            return _table("", None, blocks, "分号分行")
    matches = list(
        re.finditer(
            r"(?<!\w)([^\W\d]\w{0,24})\s*[:=]\s*([+\-.\d][\d\sE+e.,、\-]*)", text
        )
    )
    if len(matches) >= 2:
        cols = [_numbers(m[2].strip().rstrip(",")) for m in matches]
        if all(cols) and max(map(len, cols)) >= 3:
            return _columns(
                text[: matches[0].start()], [m[1] for m in matches], cols, "命名列"
            )
    vals = rows[0] if len(rows) == 1 and len(rows[0]) >= 5 else None
    if not vals and not valid:
        seq = re.search(
            r"(?:^|[^\d.])(" + NUM + r"(?:\s*[,、]\s*" + NUM + r"){4,})", text
        )
        if seq:
            vals = _numbers(seq[1])
            goal = text[: seq.start()] + text[seq.end() :]
    if vals:
        if (
            INTEGER_TASK.search(text)
            and len(vals) <= 32
            and all(re.fullmatch(r"-?\d{1,9}", v) for v in vals)
        ):
            return
        return _table(goal, None, [[v] for v in vals], "连续序列")


def legacy_pairs(table):
    x = table.data[:, 0]
    return (
        table.data.shape[1] == 2
        and 3 <= len(x) <= 96
        and len(set(x)) == len(x)
        and not CLOCK.search(table.names[0])
        and not TEMPORAL.search(table.goal)
        and table.layout in ("括号观测", "命名列")
        and (not table.explicit_names or table.layout == "命名列")
        and table.names == ["x", "y"]
    )
