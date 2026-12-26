"""Immutable, server-owned research turns. Never execute programs supplied by a client."""

from contextlib import closing
from hashlib import sha256
import json
from .cost import measured
import sqlite3
import zlib
from secrets import token_hex

import numpy as np
from .observations import Observations


def fingerprint(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()
    ).hexdigest()[:24]


def _alias(text):
    return sha256(text[:1600].encode()).hexdigest()[:24]


class Notebook:
    def __init__(self, path):
        self.path = path.with_suffix(".research.local.sqlite3") if path else None
        self.memory = {}
        self.aliases = {}

    @measured("storage")
    def save(self, table, state, result, parent=None):
        id_ = token_hex(12)
        ref = state.get("dataset")
        if not ref:
            ref = token_hex(12)
            state["dataset"] = ref
        result["research_id"] = id_
        result["evidence"]["lineage"] = dict(
            turn=id_,
            parent=parent,
            dataset=ref,
            model=result["evidence"]
            .get("research", {})
            .get("active_id", state.get("model_id")),
        )
        alias = _alias(result["answer"])
        payload = json.dumps(
            dict(state=state, reply=result), ensure_ascii=False, allow_nan=False
        ).encode()
        if self.path:
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS datasets (id TEXT PRIMARY KEY, meta TEXT, data BLOB)"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS turns (id TEXT PRIMARY KEY, ref TEXT, alias TEXT, payload BLOB)"
                )
                if not db.execute(
                    "SELECT 1 FROM datasets WHERE id=?", (ref,)
                ).fetchone():
                    meta = json.dumps(
                        [table.goal, table.names, table.layout, table.explicit_names]
                    )
                    db.execute(
                        "INSERT INTO datasets VALUES(?,?,?)",
                        (ref, meta, zlib.compress(table.data.astype("<f8").tobytes())),
                    )
                db.execute(
                    "INSERT INTO turns VALUES(?,?,?,?)",
                    (id_, ref, alias, zlib.compress(payload)),
                )
        else:
            self.memory[id_] = (table, payload)
            self.aliases[alias] = id_
            if len(self.memory) > 48:
                oldest = next(iter(self.memory))
                del self.memory[oldest]
                self.aliases = {k: v for k, v in self.aliases.items() if v != oldest}
        return result

    @measured("storage")
    def previous(self, history):
        last = next(
            (m for m in reversed(history) if m.get("role") == "assistant"), None
        )
        if not last:
            return
        key = last.get("research_id")
        if not isinstance(key, str):
            key = None
        alias = _alias(last["text"])
        if self.path:
            if not self.path.exists():
                return
            with closing(sqlite3.connect(self.path)) as db:
                row = (
                    db.execute(
                        "SELECT id,ref,payload FROM turns WHERE id=? AND alias=?",
                        (key, alias),
                    ).fetchone()
                    if key
                    else db.execute(
                        "SELECT id,ref,payload FROM turns WHERE alias=? ORDER BY rowid DESC LIMIT 1",
                        (alias,),
                    ).fetchone()
                )
                if not row:
                    return
                key, ref, packed = row
                meta, raw = db.execute(
                    "SELECT meta,data FROM datasets WHERE id=?", (ref,)
                ).fetchone()
                goal, names, layout, explicit = json.loads(meta)
                table = Observations(
                    goal,
                    names,
                    np.frombuffer(zlib.decompress(raw), dtype="<f8").reshape(
                        -1, len(names)
                    ),
                    layout,
                    explicit,
                )
                payload = zlib.decompress(packed)
        else:
            key = key or self.aliases.get(alias)
            if key not in self.memory:
                return
            table, payload = self.memory[key]
        item = json.loads(payload)
        if _alias(item["reply"]["answer"]) != alias:
            return
        return table, item["state"], key
