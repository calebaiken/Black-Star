"""Atomic progress on one local disk, including optimizer moments and the input binding."""

import hashlib
import io
import json
import os
import sqlite3
from contextlib import contextmanager

import torch


@contextmanager
def writer(root):
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".writer.lock").open("a+b") as f:
        if f.tell() == 0:
            f.write(b"1")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def database(path):
    db = sqlite3.connect(path)
    db.executescript(
        "CREATE TABLE IF NOT EXISTS records (k TEXT PRIMARY KEY, v TEXT NOT NULL);"
        "CREATE TABLE IF NOT EXISTS states (k TEXT PRIMARY KEY, step INTEGER, digest TEXT, data BLOB);"
    )
    return db


def put(db, k, v):
    db.execute(
        "INSERT INTO records VALUES (?,?)",
        (k, json.dumps(v, allow_nan=False, separators=(",", ":"))),
    )


def get(db, k):
    row = db.execute("SELECT v FROM records WHERE k=?", (k,)).fetchone()
    return json.loads(row[0]) if row else None


def save(db, key, step, model, opt, binding, meta, mid=False):
    buf = io.BytesIO()
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step,
            "binding": binding,
        },
        buf,
    )
    data = buf.getvalue()
    sha = hashlib.sha256(data).hexdigest()
    with db:
        for label in [key, key + "-mid"] if mid else [key]:
            db.execute(
                "INSERT OR REPLACE INTO states VALUES (?,?,?,?)", (label, step, sha, data)
            )
        put(
            db,
            f"history/{key}/{step}",
            {**meta, "step": step, "file_sha256": sha, "binding": binding},
        )


def load(db, key, binding, model, opt=None, required=True):
    row = db.execute("SELECT step,digest,data FROM states WHERE k=?", (key,)).fetchone()
    if row is None:
        if (
            required
            or db.execute(
                "SELECT 1 FROM records WHERE k GLOB ?", (f"history/{key}/*",)
            ).fetchone()
        ):
            raise ValueError("missing checkpoint")
        return 0
    step, sha, data = row
    receipt = get(db, f"history/{key.removesuffix('-mid')}/{step}")
    if not receipt or receipt["file_sha256"] != sha or hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("corrupt checkpoint")
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if state["binding"] != binding or state["step"] != step:
        raise ValueError("incompatible checkpoint")
    model.load_state_dict(state["model"])
    if opt is not None:
        opt.load_state_dict(state["optimizer"])
    return step
