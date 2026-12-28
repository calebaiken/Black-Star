"""Portable deterministic records. Publish only complete files. Leave first outputs intact."""

import gzip
import json
import os
import tempfile
from pathlib import Path

from ..generalization.partition import sha

CONFIG = Path("configs/geometry.json")
RECORDS = Path("results/geometry")
DESIGN = RECORDS / "design"


def read(path: Path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def publish(path: Path, data):
    """Write a complete JSON document once, with no partial final filename on interruption."""
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    if path.suffix == ".gz":
        payload = json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        payload = gzip.compress(payload, compresslevel=9, mtime=0)
    else:
        payload = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    publish_bytes(path, payload)


def publish_bytes(path: Path, payload: bytes):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        out.write(payload)
        out.flush()
        os.fsync(out.fileno())
    try:
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def require_hash(value, expected, label):
    if sha(value) != expected:
        raise ValueError(f"commitment mismatch: {label}")


def locked(name: str, root: Path = DESIGN):
    if not name.isidentifier():
        raise ValueError("invalid record name")
    lock = read(root / "index.json")
    data = read(root / f"{name}.json.gz")
    require_hash(data, lock["records"][name], name)
    return data


def configuration(root: Path = DESIGN):
    plan = read(CONFIG)
    require_hash(plan, read(root / "index.json")["config_sha256"], "study plan")
    return plan
