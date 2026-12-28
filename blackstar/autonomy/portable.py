"""Small local prediction packs for the archived research experiments.

The weight pack contains raw little-endian tensors only. All architectures,
shapes, dtypes and expected digests come from the trusted source checkout.
No archive field names a class or a module to import. Raw fit checkpoints
remain local trusted training artifacts and are never opened by this reader.
"""

import gzip
import hashlib
import io
import stat
import sys
import zipfile
from functools import lru_cache
from pathlib import Path

import torch

from ..generalization.train import digest_weights
from ..geometry.records import publish_bytes, read, require_hash
from .design import ARCHIVE, STUDIES, Study
from .run import stage_directory

MIB = 1 << 20
STAGES = ("pilot", "confirm")


def _device():
    if sys.byteorder != "little":
        raise ValueError("archived tensor hashes require a little-endian CPU")


def encode(model):
    _device()
    return b"".join(
        v.detach().cpu().contiguous().numpy().tobytes() for v in model.state_dict().values()
    )


@torch.no_grad()
def decode(model, raw, expected):
    """The caller supplies a fresh, trusted CPU skeleton and a pinned weight digest."""
    _device()
    tensors = model.state_dict()
    size = sum(t.numel() * t.element_size() for t in tensors.values())
    if size != len(raw) or size > 8 * MIB:
        raise ValueError("incorrect parameter block length")
    buffer = bytearray(raw)
    offset = 0
    for t in tensors.values():
        if t.numel():
            v = torch.frombuffer(buffer, dtype=t.dtype, count=t.numel(), offset=offset)
            t.copy_(v.reshape_as(t))
        offset += t.numel() * t.element_size()
    if digest_weights(model) != expected or any(
        not t.isfinite().all() for t in tensors.values()
    ):
        raise ValueError("raw weights do not match the archived tensor digest")
    return model.eval()


@lru_cache(maxsize=16)
def catalogue(name, stage):
    """Use the repository's sealed last weights. Do not trust a pack-supplied manifest."""
    if name not in STUDIES or stage not in STAGES:
        raise ValueError("unknown archived experiment")
    base = ARCHIVE / name / stage / "lock"
    records = read(base / "training.json.gz")
    require_hash(records, read(base / "lock.json")["training_sha256"], "archived fits")
    return {(r["name"], r["seed"]): r["checkpoints"]["last"]["weights_sha256"] for r in records}


def inventory():
    return {
        f"{digest}.bin"
        for study in STUDIES
        for stage in STAGES
        for digest in catalogue(study, stage).values()
    }


class Archive:
    """Bounded read-only container. Never use a member name as an extraction path."""

    def __init__(self, path, expected):
        if not path.is_file() or path.stat().st_size > 64 * MIB:
            raise ValueError("unknown or oversized archive")
        self.z = zipfile.ZipFile(path, "r")
        try:
            names = self.z.namelist()
            if set(names) != set(expected) or len(names) != len(expected):
                raise ValueError("unexpected or repeated pack member")
            for row in self.z.infolist():
                if (
                    row.compress_type != zipfile.ZIP_STORED
                    or row.flag_bits & 1
                    or row.is_dir()
                    or row.file_size > 24 * MIB
                    or row.file_size != row.compress_size
                    or stat.S_ISLNK(row.external_attr >> 16)
                ):
                    raise ValueError("unsupported pack member")
        except BaseException:
            self.z.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.z.close()


def reader_inventory():
    """Only the confirmation readers for the local differentiation example."""
    return {
        digest + ".bin"
        for (arm, _), digest in catalogue("reach", "confirm").items()
        if arm in {"upward6", "upward10"}
    }


class Weights(Archive):
    def __init__(self, path: Path, *, readers_only=False):
        self.readers_only = readers_only
        super().__init__(path, reader_inventory() if readers_only else inventory())

    def model(self, study, stage, name, seed):
        if self.readers_only and (
            study != "reach" or stage != "confirm" or name not in ("upward6", "upward10")
        ):
            raise ValueError("only the two confirmation upward readers are available")
        expected = catalogue(study, stage).get((name, seed))
        if expected is None:
            raise ValueError("unknown model and seed")
        source = Study(study, ARCHIVE / study)
        plan = source.configuration()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = source.module().build(plan, name)
            net = net.to(dtype=getattr(torch, plan["training"]["precision"]))
        return decode(net, self.z.read(expected + ".bin"), expected)


def write_pack(path, contents):
    """Store each member once, using a fixed header. Final publication is atomic."""
    data = io.BytesIO()
    seen = set()
    with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_STORED) as output:
        for name, raw in contents:
            if name in seen:
                raise ValueError("duplicate pack member")
            seen.add(name)
            header = zipfile.ZipInfo(name)
            header.create_system = 3
            header.external_attr = (stat.S_IFREG | 0o600) << 16
            output.writestr(header, raw)
    if data.tell() > 64 * MIB:
        raise ValueError("pack exceeds bound")
    publish_bytes(path, data.getvalue())
    return len(seen)


def datasets():
    """Names and canonical JSON hashes for all fitted studies and the height transfer."""
    for name in (*STUDIES, "height"):
        base = ARCHIVE / name / "design"
        index = read(base / "index.json")
        for key, digest in sorted(index["records"].items()):
            if not key.isidentifier():
                raise ValueError("unexpected dataset key")
            yield f"{name}/design/{key}.json.gz", digest


def check_member(raw, expected):
    """Authenticate the decompressed canonical bytes before JSON parsing."""
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as source:
        data = source.read(32 * MIB + 1)
    if len(data) > 32 * MIB or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("incorrect dataset digest or size")


def unpack_data(path, work):
    """Publish only a complete fresh working directory. Never overwrite a local run."""
    with Archive(path, dict(datasets())) as archive, stage_directory(work) as root:
        for key, digest in datasets():
            raw = archive.z.read(key)
            check_member(raw, digest)
            publish_bytes(root / key, raw)
        for name in (*STUDIES, "height"):
            key = f"{name}/design/index.json"
            publish_bytes(root / key, (ARCHIVE / key).read_bytes())
