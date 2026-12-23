"""Restoring stripped research records cannot depend on a pickled module or untrusted shapes."""

import gzip
import warnings
import zipfile

import pytest
import torch

from blackstar.autonomy import portable
from blackstar.autonomy.reach import Upward
from blackstar.generalization.partition import sha
from blackstar.generalization.train import digest_weights


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_raw_weights_round_trip_and_length_bound(dtype):
    expected = Upward(6, 9).to(dtype=dtype)
    raw = portable.encode(expected)

    def restore(data):
        return portable.decode(Upward(6, 9).to(dtype=dtype), data, digest_weights(expected))

    restored = restore(raw)
    assert not restored.training and portable.encode(restored) == raw
    for damaged in (raw[:-1], raw + b"\0", bytes([raw[0] ^ 1]) + raw[1:]):
        with pytest.raises(ValueError):
            restore(damaged)
    with pytest.raises(ValueError, match="digest"):
        portable.decode(Upward(6, 9).to(dtype=dtype), raw, "1" * 64)


def test_parameter_inventory_and_aliases_are_bound_to_archived_fits():
    assert (
        sum(
            len(portable.catalogue(name, stage))
            for name in portable.STUDIES
            for stage in portable.STAGES
        )
        == 432
    )
    assert len(portable.inventory()) == 424
    for stage in portable.STAGES:
        inventory = portable.catalogue("reach", stage)
        for (arm, seed), digest in inventory.items():
            if arm == "upward6":
                assert digest == inventory["upward10", seed]
    with pytest.raises(ValueError):
        portable.catalogue("../", "confirm")


def test_oversized_duplicate_and_foreign_archive_members(tmp_path):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("../outside", b"")
    with pytest.raises(ValueError):
        portable.Archive(path, {"record"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(path, "w") as archive:
            for _ in range(2):
                archive.writestr("record", b"")
    with pytest.raises(ValueError):
        portable.Archive(path, {"record"})
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("record", b"0" * 1024)
    with pytest.raises(ValueError):
        portable.Archive(path, {"record"})
    with path.open("wb") as target:
        target.truncate(65 * portable.MIB)
    with pytest.raises(ValueError):
        portable.Archive(path, {"record"})
    assert not (tmp_path.parent / "outside").exists()


def test_content_check_precedes_publication_and_no_overwrite(tmp_path, monkeypatch):
    key = "reach/design/smoke_test.json.gz"
    monkeypatch.setattr(portable, "datasets", lambda: [(key, sha([]))])
    bad = tmp_path / "bad.zip"
    portable.write_pack(bad, [(key, gzip.compress(b"[1]"))])
    out = tmp_path / "new"
    with pytest.raises(ValueError, match="digest"):
        portable.unpack_data(bad, out)
    assert not out.exists()
    path = tmp_path / "good.zip"
    value = gzip.compress(b"[]", mtime=0)
    portable.write_pack(path, [(key, value)])
    with pytest.raises(FileExistsError):
        portable.write_pack(path, [])
    portable.unpack_data(path, out)
    assert (out / key).read_bytes() == value
    with pytest.raises(FileExistsError):
        portable.unpack_data(path, out)
