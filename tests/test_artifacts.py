import hashlib
from pathlib import Path

import pytest

from examples.check_artifacts import compare, expected_files


def test_complete_archive_and_demo_manifests():
    root = Path("results/v05")
    manifest = list(expected_files(root))
    assert len(manifest) == len(dict(manifest)) == 915
    assert sum(name.endswith(".pt") for name, _ in manifest) == 790
    assert all(len(bytes.fromhex(digest)) == 32 for _, digest in manifest)
    demo = dict(expected_files(root, demo=True))
    assert set(demo) == {"paired/D_extract-17/last.pt", "paired/nmu-17/last.pt"}
    assert demo.items() <= dict(manifest).items()


def test_archived_bytes_including_missing_and_damaged_files(tmp_path):
    content = b"plain bytes, never deserialize"
    digest = hashlib.sha256(content).hexdigest()
    (tmp_path / "a.pt").write_bytes(content)
    (tmp_path / "b.pt").write_bytes(content[:-1])
    specs = [(k, digest) for k in ("a.pt", "b.pt", "c.pt")]
    assert compare(tmp_path, specs) == {
        "checked": 3,
        "matched": 1,
        "errors": {"b.pt": "SHA-256 mismatch", "c.pt": "missing"},
    }
    for invalid in ([], specs + specs, [("../escape", digest)]):
        with pytest.raises(ValueError):
            compare(tmp_path, invalid)
