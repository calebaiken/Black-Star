from dataclasses import replace

import pytest

from blackstar.academy_v2 import record, stream
from blackstar.training import fingerprint
from blackstar.transfer import audit, partitions


def test_catalog():
    data = list(stream(3))
    assert len({r.family for r in data}) == 39
    assert len({r.id for r in data}) == 117
    assert all(
        r.answer != r.distractor and r.steps and r.verification == "VERIFIED" for r in data
    )
    with pytest.raises(ValueError):
        record("bad", "test", 2, 1, 2)


def test_frozen():
    data = partitions()
    report = audit(data)
    assert report["train"]["count"] == 80
    assert set(report) == {
        "train",
        "validation",
        "magnitude",
        "degree",
        "depth",
        "structure",
        "combination",
        "family",
        "parameter",
        "syntax",
        "rename",
        "distractor",
    }
    assert fingerprint(data) == fingerprint(partitions())
    with pytest.raises(ValueError):
        audit(data + [replace(data[0], prompt="duplicate", split="leak")])
