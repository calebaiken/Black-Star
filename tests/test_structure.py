import json
from pathlib import Path

import pytest

from blackstar.structure import coefficients, control
from blackstar.training import fingerprint
from blackstar.transfer import partitions


def test_symbolic_control():
    rows = partitions()
    assert (
        fingerprint(rows) == json.loads(Path("results/partitions.json").read_text())["sha256"]
    )
    with pytest.raises(ValueError):
        coefficients("x**2+x")
    assert coefficients("(y**3)*2+999") == (2, 3)
    result = control(rows, True)["scores"]
    assert result["degree"]["correct"] == 15
    assert result["combination"]["abstained"] == 5
