import json
from dataclasses import asdict

import pytest

from blackstar.language import experiment
from blackstar.nexus import Problem, registry


def test_local_protocol(tmp_path):
    api = registry()
    assert "predict" not in api.capabilities()
    with pytest.raises(ValueError):
        api.request(Problem("evaluate", {}, "unsupported"))
    with pytest.raises(ValueError):
        api.register("fake", "simulate", None)
    result = api.request(
        Problem("simulate", {"system": "harmonic", "amplitude": 1.0, "steps": 3})
    )
    assert len(result.payload["states"]) == 4
    assert json.loads(json.dumps(asdict(result)))["subsystem"] == "COSMOS"
    assert (
        api.request(
            Problem(
                "verify", {"candidate": "x+x", "reference": "2*x", "symbols": {"x": [0] * 7}}
            )
        ).payload["outcome"]
        == "VERIFIED"
    )
    assert (
        api.request(
            Problem("convert", {"magnitude": "1", "unit": "km", "target": "m"})
        ).payload["magnitude"]
        == "1000"
    )
    config = {
        "training": {"steps": 2},
        "size": 4,
        "models": ["small"],
        "shape": {"width": 16, "heads": 2, "layers": 1, "context": 64},
        "methods": ["mixed"],
        "seeds": [7],
    }
    experiment(config, tmp_path)
    api = registry(tmp_path / "small-mixed-7" / "best.pt")
    assert api.request(Problem("inspect", {})).payload["step"] == 2
    assert api.request(Problem("predict", {"prompt": "diff x**2"})).payload["model"] == "small"
    assert api.request(Problem("evaluate", {})).payload["degree"]["count"] == 15
