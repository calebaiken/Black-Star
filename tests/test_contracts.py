import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from blackstar.language import experiment
from blackstar.provider import LocalProvider
from blackstar.schemas import VERSION, ContractError, schema, validate


def request(op, **kwargs):
    return {"version": VERSION, "operation": op, "inputs": kwargs}


def test_contracts_and_provenance():
    Draft202012Validator.check_schema(schema())
    api = LocalProvider(isolate=False)
    caps = api.request(request("capabilities"))["payload"]
    assert caps["verify"]["kind"] == "deterministic_symbolic"
    assert caps["simulate"]["kind"] == "classical_numerical"
    assert caps["predict"]["kind"] == "trained_neural" and not caps["predict"]["available"]
    assert caps["genesis"]["kind"] == "untrained_architecture"
    assert caps["evaluate"]["kind"] == "experimental_research"
    result = api.request(json.loads(Path("configs/verify_v3.json").read_text()))
    assert result["payload"]["outcome"] == "INCOMPLETE_SOLUTION"
    assert result["payload"]["derivation"]["steps"][0]["report"]["missing"] == ["0"]
    assert result["provenance"] == caps["verify"]
    result = api.request(request("simulate", system="harmonic", amplitude=0.5, steps=3))
    assert (
        len(result["payload"]["states"]) == 4 and result["payload"]["solver"] == "closed form"
    )
    assert (
        api.request(request("convert", source="km", target="cm", value="2"))["payload"][
            "magnitude"
        ]
        == "200000"
    )
    valid = request("verify", check="identity", candidate="unrecognized(x)", reference="x")
    assert api.request(valid)["payload"]["outcome"] == "UNSUPPORTED"


@pytest.mark.parametrize(
    "bad",
    [
        {},
        [],
        request("simulate", steps=True, system="unknown", amplitude=1.0),
        request("simulate", system="harmonic", steps=1.0, amplitude=1.0),
        request("simulate", system="harmonic", steps=1, amplitude=float("inf")),
        request("simulate", system="harmonic", steps=2000, amplitude=0.5),
        request("predict", prompt="1+1"),
        request("evaluate", checkpoint="file.pt"),
        request("verify", check="identity", candidate="x"),
        request("inspect") | {"version": "nexus-1"},
        request("verify", check="unknown"),
        request("bad"),
        request(
            "verify",
            check="identity",
            candidate="x",
            reference="x",
            context={"symbols": {"x": [0, 0]}},
        ),
        request(
            "verify", check="identity", candidate="x", reference="x", context={"positive": "x"}
        ),
        request("verify", check="step", transformation="simplify", previous=3, result="x"),
        request("convert", source="m", target="s", value=1),
        request("capabilities") | {"unknown": True},
    ],
)
def test_invalid_requests(bad):
    with pytest.raises(ContractError):
        LocalProvider(isolate=False).request(bad)


def test_measurement_and_differential_equation_contract():
    measurement = {
        "value": {"unit": "m", "magnitude": "3"},
        "instrument": "synthetic ruler",
        "uncertainty": {
            "standard_deviation": {"unit": "m", "magnitude": "1/10"},
            "method": "known synthetic noise",
        },
    }
    assert validate("experimental_measurement", measurement) == measurement
    with pytest.raises(ContractError):
        validate("experimental_measurement", measurement | {"uncertainty": {"unit": "m"}})
    op = {
        "check": "ode",
        "coefficients": ["1", "0", "1"],
        "candidate": "sin(x)",
        "forcing": "0",
    }
    assert validate("differential_equation", op) == op


def test_neural_registration(tmp_path):
    plan = json.loads(Path("configs/quick.json").read_text())
    experiment(plan, tmp_path)
    path = tmp_path / "small-mixed-7" / "last.pt"
    api = LocalProvider(path)
    meta = api.request(request("inspect"))["payload"]
    assert meta["step"] == 12 and meta["seed"] == 7 and len(meta["sha256"]) == 64
    assert api.request(request("predict", prompt="diff x**2"))["payload"]["checkpoint"] == meta
    assert api.request(request("evaluate"))["payload"]["scores"]["degree"]["count"] == 15
    with pytest.raises(ContractError):
        api.request(request("predict", prompt="f" * 100))


def test_sampled_verification_and_response_schema():
    api = LocalProvider(isolate=False)
    report = api.request(
        request(
            "verify", check="balance", law="energy", environment="conservative", values=[1, 1]
        )
    )
    assert report["payload"]["relation"] == "sampled"
    assert report["provenance"]["kind"] == "classical_numerical"
    with pytest.raises(ContractError):
        validate("response", report | {"operation": "capabilities"})
    with pytest.raises(ContractError):
        validate("response", report | {"payload": {"outcome": "VERIFIED"}})
    with pytest.raises(ContractError):
        api.request(request("convert", source="kg", target="kg", value="1/0"))
