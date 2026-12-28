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


def test_transfer_registration_and_pairing(tmp_path, monkeypatch):
    from blackstar.generalization.train import train_one

    for method, seed in (("D_extract", 17), ("nmu", 17), ("nmu", 18)):
        train_one(method, seed, tmp_path, stop_at=1)
    decoder = (tmp_path / "D_extract-17" / "last.pt").resolve()
    arithmetic = (tmp_path / "nmu-17" / "last.pt").resolve()
    other = (tmp_path / "nmu-18" / "last.pt").resolve()
    query = json.loads(Path("configs/hybrid_v05.json").read_text())
    monkeypatch.chdir(tmp_path)  # Inference can run away from the repository.
    for path, aux in (
        (None, arithmetic),
        (arithmetic, None),
        (decoder, other),
        (decoder, decoder),
    ):
        with pytest.raises(ContractError):
            LocalProvider(path, arithmetic_checkpoint=aux)
    with pytest.raises(ContractError):
        LocalProvider(decoder).request(query)
    api = LocalProvider(decoder, isolate=False, arithmetic_checkpoint=arithmetic)
    caps = api.request(request("capabilities"))["payload"]
    assert caps["verified_derivative"]["available"]
    meta = api.request(request("inspect"))["payload"]
    assert meta["method"] == "D_extract" and meta["dataset_version"] == "power-transfer-1"
    prediction = api.request(request("predict", prompt="diff 2*x**5+1"))["payload"]
    assert prediction["checkpoint"] == meta and prediction["uncertainty"] is None
    payload = api.request(query)["payload"]
    assert payload["arithmetic_checkpoint"]["method"] == "nmu"
    assert payload["checkpoint"] == meta and payload["uncertainty"] is None
    assert payload["attempts"][0]["route"] == "D"
    unsupported = api.request(request("verified_derivative", prompt="diff x+y", domain="real"))
    assert unsupported["payload"]["reason"] == "unsupported_query"
    assert unsupported["payload"]["text"] is None
    with pytest.raises(ContractError):
        api.request(request("verified_derivative", prompt="diff x", domain="complex"))
    with pytest.raises(ContractError):
        api.request(
            request("verified_derivative", prompt="diff x", domain="real", checkpoint="x")
        )


def test_gate_rejects_wrong_claims_and_marks_exact_arithmetic(monkeypatch):
    from fractions import Fraction

    from blackstar.generalization import service
    from blackstar.generalization.inference import Prediction
    from blackstar.generalization.interfaces import Fields

    fields = Fields(Fraction(7), Fraction(3), Fraction(2), "x")
    monkeypatch.setattr(service, "decode", lambda *args: [Prediction("21*x", fields)])
    monkeypatch.setattr(service, "compute", lambda *args: [(None, "20*x**2")])
    verify = LocalProvider(isolate=False)._verify
    answer = service.verified_derivative(None, None, verify, "diff 7*x**3+2", "real")
    assert answer["text"] == "21*x**2" and answer["route"] == "E"
    assert [r["report"]["outcome"] for r in answer["attempts"]] == [
        "CONTRADICTED",
        "CONTRADICTED",
        "VERIFIED",
    ]
    answer = service.verified_derivative(None, None, verify, "diff 9*x**3+2", "real")
    assert answer["text"] is None and answer["reason"] == "no_verified_candidate"
    monkeypatch.setattr(service, "decode", lambda *args: [Prediction("1", fields)])
    answer = service.verified_derivative(None, None, verify, "diff x*x/x", "real")
    assert answer["route"] == "abstain"
    answer = service.verified_derivative(None, None, verify, "diff x*x/x", "nonzero")
    assert answer["route"] == "D" and len(answer["attempts"]) == 1


def test_transfer_evaluation_is_public_only(monkeypatch):
    from blackstar.generalization import service

    def answers(model, prompts, limit):
        rows = service.development()
        assert prompts == [r.prompt for r in rows]
        return [r.answer for r in rows]

    monkeypatch.setattr(service, "predict", answers)
    scores = service.evaluate_development(None)
    assert set(scores) == {"train", "validation"}
    assert scores["train"]["verified"] == 324 and scores["validation"]["exact"] == 36
