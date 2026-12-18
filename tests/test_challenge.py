import json
from dataclasses import asdict
from pathlib import Path

from examples.adversaries import DEV_SEED, Case, cases, digest
from examples.verify_study import metrics


def test_preregistered_development_cases():
    frozen = json.loads(Path("results/v04/verification_freeze.json").read_text())
    data = cases(DEV_SEED, False)
    assert digest([asdict(r) for r in data]) == frozen["development"]["sha256"]
    assert len({digest(r.claim) for r in data}) == len(data)


def test_unknowns_and_conditional_answers():
    def example(valid):
        return Case("a", 1, "none", valid, "example", {})

    records = [
        (example(True), "VERIFIED"),
        (example(False), "VERIFIED"),
        (example(False), "ASSUMPTION_DEPENDENT"),
        (example(True), "CONTRADICTED"),
        (example(None), "UNSUPPORTED"),
    ]
    m = metrics(records)
    assert m["coverage"] == 0.75 and m["selective_accuracy"] == 1 / 3
    assert m["false_acceptance"] == 0.5 and m["false_rejection"] == 0.5
    assert m["abstention"] == 0.4 and m["unknown_abstention"] == 1


def test_published_blind_seed_and_integrity():
    from examples.adversaries import freeze

    folder = Path("results/v04")
    assert freeze(int((folder / "blind.seed").read_text())) == json.loads(
        (folder / "verification_freeze.json").read_text()
    )
