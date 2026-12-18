"""Cross-check the public study index against measured counts, without private runs."""

import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_version_and_study_files():
    state = load("PROJECT_STATE.json")
    assert f'version = "{state["version"]}"' in Path("pyproject.toml").read_text()
    assert state["version"] in Path("README.md").read_text(encoding="utf-8")

    def verify_paths(node):
        if isinstance(node, dict):
            for field in node.values():
                verify_paths(field)
        elif isinstance(node, list):
            for entry in node:
                verify_paths(entry)
        elif isinstance(node, str) and node.endswith(
            (".json", ".json.gz", ".py", ".md", ".seed")
        ):
            assert Path(node).is_file(), node

    verify_paths(state)


def test_published_transfer_counts_and_repeat_hashes():
    state = load("PROJECT_STATE.json")
    study = state["experiments"]["power-transfer-1"]
    records = load(study["scores"])
    assert [row["seed"] for row in records] == study["seeds"]
    for split, column, denominator in (
        ("degree", "correct_on_degrees_12_to_15", "degree_trials_per_method"),
        ("test", "correct_on_test", "test_trials_per_method"),
    ):
        for seed in records:
            assert seed["methods"].keys() == study[column].keys()
        for method, total in study[column].items():
            rows = [seed["methods"][method]["scores"][split] for seed in records]
            assert sum(r["equivalent"] for r in rows) == total
            assert sum(r["n"] for r in rows) == study[denominator]
    repeat = state["repeat_audit"]
    audit = load(repeat["record"])
    assert repeat["matched_records"] == len(audit["records"]) == audit["matched"]
    assert all(r["equal"] for r in audit["records"].values())
    for name, counts in audit["totals"].items():
        assert repeat[name] == counts
    for key in ("prediction_hashes", "model_weights"):
        assert repeat[key]["total"] == repeat[key]["identical"]
    files = repeat["checkpoint_files"]
    assert files["total"] - files["identical"] == repeat["restart_states_excluding_timing"]
