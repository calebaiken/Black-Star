"""Known synthetic directions on an unregistered rehearsal key. No model fitting."""

from pathlib import Path

import torch

from blackstar.academy_ii.evaluate import record
from blackstar.academy_ii.followup import support
from blackstar.academy_ii.followup.design import decoders, settings
from blackstar.academy_ii.followup.evidence import TABLES, check_counts, check_estimates, rows
from blackstar.academy_ii.followup.inference import cohorts, files, raw_table
from blackstar.academy_ii.followup.lock import linear_control
from blackstar.academy_ii.followup.panels import load_panel
from blackstar.academy_ii.followup.roles import reference
from blackstar.academy_ii.followup.score import analyze
from blackstar.academy_ii.predictions import Answer
from blackstar.academy_ii.problems import FAMILIES
from blackstar.academy_ii.report import compress
from blackstar.generalization.arithmetic import ArithmeticUnits
from blackstar.generalization.interfaces import Fields
from blackstar.generalization.manifest import file_sha
from examples.academy_followup_holdouts import create
from examples.audit_academy_followup import nearest_even, recount
from examples.audit_academy_followup import reference as recount_inputs


def synthetic_logs(cases, cfg, folder: Path):
    direct, powers = cohorts(cases)
    manifest, fits = {}, {}
    summary = {"linear_control": linear_control(cfg)}
    # Give only strict + flat the answers for a known +1 curriculum contrast.
    right = [Answer(r.answer) for r in direct]
    wrong = [Answer(None, "abstain") for _ in direct]
    for name in decoders(cfg):
        key = f"{name}-7.jsonl"
        manifest[key] = record(
            folder / key, direct, right if name == "small_strict_flat" else wrong
        )
        fits[name + "-7"] = {
            "meta": {"parameters": 1},
            "training_seconds": 1.0,
            "peak_process_bytes": 50,
            "forgetting": {
                f: {"accuracy_drop": 0, "loss_increase": 0, "peak": 0, "final": 0}
                for f in FAMILIES
            },
            "rate": {"family": dict.fromkeys(FAMILIES, 0.0)},
        }
    complete = [
        Answer(None, fields=Fields(*r.problem.params, r.problem.variable)) for r in powers
    ]
    blank = [Answer(None, fields=Fields()) for _ in powers]
    for k in cfg["followup"]["readers"]:
        name = f"reader_{k}-7.jsonl"
        manifest[name] = record(folder / name, powers, complete if k == "digits" else blank)

    tags = [reference(c)[1] for c in cases if c.item.family == "power"]
    empty = [[0] * len(t) for t in tags]
    compress(
        folder / "tags-7.json.gz",
        {k: tags if k == "digits" else empty for k in cfg["followup"]["readers"]},
    )
    manifest["tags-7.json.gz"] = file_sha(folder / "tags-7.json.gz")
    models = {}
    for name, offset in (("original", 0.25), ("crossed", 0.0)):
        operator = ArithmeticUnits()
        state = {"add": [[0.0], [1.0], [offset], [-1.0]], "multiply": [1.0, 1.0, 0.0, 0.0]}
        operator.load_state_dict({k: torch.tensor(v) for k, v in state.items()})
        models[name] = operator
        fits[f"units_{name}-7"] = {"weights": state}
    table = raw_table(
        {r.problem.params for r in powers}, models, summary["linear_control"]["weights"]
    )
    for name in ("supplied-7.json.gz", "copied-7.json.gz"):
        compress(folder / name, table)
        manifest[name] = file_sha(folder / name)
    assert set(manifest) == set(files(cfg))
    return summary, fits, manifest


def test_rehearsal_on_synthetic_key_with_known_contrasts(tmp_path):
    cfg = settings()
    cfg["followup"]["seeds"] = [7]
    cfg["followup"]["bootstrap"]["draws"] = 50
    root = tmp_path / "dummy"
    commitment = create(root, "A", "6" * 32)
    cases, _ = load_panel(root, "A", commitment)
    summary, fits, files = synthetic_logs(cases, cfg, tmp_path)
    scores, result = analyze(cases, cfg, summary, fits, tmp_path, files)
    assert set(result["primary"]) == {"order", "extraction", "arithmetic"}
    for endpoint in result["primary"].values():
        assert abs(endpoint["mean"] - 1) < 1e-12
        assert all(abs(v - 1) < 1e-12 for v in endpoint["group95"])
    assert scores["readers"]["digits-7"]["cells"]["central_base"]["original_100"] == 48
    assert scores["readers"]["digits-7"]["cells"]["central_base"]["crossed_111"] == 48
    assert scores["readers"]["digits-7"]["tokens"]["all"]["all_tags"] == 6912
    assert scores["readers"]["varied-7"]["tokens"]["all"]["all_tags"] == 0
    assert scores["readers"]["digits-7"]["groups"]["E"]["all"] == 288
    assert scores["readers"]["varied-7"]["pairs"]["rename"]["E"]["consistent"] == 0
    assert (
        scores["arithmetic"]["original-7"]["central_base"]["decrement"]["mean_signed_error"]
        == 0.75
    )
    assert scores["arithmetic"]["crossed-7"]["all"]["joint"] == 864

    check_estimates(result)
    check_counts(scores)
    exported = list(rows("dummy", result, scores, fits))
    assert {k for k, _ in exported} == set(TABLES)
    assert sum(k == "curriculum" for k, _ in exported) == 36
    for k in TABLES:
        assert len({tuple(r) for key, r in exported if key == k}) == 1

    overlap = support.analyze(cases, tmp_path, files, cfg)
    for name, unique, seen in (
        ("canonical", 160, 0),
        ("varied", 960, 0),
        ("digits", 6, 384),
        ("classes", 3, 768),
    ):
        data = overlap[name]
        assert data["different_training_inputs"] == unique and not data["conflicting_inputs"]
        assert data["strata"]["all"]["seen"]["n"] == seen
        assert data["strata"]["all"]["training_layout_and_tags"] == seen
    d = overlap["digits"]["strata"]
    assert d["central_base"]["unique_inputs"] == 1 and d["central_base"]["seen"]["n"] == 48
    assert d["all"]["new"]["counts"]["7"]["exact_tags"] == 6912 - 384

    params, central = recount_inputs(root / "panel.jsonl")
    raw = recount(params, central, tmp_path, 7, scores)
    assert raw["paired_differences"] == {"order": 1.0, "extraction": 1.0, "arithmetic": 1.0}


def test_independent_nearest_even():
    inputs = [-3.5, -2.5, -1.5, -0.5, 0, 0.5, 1.5, 2.5, 2.500000000000001]
    assert [nearest_even(x) for x in inputs] == [-4, -2, -2, 0, 0, 0, 2, 2, 3]
