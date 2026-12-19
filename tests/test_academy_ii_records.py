"""Check reported estimates and finite-box claims without training or external data."""

import copy
import json
from itertools import product
from statistics import mean, stdev

import pytest
import torch

from blackstar.academy_ii.analysis import contrasts
from blackstar.academy_ii.audit import COUNTS, DIAGNOSTICS
from blackstar.academy_ii.config import RECORDS, read, settings
from blackstar.academy_ii.evaluate import FIXED, ROUTES, methods_and_seeds
from blackstar.academy_ii.lock import check_grid
from blackstar.academy_ii.metrics import OUTCOMES
from blackstar.academy_ii.report import unpack
from blackstar.academy_ii.reproduce import inspect
from blackstar.academy_ii.rounding import assess, bound
from blackstar.generalization.arithmetic import ArithmeticUnits
from blackstar.generalization.partition import sha
from blackstar.generalization.train import digest_weights
from examples.check_academy_ii import files


@pytest.fixture(scope="module")
def study():
    lock, evaluation = inspect(RECORDS)
    scores = unpack(RECORDS / "evaluation/scores.json.gz")
    stats = unpack(RECORDS / "evaluation/estimates.json.gz")
    return lock, evaluation, scores, stats


def test_complete_grid_and_released_manifest(study):
    lock, evaluation, _, _ = study
    assert len(lock["fits"]) == 63
    assert len(dict(files(RECORDS))) == 205
    assert len(dict(files(RECORDS, private=True))) == 81
    assert evaluation["blind_commitment"] == read(RECORDS / "blind_commitment.json")
    assert evaluation["inventory"]["splits"]["blind"]["targets_seen_in_training"] == 0
    assert all(e["step"] == 300 and e["meta"]["threads"] == 1 for e in lock["fits"].values())
    assert all(e["curve"][-1]["step"] == 300 for e in lock["fits"].values())
    for field in ("supervised_tokens", "lr_sha256", "exposure_sha256", "presentations"):
        fits = copy.deepcopy(lock["fits"])
        fits["small_replay-8"][field] = 0
        with pytest.raises(ValueError):
            check_grid(fits, settings())
    fits = copy.deepcopy(lock["fits"])
    fits["small_reverse-8"]["meta"]["task"]["initial_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        check_grid(fits, settings())


def test_scores_and_contrasts(study):
    _, _, scores, stats = study
    methods = methods_and_seeds(settings())
    for method, seeds in methods.items():
        predicted = stats["estimates"][method]
        for seed in map(str, seeds):
            results = scores[method][seed]
            for split, counts in COUNTS.items():
                if split in ("train", "validation"):
                    continue
                sizes = {
                    k: n
                    for k, n in counts.items()
                    if method not in ROUTES or k in ("power", "composition")
                }
                if not sizes:
                    assert split not in results
                    continue
                data = results[split]
                assert data["n"] == sum(sizes.values())
                assert data["verified"] >= data["exact"]
                assert data["n"] == sum(data[k] for k in OUTCOMES)
                assert data["n"] >= data["groups"] >= data["all_correct_groups"]
                assert data["n"] >= data["distinct_targets"]
                assert {k: v["n"] for k, v in data["families"].items()} == sizes
                assert data["family_macro"] == mean(
                    d["verified"] / d["n"] for d in data["families"].values()
                )
                if split in DIAGNOSTICS:
                    pair = data["paired"]
                    assert pair["both_correct"] <= pair["consistent"] <= pair["both_gradable"]
                    assert pair["both_correct"] + pair["lost"] == pair["anchor_correct"]
                    assert pair["both_correct"] + pair["gained"] == data["verified"]
                    outcome = pair["both_correct"] / data["n"]
                else:
                    outcome = data["family_macro"]
                assert (
                    predicted[split]["values"][
                        seeds.index(int(seed) if seed != "fixed" else seed)
                    ]
                    == outcome
                )
            assert results["public"]["n"] == (218 if method in ROUTES else 576)
            assert results["blind"]["n"] == (36 if method in ROUTES else 108)
        for e in predicted.values():
            assert len(e["values"]) == (1 if method in FIXED else 3)
            assert e["mean"] == mean(e["values"])
            assert e["sd"] == (None if method in FIXED else stdev(e["values"]))
    for a, b in contrasts(settings()):
        for key, change in stats["paired_differences"][f"{a} - {b}"].items():
            x, y = [stats["estimates"][k][key]["values"] for k in (a, b)]
            assert change["values"] == [
                u - v for u, v in zip(x, y * len(x) if b in FIXED else y, strict=True)
            ]
            if "group_interval" in change:
                left, right = change["group_interval"]
                assert -1.000001 <= left <= right <= 1.000001


def test_comparison_with_second_parser(study):
    lock, evaluation, scores, _ = study
    diagnostics = unpack(RECORDS / "diagnostics.json.gz")
    assert diagnostics["lock_sha256"] == sha(lock)
    assert diagnostics["scores_sha256"] == evaluation["scores_sha256"]
    for part, keys in [
        ("public", ["public", "syntax", "rename", "offset", "expanded"]),
        ("blind", ["blind", "blind_syntax", "blind_rename"]),
    ]:
        summary = diagnostics["second_parser"][part]
        rows = [v[k] for seeds in scores.values() for v in seeds.values() for k in keys]
        assert sum(summary.values()) == sum(r["n"] for r in rows)
        assert summary["agreed_verified"] == sum(r["verified"] for r in rows)
        assert summary["agreed_mismatch"] + summary["refused_mismatch"] == sum(
            r["mismatch"] for r in rows
        )
    assert diagnostics["given_family"]["parameter"]["linear"]["mode_accuracy"] == 1 / 8


def test_rounding_claims_against_full_coefficient_grid(study):
    lock, _, scores, _ = study
    recorded = read(RECORDS / "rounding.json")
    assert json.loads(json.dumps(assess(lock))) == recorded
    for seed, fits in recorded["fits"].items():
        weights = lock["fits"][f"units-{seed}"]["weights"]
        model = ArithmeticUnits()
        model.load_state_dict({k: torch.tensor(w) for k, w in weights.items()})
        assert digest_weights(model) == fits["weights_sha256"]
        assert fits["expanded_validation"]["decrement"] == "all_correct"
        for box in [
            fits["expanded_validation"],
            *fits["degree"],
            *fits["magnitude"],
            *fits["target"],
        ]:
            inputs = torch.tensor(
                [
                    (*v, 1)
                    for v in product(
                        *(
                            range(box[k][0], box[k][1] + 1)
                            for k in ("coefficient", "degree", "offset")
                        )
                    )
                ],
                dtype=torch.float32,
            )
            with torch.no_grad():
                product_out, decrement = model(inputs).unbind(1)
            true = inputs[:, 1] - 1
            error = decrement.double() - true.double()
            assert (
                box["error_min"] <= float(error.min()) <= float(error.max()) <= box["error_max"]
            )
            assert box["exact_product"] and torch.equal(
                product_out, inputs[:, 0] * inputs[:, 1]
            )
            if box["decrement"] == "all_correct":
                assert torch.equal(decrement.round(), true)
            if box["decrement"] == "all_wrong":
                assert not (decrement.round() == true).any()
        total = 12 * sum(box["decrement"] == "all_correct" for box in fits["degree"])
        assert total == scores["parsed_units"][seed]["degree"]["verified"]
        assert total == scores["parsed_units"][seed]["blind"]["verified"]


def test_half_integer_boundary_and_invalid_weights():
    w = {"add": [[0], [1], [0], [-0.5]], "multiply": [1, 1, 0, 1]}
    args = [(1, 2), (2, 3), (0, 3)]
    assert bound(w, *args)["decrement"] == "unresolved"
    w["multiply"][2] = 0.5
    assert not bound(w, *args)["exact_product"]
    w["add"][0] = [0.1]
    with pytest.raises(ValueError, match="FP32"):
        bound(w, *args)
    with pytest.raises(ValueError, match="bounded integer"):
        bound(w, (1, 4096), *args[1:])


def test_project_index_consistency(study):
    lock, evaluation, scores, stats = study
    state = read("PROJECT_STATE.json")
    data = state["dataset"]["academy_ii"]
    summary = state["experiments"]["academy-ii-1"]
    assert data["public_groups"] == evaluation["inventory"]["public_holdout"]["groups"]
    assert summary["neural_fits"] == len(lock["fits"])
    assert (
        summary["small_strict_minus_shuffle_parameter_family_macro"]
        == stats["paired_differences"]["small_strict - small_shuffle"]["parameter"]
    )
    for name, split in (
        ("degree_correct_per_seed", "degree"),
        ("external_power_correct_per_seed", "blind"),
    ):
        for method, totals in summary[name].items():
            assert totals == [
                scores[method][str(s)][split]["verified"] for s in summary["seeds"]
            ]
    direct = [model for model in scores if model not in ROUTES and model not in FIXED]
    trials = [v["degree"] for name in direct for v in scores[name].values()]
    assert len(trials) == summary["direct_decoder_fits"]
    assert summary["direct_degree_correct"] == sum(group["verified"] for group in trials)


def test_same_runtime_repeat(study):
    lock, _, _, _ = study
    repeat = read(RECORDS / "repeat.json")
    assert repeat["original_lock_sha256"] == sha(lock) != repeat["repeat_lock_sha256"]
    for name in (
        "initial_weights",
        "exposure",
        "histories",
        "best_weights_sha256",
        "last_weights_sha256",
        "best_file_sha256",
    ):
        assert repeat[name] == {"n": 63, "identical": 63, "changed": []}
    assert repeat["control_weights"]["identical"] == 2
    assert all(
        repeat[k] == {"n": 79, "identical": 79, "changed": []} for k in ("public", "blind")
    )
    assert repeat["same_scores"] and repeat["same_estimates"]
    assert set(repeat["last_file_sha256"]["changed"]) == set(lock["fits"])
    assert read(RECORDS / "restart_check.json") == {
        "restarts": 63,
        "excluded_log_keys": ["seconds", "tokens_per_second"],
        "mismatches": {},
    }
