"""Regression checks on released aggregate data. No panel questions or model files."""

import copy
import csv
import math
from collections import Counter

import pytest

from blackstar.academy_ii.config import read
from blackstar.academy_ii.followup.design import ROOT, settings
from blackstar.academy_ii.followup.evidence import (
    check_counts,
    check_estimates,
    export,
    inspect,
)
from blackstar.academy_ii.followup.lock import check_pairs, load_lock
from blackstar.academy_ii.followup.repeat import compare, diagnostic_content
from blackstar.academy_ii.report import unpack
from blackstar.generalization.manifest import file_sha
from blackstar.generalization.partition import sha
from examples.audit_academy_answers import SUPPORT, parameter_rates, render
from examples.check_academy_followup import files


@pytest.fixture(scope="module")
def study():
    return inspect()


def test_release_budget_and_archives(study):
    audit, fits, panels = study
    assert len(fits) == audit["sweep"]["fits"] == 210
    assert audit["actual_updates"] == 63000
    assert audit["legacy"] == {"comparisons": 45, "mismatches": {}}
    assert len(dict(files(ROOT))) == 420
    assert len(dict(files(ROOT, private=True))) == 434
    assert Counter(k.split("_")[0] for k in fits) == {
        "nano": 60,
        "rotary": 60,
        "small": 60,
        "reader": 20,
        "units": 10,
    }
    for name, e in fits.items():
        assert e["step"] == 300 and e["meta"]["threads"] == 1
        assert all(c["loss"] >= 0 for c in e["curve"])
        assert e["meta"]["settings"]["precision"] == "float32"
        assert e["meta"]["device"] == "cpu"
        if "family" in e["rate"]:
            assert e["supervised_tokens"] == 22400 and e["presentations"] == 4800
            if name.split("-")[0].endswith("_flat"):
                assert all(math.isclose(v, 0.05515) for v in e["rate"]["family"].values())
        elif name.startswith("reader_"):
            assert e["supervised_tokens"] == 62400
        else:
            assert e["presentations"] == 9600
    assert panels["A"][0]["overlap"] is None
    assert panels["B"][0]["overlap"] == {
        "shared_groups": 0,
        "shared_scalar_targets": 63,
        "shared_derivative_targets": 0,
    }
    for report, data in panels.values():
        assert report["seeds"] == [7, 8, 9, 10, 11]
        assert report["inventory"]["factorial"]["groups"] == 288
        assert len(data["decoders"]) == 180
        assert len(data["readers"]) == 20 and len(data["arithmetic"]) == 15
        assert len(report["differences"]["parameter"]) == 36
        assert len(report["differences"]["order_by_rate"]) == 24


def test_changed_records_fail_closed(study):
    _, fits, panels = study
    changed = copy.deepcopy(fits)
    changed["small_strict_flat-11"]["meta"]["task"]["initial_sha256"] = "x"
    with pytest.raises(ValueError, match="pairing"):
        check_pairs(changed, settings())
    summary, data = panels["A"]
    bad = copy.deepcopy(summary)
    bad["primary"]["order"]["mean"] += 0.01
    with pytest.raises(ValueError, match="contrast"):
        check_estimates(bad)
    corrupted = copy.deepcopy(data)
    corrupted["arithmetic"]["original-7"]["central_base"]["decrement"]["rounding_rescue"] += 1
    with pytest.raises(ValueError, match="nearest"):
        check_counts(corrupted)


def test_arithmetic_bounds_and_effective_overlaps(study):
    audit, _, panels = study
    diagnostics = unpack(ROOT / "diagnostics.json.gz")
    assert diagnostics["study_sha256"] == sha(audit)
    assert len(diagnostics["integer_boxes"]) == 10
    for box in diagnostics["integer_boxes"].values():
        assert len(box["cells"]) == 54 and box["inputs"] == 4320
        for c in box["cells"].values():
            assert c["correct"] + c["wrong"] + c["unresolved"] == 80
            assert c["correct"] <= c["observed_correct"] <= 80 - c["wrong"]
    for panel, (summary, data) in panels.items():
        d = diagnostics["panels"][panel]
        assert d["scores_sha256"] == summary["scores_sha256"]
        assert sum(sum(t.values()) for t in d["second_parser"].values()) == 180 * 519
        for method, n in (("varied", 0), ("canonical", 0), ("digits", 384), ("classes", 768)):
            part = d["effective_inputs"][method]["strata"]["all"]
            assert part["seen"]["n"] == n and part["new"]["n"] == 6912 - n
            for seed in summary["seeds"]:
                count = sum(
                    part[k]["counts"][str(seed)]["correct_fields"] for k in ("seen", "new")
                )
                assert (
                    count
                    == data["readers"][f"{method}-{seed}"]["cells"]["all"]["correct_fields"]
                )


def test_portable_tables_and_repeat(study, tmp_path):
    audit, _, panels = study
    export_path = tmp_path / "tables"
    ref = read(ROOT / "tables/index.json")
    assert export(export_path) == ref
    for name, e in ref["tables"].items():
        assert file_sha(ROOT / "tables" / name) == e["sha256"]
    assert ref["positive_in_both"] == {
        k: all(r["primary"][k]["mean"] > 0 for r, _ in panels.values())
        for k in ("order", "extraction", "arithmetic")
    }
    assert read(ROOT / "restart_check.json") == {
        "restarts": 42,
        "mismatches": {},
        "excluded_log_keys": ["seconds", "tokens_per_second"],
    }
    repeat = read(ROOT / "repeat.json")
    assert repeat["study_sha256"] == sha(audit)
    assert repeat["seed"] == 11 and repeat["sweep"]["fits"] == 42
    for k in (
        "history_sha256",
        "last_weights_sha256",
        "best_weights_sha256",
        "exposure_sha256",
    ):
        assert repeat["comparison"][k]["identical"] == 42


def test_recount_and_clean_source_prediction_repeat(study):
    audit, _, panels = study
    recount = read(ROOT / "recount.json")
    assert recount["external"] == {"checked": 434, "matched": 434, "errors": {}}
    replay = read(ROOT / "reanalysis.json")
    assert replay["study_sha256"] == sha(audit)
    assert set(recount["panels"]) == set(replay["panels"]) == set(panels)
    for key, (summary, _) in panels.items():
        counts = recount["panels"][key]
        p = replay["panels"][key]
        assert counts["scores_sha256"] == p["scores_sha256"] == summary["scores_sha256"]
        assert p["logs"] == {"n": 215, "identical": 215, "changed": []}
        assert p["identical"] == dict.fromkeys(
            (
                "inventory",
                "commitment_sha256",
                "scores_sha256",
                "estimates",
                "differences",
                "primary",
            ),
            True,
        )
        for contrast, values in summary["primary"].items():
            rates = [
                counts["by_seed"][str(seed)]["paired_differences"][contrast]
                for seed in summary["seeds"]
            ]
            matches = all(
                math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
                for a, b in zip(rates, values["values"], strict=True)
            )
            assert counts["same_paired_effects"][contrast] == matches
            if contrast != "order":
                assert matches


def test_full_refit_matches_the_locked_fits_and_the_archived_predictions(study):
    audit, fits, panels = study
    root = ROOT / "refit"
    new, repeated = load_lock(root)
    record = read(root / "comparison.json")
    assert record["study_sha256"] == sha(audit)
    assert record["replay_study_sha256"] == sha(new) != sha(audit)
    assert record["sweep"] == new["sweep"]
    assert new["sweep"]["fits"] == len(repeated) == 210
    assert new["sweep"]["skipped"] == []
    assert (
        record["updates"] == new["actual_updates"] == sum(v["step"] for v in repeated.values())
    )
    assert record["updates"] == audit["actual_updates"] == 63_000
    for key in ("training_seconds", "peak_process_bytes"):
        assert record[key] == new[key] > 0
    assert record["same_linear_control"] and new["linear_control"] == audit["linear_control"]
    assert record["same_diagnostics"]
    assert record["diagnostics_content_sha256"] == diagnostic_content(ROOT, audit, panels)
    assert record["panels"] == read(ROOT / "reanalysis.json")["panels"]
    assert record["comparison"] == compare(fits, repeated)
    for key, counts in record["comparison"].items():
        assert counts["n"] == 210
        if key == "last_file_sha256":
            assert counts["identical"] == 0 and set(counts["changed"]) == set(fits)
        else:
            assert counts["identical"] == 210 and not counts["changed"]
    assert read(root / "restart_check.json") == {
        "restarts": 210,
        "mismatches": {},
        "excluded_log_keys": ["seconds", "tokens_per_second"],
    }


def test_full_refit_allows_only_resource_and_restart_file_differences(study):
    def measurements(record):
        item = copy.deepcopy(record)
        for field in (
            "elapsed_with_reload",
            "training_seconds",
            "peak_process_bytes",
            "tokens_per_second",
            "presentations_per_second",
        ):
            item.pop(field)
        del item["checkpoints"]["last"]["file_sha256"]
        return item

    _, original, _ = study
    refit = unpack(ROOT / "refit/training.json.gz")
    assert original.keys() == refit.keys()
    for label in original:
        assert measurements(original[label]) == measurements(refit[label]), label


def test_post_study_reassignment_counts_all_outputs(study):
    _, _, panels = study
    path = ROOT / "answer_audit.csv"
    with path.open(newline="", encoding="ascii") as f:
        stream = csv.reader(f)
        next(stream)
        rows = [(*r[:4], *map(int, r[4:])) for r in stream]
    assert render(rows) == path.read_bytes()
    assert sum(row[4] for row in rows) == 2 * 180 * 519
    assert len(rows) == len({row[:4] for row in rows}) == 2 * 180 * len(SUPPORT)
    for panel, name, split, family, n, eligible, exact, pairs in rows:
        fit = panels[panel][1]["decoders"][name]
        original = fit[split]["families"][family]
        assert n == original["n"] and exact == original["exact"]
        assert 0 <= exact <= eligible <= n
        # Within each released stratum the target strings are balanced.
        assert pairs * original["distinct_targets"] == eligible * n

    for panel, fit, observed, reassigned, excess in parameter_rates(rows):
        data = panels[panel][1]["decoders"][fit]
        assert math.isclose(observed, data["parameter"]["exact_macro"])
        assert reassigned + excess == observed


def test_secondary_witnesses_and_copied_precision(study):
    audit, _, panels = study
    sensitivity = read(ROOT / "sensitivity.json")
    diagnostic = unpack(ROOT / "diagnostics.json.gz")
    precision = read(ROOT / "precision_trace.json")
    assert sensitivity["study_sha256"] == sha(audit)
    assert precision["sensitivity_sha256"] == sha(sensitivity)
    assert sensitivity["stage"] == "post hoc"
    assert len(sensitivity["terms"]) == 10
    for name, checks in sensitivity["terms"].items():
        box = diagnostic["integer_boxes"]["units_" + name]
        assert checks["all"]["n"] == box["inputs"]
        assert checks["all"]["unchanged"]["correct"] == box["totals"]["observed_correct"]
        for subset in checks.values():
            for drop in ("drop_a", "drop_b", "drop_both"):
                terms = subset[drop]
                assert (
                    terms["correct"]
                    == subset["unchanged"]["correct"] + terms["gained"] - terms["lost"]
                )
                assert (
                    terms["gained"] + terms["lost"] <= terms["changed_integer"] <= subset["n"]
                )
    for key, (report, data) in panels.items():
        p = sensitivity["panels"][key]
        assert p["scores_sha256"] == report["scores_sha256"]
        hits = p["parameter_power_hits_per_group"]
        assert len(hits) == 25
        assert sum(hits) == sum(
            t["parameter"]["families"]["power"]["verified"] for t in data["decoders"].values()
        )
        witnesses = p["refused_mismatch_witnesses"]
        second = diagnostic["panels"][key]["second_parser"]
        assert sum(witnesses.values()) == sum(
            m.get("refused_mismatch", 0) for m in second.values()
        )
        assert witnesses["unresolved"] == 0
        changed = set()
        for name, tables in p["rounding"].items():
            assert tables["supplied"]["triples"] == 864 + 25
            for mode, row in tables.items():
                if row["product_changed"] + row["decrement_changed"] + row["guard_changed"]:
                    assert mode == "copied"
                    changed.add(name)
        assert set(precision["panels"][key]) == changed
        for models in precision["panels"][key].values():
            assert all(item["changed_success"] == 0 for item in models.values())


def test_followup_project_index(study):
    audit, fits, panels = study
    state = read("PROJECT_STATE.json")
    dataset = state["dataset"]["academy_ii_followup"]
    meta = state["experiments"]["academy-followup-1"]
    assert dataset["between_panels"] == panels["B"][0]["overlap"]
    assert meta["study_sha256"] == sha(audit)
    assert meta["neural_fits"] == len(fits)
    assert meta["neural_fits"] * meta["updates_per_fit"] == audit["actual_updates"]
    assert meta["positive_in_both"] == read(ROOT / "tables/index.json")["positive_in_both"]
    assert meta["identical_prediction_logs"] == sum(
        entry["logs"]["identical"] for entry in read(meta["reanalysis"])["panels"].values()
    )
    assert (
        meta["identical_repeat_last_weights"]
        == read(meta["repeat"])["comparison"]["last_weights_sha256"]["identical"]
    )
    repeat = meta["full_repeat"]
    report = read(repeat["comparison"])
    assert report["replay_study_sha256"] == repeat["study_sha256"] == sha(read(repeat["audit"]))
    assert repeat["fits"] == len(unpack(repeat["training"])) == report["sweep"]["fits"]
    assert repeat["fits"] == read(repeat["restart_comparison"])["restarts"]
    assert repeat["updates"] == report["updates"]
    assert repeat["same_diagnostics"] == report["same_diagnostics"]
    assert repeat["same_scores"] == all(
        v["identical"]["scores_sha256"] for v in report["panels"].values()
    )
    assert repeat["identical_prediction_logs"] == sum(
        v["logs"]["identical"] for v in report["panels"].values()
    )
    counts = report["comparison"]
    assert repeat["identical_last_weights"] == counts["last_weights_sha256"]["identical"]
    assert repeat["identical_last_files"] == counts["last_file_sha256"]["identical"]
    diagnostics = unpack(ROOT / "diagnostics.json.gz")
    for k, v in meta["true_input_decrements"].items():
        assert sum(x["totals"][k] for x in diagnostics["integer_boxes"].values()) == v
    for panel, (summary, _) in panels.items():
        assert dataset["per_panel"] == summary["inventory"]
        assert meta["seeds"] == summary["seeds"]
        assert meta["panels"][panel]["primary_mean_differences"] == {
            k: e["mean"] for k, e in summary["primary"].items()
        }
        part = diagnostics["panels"][panel]["effective_inputs"]["digits"]["strata"]["all"]
        assert meta["unseen_digit_patterns_by_prompt_and_fit"][panel] == {
            "correct": sum(c["correct_fields"] for c in part["new"]["counts"].values()),
            "trials": part["new"]["n"] * len(summary["seeds"]),
        }


def test_distinct_layouts_and_independent_copies(study):
    _, _, panels = study
    counts = read(ROOT / "pattern_audit.json")
    diagnostic = unpack(ROOT / "diagnostics.json.gz")
    assert counts["stage"] == "post hoc"
    for panel, (summary, scores) in panels.items():
        item = counts["panels"][panel]
        assert item["scores_sha256"] == summary["scores_sha256"]
        assert set(item["fits"]) == set(scores["readers"])
        for key, v in item["fits"].items():
            data = scores["readers"][key]
            row, tags = data["cells"]["all"], data["tokens"]["all"]
            assert v["copies_checked"] == row["n"] + data["cells"]["parameter"]["n"]
            assert v["factorial"] == {
                "n": row["n"],
                "correct_fields": row["correct_fields"],
                "all_tags": tags["all_tags"],
            }
            reader, seed = key.split("-")
            if reader not in ("digits", "classes"):
                continue
            both = counts["between_panels"][key]
            original = diagnostic["panels"][panel]["effective_inputs"][reader]["strata"]["all"]
            assert both["shared_patterns"] == both["same_tag_sets"] == original["unique_inputs"]
            assert (
                sum(c["patterns"] for c in v["layouts"].values()) == original["unique_inputs"]
            )
            for mode in ("seen", "new"):
                stat = v["layouts"][mode]
                assert stat["tag_variation"] == 0
                assert stat["views"] == original[mode]["n"]
                for metric in ("correct_fields", "exact_tags"):
                    assert stat[metric] == original[mode]["counts"][seed][metric]
                assert len(stat["fully_correct_layouts"]) == stat["all_tags_by_pattern"]
                assert (
                    stat["all_tags_by_pattern"]
                    <= stat["all_values_by_pattern"]
                    <= stat["any_values_by_pattern"]
                    <= stat["patterns"]
                )
