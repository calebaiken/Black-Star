"""Positional codes, STOP reweighting and the repeated-operator follow-up."""

import copy
import random
from pathlib import Path

import pytest
import torch

from blackstar.autonomy import pointers, sites, sites_data, sites_score
from blackstar.autonomy.calculus import structural
from blackstar.autonomy.design import Run
from blackstar.autonomy.run import compare, execute
from blackstar.composition.expressions import Op
from blackstar.generalization.train import digest_weights
from blackstar.geometry.records import read

PLAN = read(Path("configs/autonomy_sites.json"))


@pytest.fixture(autouse=True)
def isolate():
    state, threads = random.getstate(), torch.get_num_threads()
    mode = torch.are_deterministic_algorithms_enabled()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.set_num_threads(1)
            yield
    finally:
        random.setstate(state)
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(mode)


def test_order_code_is_injective_and_masked():
    kinds = torch.ones(2, 64, dtype=torch.long)
    kinds[:, 0] = kinds[1, 12:] = 0
    x = sites.addresses(kinds, torch.float64)
    assert x.shape == (2, 64, 32) and x[0].unique(dim=0).shape[0] == 64
    assert not x[kinds == 0].any()
    for i in range(1, 64):
        assert x[0, i].tolist() == [0.5 - (i & j).bit_count() % 2 for j in range(1, 33)]
    with pytest.raises(ValueError):
        sites.addresses(torch.ones(1, 65), torch.float32)
    with pytest.raises(ValueError):
        sites.Addressed("oracle")


def test_positions_remove_tied_scores_without_access_to_labels():
    # An inactive and an active addition. Exchanging + subtrees changes which slot is active.
    rows = [
        {"text": text, "domain": "real"}
        for text in ("(2+3)+(x+4)", "(x+4)+(2+3)", "(9+7)+(z+8)")
    ]
    kinds, links, slots = pointers.features(rows)
    assert all(torch.equal(t[0], t[2]) for t in (kinds, links, slots))
    weights = set()
    for name in ("global", "indexed", "ordered", "context"):
        torch.manual_seed(53)
        model = sites.build(PLAN, name)
        weights.add(digest_weights(model))
        z = model(kinds, links, slots)
        assert torch.equal(z[0], z[2])
        # Slots one and two have the same operator and different desired rules.
        assert torch.equal(z[0, 1, :6], z[0, 2, :6]) == (name == "global")
        same = torch.allclose(z[0, 1, :6], z[1, 1, :6], atol=1e-6)
        assert same == (name in ("global", "indexed"))
        z.square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert len(weights) == 1


@pytest.mark.parametrize("op", [Op.ADD, Op.SUB, Op.MUL])
def test_matched_siblings_and_decision_denominators(op):
    trees = sites_data.pair(random.Random(101), op, op)
    pair = [{"text": t.render(), "domain": "real"} for t in trees]
    refs = [{"program": structural(t)} for t in trees]
    assert [e["program"][0][0] for e in refs] == [0, 1]
    result = sites_score.decisions(pair, refs, refs)
    assert result["contrasting"] == result["active_retention"] == result["inactive_recall"] == 1
    corrupted = copy.deepcopy(refs)
    corrupted[0]["program"][1][1] = corrupted[1]["program"][1][1]
    bad = sites_score.decisions(pair, refs, corrupted)
    assert (
        bad["contrasting"] < 1 and bad["inactive_recall"] < 1 and bad["active_retention"] == 1
    )
    assert sum(c[-1] == "primary" for c in sites_score.contrasts(PLAN, "confirm")) == 8


def test_only_stop_loss_changes_for_matched_weights(tmp_path):
    run = Run(sites.Sites("sites", tmp_path), "smoke")
    seed = run.cells[0][1]
    unweighted, weighted = [run.task(tmp_path, k, seed).work for k in ("upward", "weighted")]
    torch.manual_seed(42)
    model = sites.build(PLAN, "upward")
    assert weighted.bank == unweighted.bank
    x, y = unweighted.loss(model, unweighted.bank[0], 1)
    z, count = weighted.loss(model, weighted.bank[0], 1)
    assert count == y and z.item() != x.item()
    weighted.extra["stop_weight"] = 1
    assert torch.equal(weighted.loss(model, weighted.bank[0], 1)[0], x)
    z.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_smoke_pairs_and_recovery(tmp_path, monkeypatch):
    original = sites.Sites.data

    def guarded(self, stage, role):
        assert stage == "smoke"
        if role == "test":
            assert (self.root / stage / "lock/lock.json").exists()
        if role == "reference":
            assert (self.root / stage / "predictions/complete.json").exists()
        return original(self, stage, role)

    monkeypatch.setattr(sites.Sites, "data", guarded)
    first, repeat = [sites.Sites("sites", tmp_path / k) for k in ("a", "b")]
    result = execute(first, exercise=True)
    assert result["diagnostics"] == {
        "disagreements": 0,
        "pooled_contrasts_solved": 0,
        "exact_control_plan_misses": 0,
    }
    assert execute(first, resume=True) == result
    execute(repeat)
    report = compare(first.root / "smoke", repeat.root / "smoke")
    assert report["weights"] == 21 and report["predictions"] == 8
    with pytest.raises(FileExistsError):
        execute(first)


def test_occurrence_release_includes_all_primary_results_without_refitting(tmp_path):
    from examples.review_autonomy_sites import export, first

    archive = Path("results/autonomy/sites")
    receipt = first()
    rerun = read(archive / "replay.json")
    assert set(receipt) == set(rerun) == {"pilot", "confirm"}
    for stage, n in (("pilot", 3), ("confirm", 5)):
        current, repeat = receipt[stage], rerun[stage]
        assert current["primary"] == 8 and current["effects"] == 72
        assert current["fits"] == repeat["fits"] == 7 * n
        assert current["predictions"] == repeat["prediction_matches"] == 7 * n + 1
        assert current["checkpoints"] == repeat["tensor_matches"] == 21 * n
        assert current["training_values_sha256"] == repeat["training_values_sha256"]
        for key in ("outputs_sha256", "observations_sha256"):
            assert repeat[key] == read(archive / stage / "review/analysis.json")[key]
    out = tmp_path / "tables"
    export(out, receipt)
    for name in ("first.json", "compute.csv", "budgets.csv", "primary.csv"):
        assert (out / name).read_text("utf8") == (archive / "overview" / name).read_text("utf8")


def test_project_state_separates_the_original_grid_from_the_followup():
    from blackstar.generalization.partition import sha
    from examples.summarize_autonomy import contrasts, resources

    original = read(Path("PROJECT_STATE.json"))["experiments"]["autonomy-1"]
    study = original["occurrence_followup"]
    assert sha(read(Path(study["design"]))) == study["design_sha256"]
    for stage, col in [("pilot", "pilot_seeds"), ("confirm", "confirmation_seeds")]:
        assert read(Path(study["config"]))["stages"][stage]["seeds"] == study[col]
    totals = original["including_occurrence_followup"]
    for key in [
        "fits",
        "updates",
        "presentations",
        "restarts",
        "checkpoints",
        "prediction_jobs",
        "comparisons",
    ]:
        assert sum(resources("sites", s)[key] for s in ("pilot", "confirm")) == study[key]
        assert original[key] + study[key] == totals[key]
    results = list(contrasts("sites", "confirm"))
    assert study["primary"] == len(results)
    assert study["support"] == sum(r["verdict"] == "supports" for r in results)
    assert study["inconclusive"] == sum(r["verdict"] == "inconclusive" for r in results)
    assert study["opposite"] == sum(r["verdict"] == "opposite" for r in results)
    fresh = read(Path(original["verification"]["fresh_environment"]))
    assert fresh["effects_including_height"] == original["comparisons"]
    assert fresh["prediction_digests_including_height"] == original["prediction_jobs"]
    assert totals["replayed_predictions"] == totals["prediction_jobs"]
    assert totals["replayed_tensors"] == totals["checkpoints"]
