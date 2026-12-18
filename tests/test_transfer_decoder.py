import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from blackstar.generalization.decoder import DecoderStudy, decoder, training_table
from blackstar.generalization.interfaces import (
    Query,
    exact_arithmetic,
    exact_parse,
    hybrid,
    read_fields,
    role_targets,
    symbolic,
)
from blackstar.generalization.partition import public_rows
from blackstar.generalization.schedule import SMALL, Schedule
from blackstar.nano import prompt_ids
from blackstar.training import Settings


def test_input_only_controls_and_role_annotations():
    row = public_rows()[0]
    query = Query(row.prompt, row.domain)
    fields = read_fields(prompt_ids(row.prompt), role_targets(row))
    assert fields == exact_parse(query)
    assert (
        read_fields(prompt_ids(row.prompt), [0] * len(prompt_ids(row.prompt))).complete is False
    )
    assert symbolic(query) == row.answer == exact_arithmetic(fields)
    assert hybrid(query, [("bad", "2"), ("good", row.answer)]) == ("good", row.answer)
    assert hybrid(query, [("bad", "2"), ("invalid", "an answer")]) == ("abstain", None)
    assert not exact_parse(Query("diff (x+1)**2", "real")).complete
    assert symbolic(Query("diff 3*(x+1)**2", "real")) == "6*x**1+6"
    assert symbolic(Query("diff 3*x**(3/2)+2", "positive")) == "9/2*x**(1/2)"
    assert symbolic(Query("diff 3*x**(-2)+2", "nonzero")) == "-6*x**(-3)"
    with pytest.raises(ValueError):
        role_targets(replace(row, split="degree"))


def test_matched_schedules_restart_and_exposure():
    rows = [r for r in public_rows() if r.split == "train"]
    cfg = Settings(**json.loads(Path("configs/generalization.json").read_text())["decoder"])
    reference = None
    for method in SMALL:
        schedule = Schedule(rows, method, 17)
        log = {"history": [], "exposure": {}}
        draw = []
        for step in range(1, 649):
            batch = schedule.sample(step, cfg, log)
            if step == 198:
                schedule = Schedule(rows, method, 17)
                assert batch == schedule.sample(step, cfg, log | {"exposure": {}})
            draw.extend(batch)
            log["history"].append({"validation": {"1": 0.9, "2": 0.5, "3": 0.1}})
        assert set(log["exposure"].values()) == {36}
        assert len(set(draw)) == len(draw) == 36 * len(rows)
        if method == "mixed":
            reference = draw
        elif method in ("adaptive", "progressive", "replay"):
            assert draw != reference
        else:
            assert draw == reference


def test_supervision_counts_and_prefix_masks():
    rows = public_rows()[:4]
    tables = {k: training_table(rows, k, 17) for k in SMALL}
    budget = {}
    for k, (n, x, y, primary, _) in tables.items():
        budget[k] = (y != -100).sum().item() * 36 // n
        assert int(primary.sum()) <= int((y != -100).sum())
        assert (y[0, : len(prompt_ids(rows[0].prompt)) - 1] == -100).all()
    for k in ("derivation_matched", "intermediate_matched", "filtered", "noisy"):
        assert budget[k] == budget["mixed"]
    assert budget["answer_mask"] < budget["mixed"] < budget["derivation"]
    assert torch.equal(tables["answer_mask"][3], tables["intermediate_matched"][3])
    with pytest.raises(ValueError):
        training_table([replace(rows[0], split="validation")], "mixed", 17)


@pytest.mark.parametrize("method", ["A_baseline", "B_rotary", "C_scalar", "D_extract", "mixed"])
def test_supervision_gradients(method):
    task = DecoderStudy(public_rows(), {"method": method, "seed": 17})
    model = decoder(method, {"width": 32, "layers": 1, "heads": 2, "context": 64})
    loss, tokens = task.loss(model, [0, 1])
    assert tokens > 0 and torch.isfinite(loss)
    loss.backward()
    assert model.embedding.weight.grad.norm() > 0
    if method == "C_scalar":
        assert model.aux.weight.grad.norm() > 0
    if method == "D_extract":
        assert model.tagger.weight.grad.norm() > 0
