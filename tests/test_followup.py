import json

import torch

from blackstar.generalization.followup import Reader, ReaderStudy, SignedStudy, tagged
from blackstar.generalization.interfaces import read_fields, role_targets
from blackstar.generalization.partition import public_rows
from blackstar.generalization.probes import FREEZE, configuration, freeze, probes
from blackstar.generalization.train import configuration as primary
from blackstar.training import Settings


def test_intervention_key_and_disjoint_families():
    assert json.loads(FREEZE.read_text()) == freeze()
    from dataclasses import replace

    from blackstar.generalization.interfaces import Query, symbolic
    from blackstar.generalization.probes import ORIGINAL
    from blackstar.training import fingerprint

    rows = probes(configuration())
    assert len({r.prompt for r in rows}) == 480
    assert len({r.answer for r in rows}) == 192
    assert len({r.derivative for r in rows}) == 144
    assert all(16 <= int(r.degree) <= 21 for r in rows)
    assert all(symbolic(Query(r.prompt, r.domain)) == r.answer for r in rows)
    original = [
        replace(r, answer=r.answer.replace("u", "y")) if r.split == "variable" else r
        for r in rows
    ]
    assert fingerprint(original) == json.loads(ORIGINAL.read_text())["sha256"]


def test_token_views_and_causal_mask():
    row = public_rows()[0]
    ids, labels = tagged(row, 0)
    assert labels.tolist() == role_targets(row)
    for i in range(9):
        tokens, tags = tagged(row, i)
        assert len(tokens) == len(ids)
        fields = read_fields(tokens.tolist(), tags.tolist())
        assert fields.complete and fields.offset == int(row.offset)
    for causal in (True, False):
        torch.manual_seed(4)
        model = Reader(causal, **configuration()["parser"]).eval()
        x = ids[None, :].repeat(2, 1)
        x[1, -2] += 1
        with torch.no_grad():
            result = model(x)
        assert torch.equal(result[0, 0], result[1, 0]) == causal


def test_balanced_views_and_signs():
    plan = configuration()
    method = "bidirectional_varied"
    task = ReaderStudy(public_rows(), {"method": method})
    settings = Settings(seed=17, **plan["training"])
    log = {"exposure": {}}
    batches = [task.sample(i, settings, log) for i in range(1, 649)]
    assert torch.bincount(torch.cat(batches)).unique().tolist() == [4]
    study = SignedStudy(public_rows(), {"method": "both_signed"})
    numeric = Settings(seed=17, **primary()["numeric"])
    log = {"exposure": {}}
    phases = torch.zeros(324, 4, dtype=torch.int64)
    for i in range(1, numeric.steps + 1):
        idx, epoch = study.sample(i, numeric, log)
        phases[idx, (idx + epoch) % 4] += 1
    assert phases.unique().tolist() == [90]
