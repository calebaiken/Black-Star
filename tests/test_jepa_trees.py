"""The supplied parser, unmarked route and downstream solver are distinct paths."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from blackstar.composition.readers import TreeReader, encode
from blackstar.jepa.design import Study
from blackstar.jepa.training import Run, lags
from blackstar.jepa.tree_rules import render
from blackstar.jepa.trees import context, counts, view
from blackstar.jepa.trees_data import masked
from blackstar.jepa.trees_score import Grader, assess, decode, infer
from examples.regrade_jepa_trees import check


@pytest.fixture(scope="module")
def run():
    return Run(Study("trees"), "smoke")


def original(reader, tensors):
    """PR #6 global route, as an independent backward-compatibility fixture."""
    kinds, span, end, links = tensors
    b, n = kinds.shape
    x = reader.input(kinds)
    for _ in range(reader.rounds):
        a = torch.bmm(links.view(b, 6 * n, n), x).view(b, 6, n, -1).transpose(1, 2).flatten(2)
        x = reader.norm(x + torch.tanh(reader.mix(torch.cat([x, a], 2))))
    i = torch.arange(b)
    logits = reader.tags(x)[i[:, None], span]
    pooled = x.masked_fill((kinds == 0).unsqueeze(2), -torch.inf).amax(1)
    routes = reader.routes(torch.cat([x[:, 1], pooled], 1))
    logits[:, 0], logits[i, end] = routes.chunk(2, -1)
    return logits


def test_reader_compatibility_including_gradients(run):
    plain = run.model("strict-base", None)
    assert type(plain) is TreeReader
    ref = deepcopy(plain)
    tensors = run.datasets["strict"][0].inputs
    logits = plain(*tensors)
    old = original(ref, tensors)
    assert torch.equal(old, logits)
    logits.square().mean().backward()
    old.square().mean().backward()
    for a, b in zip(plain.parameters(), ref.parameters(), strict=True):
        assert torch.equal(a.grad, b.grad)
    assert len(plain.state_dict()) == 9
    plain.load_state_dict(ref.state_dict(), strict=True)


def test_context_does_not_expose_digits_names_markers_or_padding(run):
    p = "diff 317*(x*x+211)**2"
    q = "diff 9*(z*z+1)**3"
    net = run.model("strict-joint", None)
    x = context(encode([p, q], "tree"))
    assert all(torch.equal(t[0], t[1]) for t in x)
    z = view(net.backbone)(*x)
    assert torch.equal(z[0], z[1])
    spec = run.plan["systems"]["strict"]
    train = run.datasets["strict"][0]
    now, _, future, y = train.pair([2, 3, 4], [1, 2])
    tau = lags(spec, [1, 2])
    pred = net.predict(now, tau)
    assert pred.shape == (3, 2, 64)
    assert y.shape == (3, 2, 12)
    assert torch.equal(counts(*future), y)
    assert not net.targets(future).requires_grad
    assert not torch.equal(net.targets(future)[:, 0], net.targets(future)[:, 1])
    with torch.no_grad():
        future[0].fill_(0)
        future[1].fill_(0)
    assert torch.equal(net.predict(now, tau), pred)
    assert set(net.encoder.parameters()) < set(net.backbone.parameters())
    assert not set(net.encoder.parameters()) & set(net.backbone.routes.parameters())


def test_template_exclusions_exposure_and_pairing(run):
    records = run.development
    assert len(records["strict"]["train"]) == 48
    primary = run.study.data("smoke", "inputs")
    assert primary["strict"] == primary["bridge"]
    for arm, sections in records.items():
        dev = sections["train"]
        tree = {masked(r["prompt"]) for r in dev}
        assert sum(r["shift"] * r["product"] for r in dev) == int(arm == "bridge")
        for split, rows in primary[arm].items():
            assert all(set(r) == {"prompt"} for r in rows)
            keys = {masked(r["prompt"]) for r in rows}
            assert keys <= tree if split == "seen" else not keys & tree
        for bank in run.banks.values():
            for ids, order in zip(bank["order"], bank["shuffle"], strict=True):
                assert sorted(order) == list(range(len(ids)))
                for i, j in enumerate(order):
                    assert dev[ids[i]]["template"] != dev[ids[j]]["template"]
    for k in ("shift", "product"):
        assert len({sum(r[k] for r in data["train"]) for data in records.values()}) == 1


@pytest.mark.parametrize("panel", ("combo", "seen", "novel"))
def test_deterministic_solver_and_independent_oracle(run, panel):
    rows = run.study.data("smoke", "inputs")["strict"][panel]
    labels = run.study.data("smoke", "reference")["strict"][panel]
    raw = infer(run.plan, "smoke", "strict", rows, None, "exact")
    metrics, _ = Grader(run, "strict", None, "exact").grade(rows, labels, raw)
    assert metrics["joint"].all() and metrics["verified"].all()
    assert not metrics["disagreement"].any()
    for k, v in check(raw["answers"], rows, labels, metrics).items():
        np.testing.assert_equal(v, metrics[k].numpy())
    p, r = rows[0]["prompt"], labels[0]
    tags = r["tags"].copy()
    tags[0] = 1 - tags[0]
    a = assess(p, decode(p, tags), r, False)
    assert a["operands"] and not a["shift"] and a["wrong"] and a["sentinel_contradicted"]
    b = assess(p, decode(p, [0] * len(tags)), r, False)
    assert b["abstain"] and b["no_output"] and not b["sentinel_contradicted"]


def test_decline_instead_of_solving_general_expressions():
    assert decode("diff x+")["status"] == "malformed"
    assert decode("diff x**7")["status"] == "unsupported"
    assert decode("diff x+z")["status"] == "unsupported"
    assert render(None) is None
