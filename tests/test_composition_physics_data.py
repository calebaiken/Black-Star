from collections import Counter
from copy import deepcopy

import numpy as np
import pytest
import torch

from blackstar.composition.design import STAGES, Study
from blackstar.composition.physics_data import (
    audit,
    banks,
    blocks,
    clock_input,
    decode_array,
    descriptors,
    graph_input,
)
from blackstar.composition.physics_reference import clocks, network
from blackstar.geometry.records import read
from blackstar.geometry.reference import pack

STUDY = Study("physics")


def test_regenerate_physical_groups():
    plan = STUDY.configuration()
    rows = descriptors(plan)
    expected = read(STUDY.design / "index.json")["audit"]
    measured = audit(rows)
    assert measured == {k: v for k, v in expected.items() if k != "references"}
    assert (measured["distinct_new_radii"], measured["distinct_new_shapes"]) == (910, 1271)
    for stage in STAGES:
        for part in ("test", "development"):
            for system, panels in STUDY.data(stage, part).items():
                for key, section in panels.items():
                    assert section["inputs"] == rows[stage][system][key]
    bad = deepcopy(rows["smoke"])
    original = bad["graph"]["train"][0]["q"]
    # Translation, swap axes, sign change and permutation still collide.
    bad["graph"]["id"][0]["q"] = [[y - 40, 3 - x] for x, y in reversed(original)]
    with pytest.raises(ValueError, match="reused physical"):
        audit({"smoke": bad})
    bad = rows["smoke"]
    bad["variable"]["frequency"][0]["radius"] = bad["unit"]["train"][0]["radius"]
    with pytest.raises(ValueError, match="reused physical"):
        audit({"smoke": bad})


@pytest.mark.parametrize("stage", STAGES)
def test_graph_topology_and_schedule(stage):
    plan = STUDY.configuration()
    train = STUDY.data(stage, "development")["graph"]["train"]["inputs"]
    test = STUDY.data(stage, "test")["graph"]
    assert {r["topology"] for r in train} == {"cycle", "path"}
    assert {r["alpha2"] for r in train} == {1, 2}
    assert {len(r["q"]) for r in test["size"]["inputs"]} == {7, 8}
    assert {r["alpha2"] for r in test["law"]["inputs"]} == {3}
    for row in test["star"]["inputs"]:
        n = len(row["q"])
        counts = Counter(node for i, j, _ in row["edges"] for node in (i, j))
        assert sorted(counts.values()) == [1] * (n - 1) + [n - 1]
        assert len(set(row["mass"])) == n
    saved = STUDY.data(stage, "banks")
    for seed in plan["stages"][stage]["seeds"]:
        streams = banks(plan, stage, seed)
        assert streams == saved[str(seed)]
        for batch in streams["graph"]:
            assert len({len(train[j]["q"]) for j in batch}) == 1
        for batches in streams.values():
            counts = Counter(j for batch in batches for j in batch)
            assert set(counts) == set(range(len(train)))
            assert set(counts.values()) == {1 if stage == "smoke" else 15}


@pytest.mark.parametrize("system", ["duffing", "unit", "variable"])
def test_exact_clock_and_refinement(system):
    part = STUDY.data("smoke", "test")[system]["scale"]
    labels, checks = clocks(part["inputs"], system, STUDY.configuration(), "smoke", False)
    z, k = clock_input(part["inputs"], system)
    reference = decode_array(part["targets"]["states"])
    torch.testing.assert_close(
        decode_array(labels["states"]), reference, rtol=1e-12, atol=1e-12
    )
    assert checks["tightening_max"] < 1e-7 and checks["analytic_max"] < 1e-7
    assert reference.shape == (4, 7, 2)
    torch.testing.assert_close(z, reference[:, 0])
    if system != "duffing":
        angle = torch.atan2(-reference[:, :, 1], reference[:, :, 0]).numpy()
        w = np.diff(np.unwrap(angle), axis=1).mean(1) / 0.1
        np.testing.assert_allclose(w, np.sqrt(k.numpy()[:, 0]), rtol=1e-12)


def test_new_kernel_ambiguity_and_reference():
    record = STUDY.data("smoke", "test")["graph"]["shape"]
    for n, _, rows in blocks(record["inputs"]):
        batch, _ = graph_input(rows)
        labels, checks = network(rows, STUDY.configuration(), "smoke", False)
        assert checks["force_max"] < 1e-12 and checks["tightening_max"] < 1e-7
        recorded = record["targets"][str(n)]
        for series in ("states", "paired"):
            values = decode_array(labels[series])
            torch.testing.assert_close(
                values, decode_array(recorded[series]), rtol=1e-8, atol=1e-8
            )
            assert torch.equal(values[:, 0], pack(batch.q, batch.p))
        assert (values - decode_array(labels["states"])).abs().max() > 1e-6
    with pytest.raises(ValueError):
        decode_array({"shape": [3], "f64": "AAAA"})
