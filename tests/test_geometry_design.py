import copy
import itertools
import math
from collections import Counter

import pytest

from blackstar.geometry.design import STAGES, TRACKS, audit, bank, descriptors, freeze, orbit
from blackstar.geometry.records import DESIGN, configuration, locked, publish, read


def test_regeneration_and_freeze(tmp_path):
    dest = tmp_path / "regenerated"
    freeze(dest)
    assert read(dest / "index.json") == read(DESIGN / "index.json")
    for name in read(DESIGN / "index.json")["records"]:
        assert locked(name, dest) == locked(name)
    with pytest.raises(FileExistsError):
        freeze(dest)
    with pytest.raises(FileExistsError):
        publish(dest / "index.json", {})
    # A mismatched document must not reach the trainer.
    (dest / "smoke_banks.json.gz").write_bytes((dest / "smoke_test.json.gz").read_bytes())
    with pytest.raises(ValueError, match="commitment"):
        locked("smoke_banks", dest)


def test_orbit_exclusions():
    data = descriptors(configuration())
    assert audit(data) == read(DESIGN / "index.json")["orbit_audit"]
    q = data["pilot"]["train"]["graph"][0]
    clone = copy.deepcopy(q)
    clone["q"] = [[y + 16, x - 17] for x, y in reversed(q["q"])]
    assert orbit(q) == orbit(clone)
    data["confirm"]["size"]["graph"].append(clone)
    with pytest.raises(ValueError, match="graph orbit"):
        audit(data)
    data["confirm"]["size"]["graph"].pop()
    row = data["pilot"]["id"]["oscillator"][0]
    data["confirm"]["validation"]["oscillator"].append({**row, "phase": 5})
    with pytest.raises(ValueError, match="oscillator orbit"):
        audit(data)


def test_independent_distance_and_support_audit():
    plan = configuration()
    signatures = set()
    radii = set()
    for stage in STAGES:
        for role in ("development", "test"):
            for split, records in locked(f"{stage}_{role}").items():
                for row in records["graph"]:
                    d = sorted(
                        round(math.dist(a, b) ** 2)
                        for a, b in itertools.combinations(row["q"], 2)
                    )
                    assert tuple(d) not in signatures
                    signatures.add(tuple(d))
                    low, high = (13500, 18500) if split == "ood" else (5500, 10000)
                    assert low <= math.sqrt(sum(d) / len(d)) <= high
                    assert len(row["q"]) in (
                        plan["graph"]["held_sizes"]
                        if split == "size"
                        else range(2, 9)
                        if split == "symmetry"
                        else range(2, 7)
                    )
                for row in records["oscillator"]:
                    amplitude = row["radius"]
                    assert amplitude not in radii and amplitude % 2500
                    assert (
                        (13000 <= amplitude <= 18000)
                        if split == "ood"
                        else (4500 <= amplitude <= 10000)
                    )
                    radii.add(amplitude)
    assert len(signatures) == 1448 and len(radii) == 386


@pytest.mark.parametrize("stage", STAGES)
def test_bank_pairs_and_exposures(stage):
    plan = configuration()
    dev = locked(f"{stage}_development")["train"]
    schedules = locked(f"{stage}_banks")
    assert len(schedules) == {"pilot": 3, "confirm": 5, "smoke": 1}[stage]
    for seed, rows in schedules.items():
        assert bank(plan, stage, int(seed)) == rows
        for row in rows:
            assert all(len(dev["graph"][i]["q"]) == row["n"] for i in row["graph"])
            assert sorted(row["motion"]["perm"]) == list(range(row["n"]))
            assert len(row["graph"]) == len(row["oscillator"]) == 16
        if stage != "smoke":
            assert len(rows) == 300
            for key in TRACKS:
                counts = Counter(i for row in rows for i in row[key])
                assert counts == {i: 10 for i in range(480)}
