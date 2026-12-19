"""Independent checks of row exposure, temporal matching and the actual rate digests."""

import copy
from collections import Counter

import pytest

from blackstar.academy_ii.followup.design import ROOT
from examples.audit_academy_order import audit, check_fit, permutations, read, timeline


def test_all_records_reconcile_and_only_the_order_varies():
    summary = audit(ROOT)
    assert summary == read(ROOT / "order_audit.json")
    assert summary["fits"] == 180
    for seed, rows in summary["seeds"].items():
        order = permutations(int(seed))
        assert order["strict"][100:200] == order["reverse"][100:200]
        assert rows["strict"]["linear"] == rows["reverse"]["linear"]
        assert rows["strict"]["trace"] == "A" * 100 + "L" * 100 + "P" * 100
        assert rows["reverse"]["trace"] == "P" * 100 + "L" * 100 + "A" * 100
        replay = rows["replay"]["trace"]
        assert Counter(replay[:75]) == {"A": 75}
        assert Counter(replay[75:175]) == {"A": 15, "L": 85}
        assert Counter(replay[175:]) == {"A": 10, "L": 15, "P": 100}
        for path in order.values():
            for i in range(3):
                assert [k for k in path if k // 100 == i] == [
                    k for k in order["shuffle"] if k // 100 == i
                ]
    assert len(summary["equations"]) == 9
    for key, block in summary["equations"].items():
        assert block["steps"] == [200, 225, 250, 275, 300]
        strict, reverse = [block[o]["loss"] for o in ("strict", "reverse")]
        expected = (strict[-1] - strict[0]) - (reverse[-1] - reverse[0])
        assert block["loss_increase_strict_minus_reverse"]["mean"] == pytest.approx(expected)
        if not key.endswith("_cosine"):
            for order_name in ("strict", "reverse"):
                assert block[order_name]["positive_seeds"][0] == 5
                assert block[order_name]["positive_seeds"][2:] == [0, 0, 0]


def test_reject_lost_batch_wrong_family_and_changed_rate():
    data = read(ROOT / "exposure.json.gz")
    bank = data["banks"]["7"]
    ids = permutations(7)["strict"]
    with pytest.raises(ValueError, match="permutation"):
        timeline(bank, ids[:-1] + [ids[0]])
    altered = copy.deepcopy(bank)
    altered[0][2] = 160
    with pytest.raises(ValueError, match="family"):
        timeline(altered, ids)
    altered[0][2] = next(i for i in range(160) if i not in bank[0])
    with pytest.raises(ValueError, match="exposure"):
        timeline(altered, ids)
    fit = read(ROOT / "training.json.gz")["small_strict_flat-7"]
    expected = data["plans"][0]["plans"]["strict"]
    args = expected, fit["meta"]["task"]["initial_sha256"], "flat", timeline(bank, ids)["trace"]
    check_fit(fit, *args)
    with pytest.raises(ValueError, match="constant rates"):
        check_fit({**fit, "lr_sha256": "different"}, *args)
    fit["rate"]["family"]["power"] -= 0.00001
    with pytest.raises(ValueError, match="sum"):
        check_fit(fit, *args)
