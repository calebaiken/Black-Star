from collections import Counter

import pytest
import torch

from blackstar.generalization.followup import ReaderStudy, tagged_operands
from blackstar.generalization.interfaces import Query, read_fields, symbolic
from blackstar.generalization.partition import public_rows
from blackstar.generalization.width_data import configuration, probes
from blackstar.generalization.width_train import WidthStudy, encode, variants
from blackstar.training import Settings


def test_balanced_operand_construction():
    rows = public_rows()
    train = [r for r in rows if r.split == "train"]
    with pytest.raises(ValueError):
        list(variants(rows, "exchange"))
    digits = {}
    for name, widths in [
        ("fixed", ["21"]),
        ("exchange", ["12", "21"]),
        ("crossed", ["11", "12", "21", "22"]),
    ]:
        items = list(variants(train, name))
        counts = Counter((str(len(a)) + str(len(b)), j) for a, n, b, j in items)
        assert counts == {(w, j): 324 * 4 // len(widths) for w in widths for j in range(9)}
        digits[name] = [Counter(row[i] for row in items) for i in range(3)]
        assert sum(len(a + n + b) + 8 for a, n, b, _ in items) == 142560
        for a, n, b, view in items[::51]:
            x, label = tagged_operands(a, n, b, view)
            f = read_fields(x.tolist(), label.tolist())
            assert (str(f.coefficient), str(f.degree), str(f.offset)) == (a, n, b)
    assert digits["exchange"] == digits["crossed"]


def test_fixed_path_replays_original_training_batches():
    first = ReaderStudy(public_rows(), {"method": "bidirectional_varied"})
    second = WidthStudy(public_rows(), {"method": "fixed_digits"})
    cfg = Settings(seed=17, **configuration()["reader"]["training"])
    for step in (1, 17, 41, 97, 387, 648):
        x, y = [s.sample(step, cfg, {"exposure": {}}) for s in (first, second)]
        assert torch.equal(first.x[x], second.x[y])
        assert torch.equal(first.y[x], second.y[y])


def test_mask_reveals_digit_positions_but_copies_unmodified_values():
    ids, tags = tagged_operands("26", "10", "7", 2)
    other, _ = tagged_operands("99", "11", "4", 2)
    assert torch.equal(encode(ids, "fixed_masked"), encode(other, "fixed_masked"))
    assert not torch.equal(ids, other)
    assert read_fields(ids.tolist(), tags.tolist()).coefficient == 26


def test_independent_synthetic_width_key():
    rows = probes(77, configuration())
    assert len({r.prompt for r in rows}) == len(rows) == 1728
    assert all(r.a != r.b for r in rows)
    assert {r.n for r in rows} == {22, 23, 24}
    for r in rows[::17]:
        assert symbolic(Query(r.prompt, "real")) == r.answer


def test_primary_denominator_and_matched_changes():
    from blackstar.generalization.interfaces import Fields
    from blackstar.generalization.width_eval import PRIMARY, scores, summarize
    from blackstar.generalization.width_train import BASE

    rows = probes(3, configuration())
    success = [(Fields(r.a, r.n, r.b, r.variable), r.answer, r.answer) for r in rows]
    failure = [(Fields(), None, None)] * len(rows)
    good, bad = ({"groups": scores(rows, v)} for v in (success, failure))
    table = summarize(
        [{BASE: bad, "exchange_digits": good}, {BASE: good, "exchange_digits": good}]
    )
    assert table[PRIMARY]["count"] == 24
    assert table[PRIMARY]["changes"]["exchange_digits-fixed_digits"]["parse"]["values"] == [
        1,
        0,
    ]
    assert table["all"]["rates"][BASE]["nmu"]["mean"] == 0.5
    assert table[PRIMARY]["rates"]["exchange_digits"]["exact_arithmetic"]["mean"] == 1
    with pytest.raises(ValueError):
        scores(rows, success[:-1])


def test_released_probe_integrity_and_post_hoc_overlap():
    import json
    from pathlib import Path

    from blackstar.generalization.width_data import release
    from blackstar.generalization.width_eval import summarize
    from blackstar.training import fingerprint
    from examples.audit_width import overlap

    root = Path("results/v05")
    rows = release(root / "width.seed")
    report = json.loads((root / "width.json").read_text())
    assert report["integrity"] == {
        "count": len(rows),
        "sha256": fingerprint(rows),
        "earlier_rows": 1704,
        "prompt_overlap": 0,
        "canonical_derivative_overlap": 0,
        "symbolic_agreement": 1728,
    }
    assert report["summaries"] == summarize(report["runs"])
    audit = overlap(rows, report, configuration())
    assert audit == json.loads((root / "width_overlap.json").read_text())
    for exposure, expected in (("fixed", 3), ("exchange", 6), ("crossed", 12)):
        entry = audit[exposure]
        assert entry["raw_text_overlap"] == 0 and entry["masked_overlap"] == expected
        assert entry["test_masked"] == 72
        assert entry["familiar"]["count"] == expected * 24
        assert entry["novel"]["count"] == (72 - expected) * 24
        assert entry["primary_shape_seen"] == (exposure == "crossed")
