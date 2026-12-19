from fractions import Fraction as Q

import pytest
import torch
from torch.nn import functional as F

from blackstar.academy_ii.followup.inference import (
    operands,
    panels,
    predict,
    raw_table,
    read_operands,
)
from blackstar.academy_ii.followup.numerics import (
    Formula,
    check_table,
    measure,
    residual,
    summarize,
)
from blackstar.academy_ii.followup.panels import Case
from blackstar.academy_ii.problems import row
from blackstar.academy_ii.report import compress
from blackstar.generalization.arithmetic import ArithmeticUnits
from blackstar.generalization.followup import tagged_operands
from blackstar.generalization.interfaces import Fields
from blackstar.generalization.manifest import file_sha
from blackstar.nano import prompt_ids


def test_reader_receives_masked_tokens_and_copies_raw():
    source = "diff 278*y**8+3"
    ids, roles = tagged_operands("278", "8", "3", 6)
    assert ids.tolist() == prompt_ids(source)

    class Mock:
        def __call__(self, x):
            assert x.tolist() == [prompt_ids("diff 000*x**0+0")]
            return F.one_hot(roles, 5).unsqueeze(0)

    (result,) = read_operands(Mock(), "reader_classes", [source])
    assert result.fields == Fields(278, 8, 3, "y")
    assert operands(result.fields) == (278, 8, 3)
    assert operands(Fields(2, 3, None, "x")) is None
    with pytest.raises(ValueError, match="non-integer"):
        operands(Fields(Q(1, 3), 3, 2, "x"))


def test_nearest_even_signed_margins_and_roundoff():
    # 2.5 belongs to the even neighbour. A margin of zero alone cannot grade it.
    a, b = (residual(2.5, Q(5, 2), t) for t in (2, 3))
    assert a["correct"] == a["rounding_rescue"] == 1
    assert b["correct"] == b["rounding_rescue"] == 0
    assert a["tie"] == b["target_boundary"] == 1
    assert a["margin"] == b["margin"] == 0
    assert residual(-1.5, Q(-3, 2), -2)["correct"]
    assert residual(2.0, Q(2), 2)["exact_integer"]
    # Exact stored weights lie just beyond 2.5. A single FP32 conversion erases it.
    exact = Q(5, 2) + Q(1, 2**25)
    raw = torch.tensor(float(exact), dtype=torch.float32).item()
    b = residual(raw, exact, 3)
    assert b["roundoff_lost"] == b["decision_flip"] == 1
    assert residual(raw, exact, 2)["roundoff_gained"] == 1
    assert b["roundoff"] == -(2**-25)
    wrong = residual(14.5, Q(29, 2), 3)
    assert wrong["tie"] and not wrong["target_boundary"] and wrong["margin"] < 0
    assert not wrong["decision_flip"]


def test_independent_formula_and_offset_attribution():
    c = Case(row("factorial", "diff 220*x**7+314", "1540*x**6"), "canonical", "wide")
    w = Formula((1, 1, 0, 0), (Q(1, 128), 1, Q(-1, 2), -1))
    p, d = w.exact((220, 7, 314))
    assert p == 1540 and d == 6 + Q(220, 128) - 157
    e = measure(c, (float(p), float(d)), w)
    assert not e["joint"] and e["product"]["correct"]
    assert e["terms"]["offset"] == -157
    both = summarize([e, e])
    assert both["n"] == 2 and both["joint"] == 0
    assert both["product"]["correct"] == 2
    assert both["decrement"]["max_absolute_roundoff"] == 0


def test_numeric_table_reconstructed_and_tampering_detected(tmp_path):
    w = [0, 1, 0, -1]
    models = {k: ArithmeticUnits() for k in ("original", "crossed")}
    rules = {}
    for k, m in models.items():
        rules[k] = Formula(
            tuple(map(Q, m.multiply.tolist())), tuple(map(Q, m.add.flatten().tolist()))
        )
    rules["linear"] = Formula(rules["original"].multiply, tuple(w))
    inputs = [(220, 7, 314), (210, 4, 3), (220, 7, 314)]
    predictions = raw_table(inputs, models, w)
    assert len(predictions) == 2 and predictions[1]["linear"][1] == 6
    key = "supplied-7.json.gz"
    path = tmp_path / key
    compress(path, predictions)
    records = {key: file_sha(path)}
    good = check_table(tmp_path, records, 7, "supplied", inputs, rules)
    assert good[inputs[0]]["original"] == tuple(predictions[1]["original"])
    with pytest.raises(ValueError, match="disagree"):
        check_table(tmp_path, records, 7, "supplied", inputs[:1], rules)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        check_table(tmp_path, records, 7, "supplied", inputs, rules)


def test_inference_requires_closed_grid_and_a_first(tmp_path, monkeypatch):
    from blackstar.academy_ii.followup import inference as api

    def forbidden(*args):
        raise AssertionError("accessed a panel before validating the fits")

    monkeypatch.setattr(api, "load_panel", forbidden)
    with pytest.raises(ValueError, match="primary"):
        panels(tmp_path, "B", tmp_path, "digest", None)
    monkeypatch.setattr(api, "load_lock", lambda d: ({}, {"missing": {}}))
    with pytest.raises(FileNotFoundError, match="last.pt"):
        predict(tmp_path, tmp_path, tmp_path, "A", tmp_path / "logs")


def test_binary32_bounds_over_both_widths_and_decision_boundary():
    from blackstar.academy_ii.followup.diagnostics import enclose, exhaustive

    # Exact tie can round correctly for one parity and incorrectly for the other.
    x = (2089, 12, 314, 1)
    error, radius, kind = enclose([Q(0), Q(1), Q(0), Q(-1, 2)], x)
    assert error == Q(1, 2) and radius > 0 and kind == "unresolved"
    assert enclose([Q(0), Q(1), Q(0), Q(0)], x)[2] == "wrong"
    perfect = exhaustive({"multiply": [1, 1, 0, 0.25], "add": [[0], [1], [0], [-1]]})
    assert perfect["product_identity"]
    assert perfect["inputs"] == perfect["totals"]["correct"] == 4320
    assert perfect["totals"]["product_exact"] == 4320
    assert (
        perfect["totals"]["batch_changed_integer"]
        == perfect["totals"]["rational_changed_integer"]
        == 0
    )
    assert len(perfect["cells"]) == 54
