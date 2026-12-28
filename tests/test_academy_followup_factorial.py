from fractions import Fraction as Q

import numpy as np

from blackstar.academy_ii.followup.factorial import OUTPUTS, PAIRED, render, transitions, trial
from blackstar.academy_ii.followup.numerics import SYSTEMS
from blackstar.academy_ii.followup.panels import Case
from blackstar.academy_ii.problems import row
from blackstar.generalization.interfaces import Fields

CASE = Case(row("factorial", "diff 310*x**7+3", "2170*x**6"), "canonical", "base")
GOLD = Fields(310, 7, 3, "x")


def table(key, p=2170, d=6):
    return {key: {s: (p, d) for s in SYSTEMS}}


def test_distinguish_complete_wrong_offset_and_missing_offset():
    good = table((310, 7, 3))
    perfect, _ = trial(CASE, GOLD, good, good)
    assert perfect["correct_fields"] == perfect["original_111"] == 1
    bad, _ = trial(CASE, Fields(310, 7, 4, "x"), table((310, 7, 4)), good)
    assert bad["E"] == bad["readable"] == bad["only_wrong_offset"] == 1
    assert bad["correct_fields"] == bad["E_fields_and_answer"] == 0
    missing, _ = trial(CASE, Fields(310, 7, None, "x"), {}, good)
    assert missing["E_abstain"] == missing["missing_offset"] == missing["rescue_offset"] == 1
    assert missing["E"] == missing["readable"] == missing["rescue_degree"] == 0
    assert missing["original_010"] == 1


def test_two_errors_can_cancel_and_one_repair_is_not_always_enough():
    wrong = table((310, 7, 3), p=1400)
    m, _ = trial(CASE, Fields(21, 7, 3, "x"), table((21, 7, 3)), wrong)
    assert m["rescue_coefficient"] == m["original_001"] == 1
    assert m["E"] == m["original_N"] == 0
    assert sum(m[f"original_{i:03b}"] for i in range(8)) == 1
    m, _ = trial(CASE, Fields(21, 9, 3, "x"), table((21, 9, 3), p=189, d=8), wrong)
    assert m["multiple_field_errors"] == m["original_000"] == 1
    assert m["rescue_coefficient"] == m["rescue_degree"] == 0
    m, _ = trial(CASE, GOLD, wrong, wrong)
    assert m["original_100"] == 1


def test_rendering_and_pair_denominators():
    assert render(GOLD, (123.5, 4.5)) == "124*x**4"
    assert render(GOLD, None) is None and render(GOLD, (1e10, 2)) is None
    # One identical wrong polynomial, one pair of abstentions, a loss and a gain.
    signals = np.asarray([[x] * len(PAIRED) for x in [0, 0, 0, 0, 1, 0, 0, 1]])
    wrong, good = ((Q(6), Q(3)),), ((Q(6), Q(2170)),)
    values = [
        dict.fromkeys(OUTPUTS, k) for k in (wrong, wrong, None, None, good, None, wrong, good)
    ]
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    counts = transitions(pairs, signals, values, True)
    assert counts["E"] == {
        "both": 0,
        "lost": 1,
        "gained": 1,
        "both_gradeable": 2,
        "consistent": 1,
    }
    assert "consistent" not in transitions(pairs, signals, values, False)["E"]


def test_equal_digits_in_the_wrong_roles_are_visible():
    from blackstar.academy_ii.followup.roles import confusion, reference

    c = Case(row("factorial", "diff 327*x**7+3", "2289*x**6"), "canonical", "base")
    ids, tags = reference(c)
    # Interchanging the final 7 in 327 with exponent 7 preserves both copied values.
    z = tags.copy()
    i, j = max(k for k, role in enumerate(tags) if role == 1), tags.index(2)
    z[i], z[j] = z[j], z[i]
    out = confusion([(ids, tags)], [z], [Fields(327, 7, 3, "x")], {"all": [0]})["all"]
    assert out["all_tags"] == 0 and out["exact_spans"] == [1, 0, 0, 1, 1]
    assert out["confusion"][1][2] == out["confusion"][2][1] == 1


def test_all_eight_diagnostic_cells_are_reachable():
    for code in range(8):
        # A wrong but readable offset preserves the exact derivative. A wrong
        # coefficient changes it. Keep the two lookup inputs distinct in both cases.
        predicted = Fields(310 if code & 4 else 31, 7, 4, "x")
        joint = table((predicted.coefficient, 7, 4), p=2170 if code & 1 else 2000)
        numeric = table((310, 7, 3), p=2170 if code & 2 else 2000)
        counts, _ = trial(CASE, predicted, joint, numeric)
        assert counts["correct_fields"] == 0
        assert all(counts[f"{s}_{code:03b}"] == 1 for s in SYSTEMS)
