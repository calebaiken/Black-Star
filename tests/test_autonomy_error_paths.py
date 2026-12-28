"""Signed derivative attribution must distinguish redundant decisions from cancellation."""

import pytest

from examples.explain_autonomy_sites import classify

STOP = (0, 0, 0, 0)
LEFT = (0, 1, 1, 0)
BOTH = (1, 1, 1, 1)


@pytest.mark.parametrize(
    "text,answer,plan,expected",
    [
        ("x+2", "0", (STOP,), ("wrong", 0, [0], [0])),
        ("x+(2+3)", "1", (LEFT, STOP), ("canonical", 0, [], [])),
        ("x+(2+3)", "1", (LEFT, (0, 1, 0, 0)), ("inactive_only", 0, [], [])),
        ("x+(2+3)", "1", (BOTH, STOP), ("active_exact", 1, [], [])),
        ("x+(x-x)", "1", (LEFT, (0, 2, 1, 0)), ("dead_path", -1, [1], [])),
        ("(x+x)-(x+x)", "0", ((1, 2, 1, 1), LEFT, LEFT), ("cancellation", 0, [1, 2], [1, 2])),
        ("(x*3)**2", "6*x", ((0, 4, 1, 0), (0, 3, 1, 0)), ("wrong", -1, [0], [0])),
        ("(x*3)**2", "18*x", ((1, 4, 1, 0), (0, 3, 1, 0)), ("canonical", 0, [], [])),
    ],
)
def test_legal_signed_paths(text, answer, plan, expected):
    assert classify(text, answer, plan) == expected


def test_explanation_never_repairs_an_inconsistent_archive():
    with pytest.raises(ValueError, match="polynomial disagreement"):
        classify("x+2", "1", (STOP,))
    with pytest.raises(ValueError, match="inconsistent stop"):
        classify("x+2", "0", ((0, 0, 1, 0),))
    with pytest.raises(ValueError, match="program length"):
        classify("x+2", "0", ())


def test_archived_error_witnesses_are_replayable():
    from pathlib import Path

    from examples.explain_autonomy_sites import CATEGORIES, read

    folder = Path("results/autonomy/sites")
    output = read(folder / "explanation.json")
    missing = read(folder / "abstentions.json")
    for stage, n in (("pilot", 108), ("confirm", 324)):
        for job, counts in output[stage]["jobs"].items():
            assert sum(counts[k] for k in CATEGORIES) == counts["expressions"] == n
            if counts["no_answer"]:
                assert missing[stage][job.split("-")[0]]["answer"] is None
        for arm in output[stage]["examples"].values():
            for category, row in arm.items():
                result = classify(row["text"], row["answer"], tuple(map(tuple, row["program"])))
                assert (result[0], *result[2:]) == (
                    category,
                    row["nonzero_local"],
                    row["nonzero_at_root"],
                )
