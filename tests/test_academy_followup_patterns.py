"""Test the separate, standard-library token audit without reading either released panel."""

import pytest

from blackstar.academy_ii.followup.panels import Case
from blackstar.academy_ii.followup.roles import reference
from blackstar.academy_ii.problems import row
from examples.audit_academy_patterns import copy_values, key, layout, parse, replay


@pytest.mark.parametrize(
    ("order", "expr"),
    [
        ("canonical", "3021*y**12+314"),
        ("commuted", "y**12*3021+314"),
        ("joint", "314+y**12*3021"),
        ("brackets", "314+(y**12)*3021"),
    ],
)
def test_independent_character_spans(order, expr):
    text = "diff " + expr
    tokens, tags, values = parse(text)
    case = Case(row("factorial", text, "36252*y**11"), order, "wide")
    assert list(tags) == reference(case)[1]
    assert copy_values(tokens, tags) == values
    assert values == {"coefficient": "3021", "degree": "12", "offset": "314", "variable": "y"}
    assert layout(text, "classes") == layout(text.replace("y", "x"), "classes")
    assert layout(text, "digits") != layout(text.replace("y", "x"), "digits")
    with pytest.raises(ValueError):
        parse(text + "+1")
    with pytest.raises(ValueError):
        copy_values(tokens, (*tags[:-1], 5))


def test_new_patterns_count_once_and_exact_values_can_hide_a_swap():
    rows, fields, tags = [], {}, []
    for text in ("diff 3333*x**3+0", "diff 3344*x**3+0"):
        tokens, y, labels = parse(text)
        predicted = list(y)
        left, right = predicted.index(1), predicted.index(2)
        predicted[left], predicted[right] = predicted[right], predicted[left]
        rows.append(("factorial", key(text), text, tokens, y, labels))
        fields[key(text)] = {"fields": copy_values(tokens, predicted)}
        tags.append(predicted)
    record = {
        "cells": {"all": {"n": 2, "correct_fields": 1}},
        "tokens": {"all": {"all_tags": 0}},
    }
    result, groups = replay("digits", rows, fields, tags, record)
    assert len(groups) == 1
    assert result["layouts"]["new"] == {
        "patterns": 1,
        "tag_variation": 0,
        "all_tags_by_pattern": 0,
        "fully_correct_layouts": [],
        "all_values_by_pattern": 0,
        "any_values_by_pattern": 1,
        "views": 2,
        "correct_fields": 1,
        "exact_tags": 0,
    }
    fields[rows[0][1]]["fields"]["coefficient"] = "1"
    with pytest.raises(ValueError, match="copy"):
        replay("digits", rows, fields, tags, record)
