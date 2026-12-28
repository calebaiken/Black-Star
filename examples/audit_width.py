"""Measure how many held-out prompts become familiar after hiding digit identities."""

import argparse
import json
from pathlib import Path

from blackstar.generalization.followup import tagged_operands
from blackstar.generalization.metrics import stats
from blackstar.generalization.partition import public_rows, write
from blackstar.generalization.width_data import configuration, release
from blackstar.generalization.width_train import encode, variants
from blackstar.nano import T, prompt_ids


def template(ids):
    zero, nine = T.encode("09")
    return tuple(zero if zero <= t <= nine else t for t in ids)


def overlap(rows, observed, cfg):
    train = [r for r in public_rows() if r.split == "train"]
    cells = {}
    test = set()
    for row in rows:
        cell = f"{row.variable}/{row.order}/{row.widths}"
        ids = tuple(prompt_ids(row.prompt))
        shape = template(ids)
        if cells.setdefault(cell, shape) != shape:
            raise ValueError("cell does not have a unique masked input")
        test.add(ids)
    if len(set(cells.values())) != len(cells):
        raise ValueError("different cells map to one masked input")
    report = {}
    for exposure in cfg["exposures"]:
        inputs = set()
        patterns = set()
        for item in set(variants(train, exposure)):
            source, _ = tagged_operands(*item)
            ids = tuple(source.tolist())
            key = template(ids)
            if tuple(encode(source, "fixed_masked").tolist()) != key:
                raise ValueError("digit masking mismatch")
            inputs.add(ids)
            patterns.add(key)
        familiar = {k for k, shape in cells.items() if shape in patterns}
        entry = {
            "train_text": len(inputs),
            "train_masked": len(patterns),
            "test_text": len(test),
            "test_masked": len(cells),
            "raw_text_overlap": len(inputs & test),
            "masked_overlap": len(familiar),
            "primary_shape_seen": observed["primary"] in familiar,
        }
        for group, selected in (("familiar", familiar), ("novel", cells.keys() - familiar)):
            scores = {}
            for encoding in cfg["encodings"]:
                key = exposure + "_" + encoding
                data = [r[key]["groups"] for r in observed["runs"]]
                counts = {sum(r[g]["count"] for g in selected) for r in data}
                if len(counts) != 1:
                    raise ValueError("unmatched cases")
                scores["count"] = counts.pop()
                scores[encoding] = stats(
                    [sum(r[g]["parse"] for g in selected) / scores["count"] for r in data]
                )
            entry[group] = scores
        report[exposure] = entry
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--records", type=Path, default=Path("results/v05"))
    args = p.parse_args()
    root = Path("results/v05")
    rows = release(root / "width.seed")
    observed = json.loads((args.records / "width.json").read_text())
    write(args.output, overlap(rows, observed, configuration()))
