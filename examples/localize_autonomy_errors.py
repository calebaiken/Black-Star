"""Pilot-informed post-fit location audit on the original pointer. No model calls."""

import argparse
import ast
from collections import Counter, defaultdict
from pathlib import Path

from blackstar.autonomy.design import Study
from blackstar.geometry.records import publish, read, require_hash

from .audit_autonomy_groups import _unwrapped, depends
from .repeat_composition import require


def sites(node, path=""):
    if not isinstance(node, ast.BinOp):
        return
    active = (depends(node.left), depends(node.right))
    idle = [arg for arg, on in zip((node.left, node.right), active, strict=True) if not on]
    style = (
        "neither"
        if not idle
        else "compound"
        if any(isinstance(a, ast.BinOp) for a in idle)
        else "literal"
    )
    yield (
        "root" if not path else "inner",
        type(node.op).__name__,
        "".join(str(int(v)) for v in active),
        style,
    )
    yield from sites(node.left, path + "0")
    yield from sites(node.right, path + "1")


def compare(p, q):
    require(len(p) == len(q) == 4, "missing address/operation/bindings")
    return {
        "opportunities": 1,
        "insertions": int(p[0] > q[0]),
        "omissions": int(p[0] < q[0]),
        "operation": int(p[1] != q[1]),
        "binding": int(p[2:] != q[2:]),
    }


def analyze(root, stage):
    study = Study("programs", root / "programs")
    spec = study.configuration()
    inputs = study.data(stage, "test")
    refs = study.data(stage, "reference")
    raw = study.root / stage / "predictions"
    review = study.archive / stage / "review"
    info = read(review / "analysis.json")
    observations = read(raw / "observations.json.gz")
    require_hash(observations, info["observations_sha256"], "original observations")
    ledger = read(review / "inference.json.gz")
    stats = defaultdict(Counter)
    all_errors = defaultdict(set)
    strata = defaultdict(set)
    cross = defaultdict(Counter)
    for seed in spec["stages"][stage]["seeds"]:
        key = f"pointer-{seed}-last"
        outputs = read(raw / f"{key}.json.gz")["outputs"]
        require_hash(outputs, ledger[key]["outputs_sha256"], "pointer prediction")

        def metrics(arm, seed=seed):
            return [
                r
                for r in observations
                if r["arm"] == arm and r["seed"] == seed and r["panel"] != "scope"
            ]

        for row, label, attempt, response, supplied in zip(
            inputs,
            refs,
            outputs["answers"],
            metrics("pointer"),
            metrics("given_address"),
            strict=True,
        ):
            tree = _unwrapped(row["text"])
            group, panel = label["shape"], label["panel"]
            axes = list(sites(tree))
            condition = "contrast" if axes[0] == ("root", "Sub", "01", "compound") else "other"
            require(
                response["group"] == supplied["group"] == group
                and response["view"] == supplied["view"] == label["view"],
                "wrong answer row",
            )
            actual = response["metrics"]
            original = actual["verified"]
            tag = (seed, panel, condition)
            strata[tag].add(group)
            if not actual["joint"]:
                all_errors[tag].add(group)
            stats[tag].update(
                views=1,
                incomplete_program=int(not actual["joint"]),
                failed=int(not original),
                repaired=int(not original and supplied["metrics"]["verified"]),
                broken=int(original and not supplied["metrics"]["verified"]),
            )
            for loc, p, t in zip(axes, attempt["program"], label["program"], strict=True):
                cross[(seed, panel, *loc)].update(compare(p, t))
    for key in stats:
        stats[key].update(shapes=len(strata[key]), shapes_with_error=len(all_errors[key]))
        require(
            stats[key]["views"] == 3 * spec["stages"][stage]["variants"] * stats[key]["shapes"],
            "not uniformly weighted",
        )
    return {
        "source": info["observations_sha256"],
        "by_root": [
            {"seed": s, "panel": p, "condition": c, **counts}
            for (s, p, c), counts in sorted(stats.items())
        ],
        "sites": [
            {"seed": s, "panel": p, "depth": d, "kind": k, "active": a, "inactive": i, **counts}
            for (s, p, d, k, a, i), counts in sorted(cross.items())
        ],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("first", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    publish(args.output, {stage: analyze(args.first, stage) for stage in ("pilot", "confirm")})
