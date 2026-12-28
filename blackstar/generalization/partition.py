"""Split commitments, disjointness checks and structure reuse diagnostics."""

import argparse
import ast
import hashlib
import json
import secrets
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from ..training import fingerprint
from .dataset import DEV_SEED, TESTS, VERSION, development, held_out, paired_views, render

FREEZE = Path("results/v05/partition_freeze.json")
PARTS = ("train", "validation", *TESTS)


def sha(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def tree_key(text, abstract=False, commutative=False):
    """Alpha-rename the sole variable. Flatten associative sums/products when sorting."""

    def parts(node):
        if isinstance(node, ast.Name):
            return ("v",)
        if isinstance(node, ast.Constant):
            return ("n",) if abstract else ("n", node.value)
        if isinstance(node, ast.UnaryOp):
            return type(node.op).__name__, parts(node.operand)
        if not isinstance(node, ast.BinOp):
            raise TypeError("unexpected generated tree")
        op = type(node.op).__name__
        children = [parts(node.left), parts(node.right)]
        if commutative and op in ("Add", "Mult"):
            children = sorted(u for c in children for u in (c[1:] if c[0] == op else [c]))
        return (op, *children)

    return parts(ast.parse(text, mode="eval").body)


def signatures(rows):
    result = defaultdict(set)
    for r in rows:
        source = r.prompt.removeprefix("diff ")
        tree = tree_key(source, abstract=True)
        solution = tree_key(r.answer, abstract=True)
        keys = {
            "text": r.prompt,
            "canonical_input": r.function,
            "commutative_input": tree_key(source, commutative=True),
            "target": r.answer,
            "canonical_target": r.derivative,
            "tree": tree,
            "canonical_structure": tree_key(r.function, abstract=True),
            "template": (r.variable, tree),
            "family": r.family,
            "derivation": ("power", "multiply", "decrement", "emit")
            if r.family == "monomial"
            else ("normalize", tree, "termwise_power", solution),
            "domain": r.domain,
        }
        if r.family == "monomial":
            keys.update(
                coefficient=r.coefficient,
                degree=r.degree,
                offset=r.offset,
                pair=(r.coefficient, r.degree),
                parameters=(r.coefficient, r.degree, r.offset),
            )
        for k, item in keys.items():
            result[k].add(item)
    return result


def verify_partitions(rows):
    """All primary records must be disjoint even after expansion and variable renaming."""
    sig = signatures(rows)
    for name in ("text", "canonical_input", "commutative_input", "target", "canonical_target"):
        if len(sig[name]) != len(rows):
            raise ValueError(f"repeated {name}")
    seen = signatures([r for r in rows if r.split == "train"])
    for r in rows:
        if r.split == "combination" and (
            r.coefficient not in seen["coefficient"] or r.degree not in seen["degree"]
        ):
            raise ValueError("combination split requires familiar parameters")
        if r.split in ("coefficient", "magnitude") and r.coefficient in seen["coefficient"]:
            raise ValueError("held-out coefficient appeared in training")
        if r.split in ("gap", "degree") and r.degree in seen["degree"]:
            raise ValueError("held-out exponent appeared in training")


def freeze(seed):
    public = development()
    test = held_out(seed)
    views = paired_views(test)
    verify_partitions(public + test)
    sets = {s: [r for r in public + test if r.split == s] for s in PARTS}
    sets.update(development=public, final=test, paired_views=views)
    return {
        "generator": VERSION,
        "development_seed": DEV_SEED,
        "seed_sha256": sha(seed),
        "splits": {
            s: {"count": len(values), "sha256": fingerprint(values)}
            for s, values in sets.items()
        },
    }


def public_rows():
    rows = development()
    frozen = json.loads(FREEZE.read_text())
    if (
        VERSION != frozen["generator"]
        or fingerprint(rows) != frozen["splits"]["development"]["sha256"]
    ):
        raise ValueError("development fingerprint changed")
    return rows


def release(seed_file):
    seed = int(Path(seed_file).read_text())
    current = freeze(seed)
    if current != json.loads(FREEZE.read_text()):
        raise ValueError("final split or seed differs from the commitment")
    return held_out(seed)


def historical_overlap(rows):
    """Compare to all 170 v0.3 targets using the old, restricted polynomial reader."""
    import sympy as sp

    from ..sentinel import ONE, parse
    from ..transfer import partitions

    prev = partitions()
    old = set()
    x = sp.Symbol("x")
    for r in prev:
        value = parse(r.answer, {"x": ONE, "y": ONE}).value.subs(sp.Symbol("y"), x)
        old.add(
            render({n: Fraction(int(c.p), int(c.q)) for (n,), c in sp.Poly(value, x).terms()})
        )
    return {
        "rows": len(prev),
        "input_text": len({r.prompt for r in prev} & {r.prompt for r in rows}),
        "target_text": len({r.answer for r in prev} & {r.answer for r in rows}),
        "canonical_target": len(old & {r.derivative for r in rows}),
    }


def inventory(test):
    rows = public_rows() + test
    verify_partitions(rows)
    views = paired_views(test)
    train = signatures([r for r in rows if r.split == "train"])

    def stats(items, reference):
        keys = signatures(items)
        return {
            "count": len(items),
            "distinct": {k: len(v) for k, v in keys.items()},
            "overlap": {k: len(v & reference[k]) for k, v in keys.items()},
        }

    groups = {s: stats([r for r in rows if r.split == s], train) for s in PARTS}
    return {
        "version": VERSION,
        "primary": stats(rows, train),
        "test": stats(test, train),
        "by_split_vs_train": groups,
        "diagnostic_views_vs_primary": stats(views, signatures(rows)),
        "primary_vs_v03": historical_overlap(rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=Path)
    p.add_argument("--create", action="store_true")
    p.add_argument("--inventory", type=Path)
    args = p.parse_args()
    if args.create:
        if args.inventory or FREEZE.exists():
            p.error("refuse to change a published split or inspect final data during creation")
        args.seed.parent.mkdir(parents=True, exist_ok=True)
        with args.seed.open("x") as file:
            file.write(str(secrets.randbits(128)))
        write(FREEZE, freeze(int(args.seed.read_text())))
    elif args.inventory:
        write(args.inventory, inventory(release(args.seed)))
    else:
        release(args.seed)
        print("All partition hashes match")
