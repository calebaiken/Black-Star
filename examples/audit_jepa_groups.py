"""Post-fit independent exclusion audit. No imports from Black Star or its generators."""

import argparse
import ast
import json
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from .regrade_algebra import _dual, _parse
from .repeat_composition import digest, read, require

ROOT = Path("results")
STAGES = ("smoke", "pilot", "confirm")


def block(study, stage, kind):
    folder = ROOT / study / "design"
    key = f"{stage}_{kind}"
    values = read(folder / (key + ".json.gz"))
    require(read(folder / "index.json")["records"][key] == digest(values), key)
    return values


def shape(r):
    """Ignore edge labels, point order, orientation and scale. Work in integers."""
    distances = sorted(
        (x - u) ** 2 + (y - v) ** 2 for (x, y), (u, v) in combinations(r["q"], 2)
    )
    require(distances[0] > 0, "coincident graph")
    return tuple(Fraction(s, distances[0]) for s in distances)


def physical():
    radii, shapes = set(), set()
    for stage in STAGES:
        for role in ("test", "development"):
            for p in block("geometry", stage, role).values():
                radii.update(r["radius"] for r in p["oscillator"])
                shapes.update(map(shape, p["graph"]))
            for study in ("physics", "restoring"):
                for system, panels in block("composition/" + study, stage, role).items():
                    for panel in panels.values():
                        if system == "graph":
                            shapes.update(map(shape, panel["inputs"]))
                        else:
                            radii.update(r["radius"] for r in panel["inputs"])
    old = len(radii), len(shapes)
    counts = {}
    for study in ("harmonic", "transfer"):
        before = len(radii), len(shapes)
        for stage in STAGES:
            for role in ("development", "inputs"):
                for system, panels in block("jepa/" + study, stage, role).items():
                    for panel in panels.values():
                        rows = panel["inputs"] if role == "development" else panel
                        for r in rows:
                            if system == "graph":
                                key = shape(r)
                                require(key not in shapes, "reused graph shape")
                                shapes.add(key)
                            else:
                                key = r["radius"]
                                require(key not in radii, "reused turning level")
                                radii.add(key)
        counts[study] = {"radii": len(radii) - before[0], "shapes": len(shapes) - before[1]}
    return {"prior_radii": old[0], "prior_shapes": old[1], **counts}


def historical(values):
    """Only polynomials of degree at most nine can equal a new X polynomial."""
    items = [(Fraction(k), Fraction(c)) for k, c in values]
    if any(k.denominator != 1 or not 0 <= k <= 9 for k, c in items if c):
        return None
    return tuple(sum(c * i ** int(k) for k, c in items if c) for i in range(10))


@lru_cache(maxsize=16384)
def polynomial(text, v):
    t = _parse(text)
    values = [_dual(t, v, x) for x in range(10)]
    require(max(degree for _, _, degree in values) <= 9, "unisolvent point limit")
    return tuple(y for y, _, _ in values), tuple(dy for _, dy, _ in values)


def prior_math():
    used = {
        historical(p) for p in read(ROOT / "composition/algebra/prior.json.gz")["polynomials"]
    }
    for stage in STAGES:
        for role in ("development", "test"):
            for rows in block("composition/algebra", stage, role)["algebra"].values():
                for r in rows:
                    used.update(historical(r[k]) for k in ("polynomial", "derivative"))
            proof = block("composition/proof", stage, role)
            parts = proof.values() if role == "development" else [proof]
            for rows in parts:
                used.update(historical(r["reference"]) for r in rows)
            for rows in block("composition/locality", stage, role).values():
                for r in rows:
                    text, v = r["prompt"][5:], r["fields"]["variable"]
                    root = _parse(text)
                    if _dual(root, v, 0)[2] <= 9:
                        used.update(polynomial(text, v))
                    else:
                        # A degree-ten input can have a degree-nine derivative.
                        if _dual(root, v, 0)[2] == 10:
                            used.add(tuple(_dual(root, v, x)[1] for x in range(10)))
    used.discard(None)
    return used


def structure(t):
    """Independent variadic associative-commutative input representation."""
    if isinstance(t, ast.Name):
        return ("v",)
    if isinstance(t, (ast.Constant, ast.UnaryOp)):
        return ("c",)
    require(isinstance(t, ast.BinOp), "unknown node")
    op = type(t.op).__name__
    children = [structure(t.left), structure(t.right)]
    if op in ("Add", "Mult"):
        children = sorted(
            d for node in children for d in (node[1:] if node[0] == op else [node])
        )
    return (op, *children)


def expressions():
    old = prior_math()
    before = len(old)
    roles = set()
    development = set()
    reserved = {}
    for stage in STAGES:
        train = block("jepa/trees", stage, "development")
        tests = block("jepa/trees", stage, "inputs")
        truth = block("jepa/trees", stage, "reference")
        require(
            tests["strict"] == tests["bridge"] and truth["strict"] == truth["bridge"],
            "unpaired X evaluation",
        )
        blocks = list(train["strict"].items())
        # These are the only additional inputs in the intervention.
        for key, rows in train["bridge"].items():
            other = train["strict"][key]
            blocks.append((key, [x for x, y in zip(rows, other, strict=True) if x != y]))
        for panel, rows in tests["strict"].items():
            require(all(list(r) == ["prompt"] for r in rows), "target data in context")
            blocks.append(
                (panel, [{**x, **y} for x, y in zip(rows, truth["strict"][panel], strict=True)])
            )
        for panel, items in blocks:
            for r in items:
                v = r["fields"]["variable"]
                prompt = r["prompt"][5:]
                key = structure(_parse(prompt))
                if panel in ("combo", "novel"):
                    reserved.setdefault((stage, panel), set()).add(key)
                elif panel == "seen":
                    require(key in development, "missing seen shape")
                else:
                    development.add(key)
                raw, deriv = polynomial(prompt, v)
                times = tuple(x * y for x, y in enumerate(raw))
                d, m = (polynomial(s[5:], v)[0] for s in r["future"])
                require(d == deriv == historical(r["derivative"]) and m == times, "wrong map")
                for signature in (raw, d, m):
                    require(
                        signature not in old and signature not in roles,
                        "repeated numeric polynomial",
                    )
                    roles.add(signature)
    unseen = set.union(*reserved.values())
    require(
        sum(map(len, reserved.values())) == len(unseen) and not development & unseen,
        "training or evaluation tree collision",
    )
    return {
        "prior_comparable_polynomials": before,
        "ordered_values_per_polynomial": 10,
        "new_sources": len(roles) // 3,
        "new_polynomials": len(roles),
        "held_structures": len(unseen),
    }


def audit():
    return {"physical": physical(), "trees": expressions()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit()
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text + "\n")
