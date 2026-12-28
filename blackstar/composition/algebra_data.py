"""Fresh polynomial groups and independent signed primitive grids. No models or fit code."""

import itertools
import math
import random
import re
from collections import Counter
from fractions import Fraction as Q

from ..generalization.grading import coefficients
from ..generalization.interfaces import OTHER, VARIABLE, A, B, N
from ..generalization.partition import sha
from ..nano import T, prompt_ids
from .expressions import parse

BITS = {"power": (0, 0), "shift": (1, 0), "product": (0, 1), "composition": (1, 1)}
SPLITS = ("layout", "negative", "magnitude", "degree", "rational", "compose")
SIGNS = ((1, 1), (-1, 1), (1, -1))
VIEWS = ("anchor", "rename", "reorder")


def layout(prompt):
    """Remove widths, names and spaces. Preserve operator order and the original punctuation."""
    return re.sub("[a-z]", "v", re.sub("[0-9]+", "#", prompt[5:])).replace(" ", "")


def _source(family, a, n, b, v, order):
    """Independently annotated literals. Each brace delimits a source role for supervision."""
    shift, product = BITS[family]
    # Train with 00,11 for (order of addition, order of multiplication).
    # Evaluate 01,10. Validation has a distinct presentation.
    add_first, factor_last = divmod(order % 4, 2)
    base = "{b}+{v}" if add_first else "{v}+{b}"
    power = ("(" + base + ")" if shift else "{v}") + "**{n}"
    term = power + "*{a}" if factor_last else "{a}*" + power
    expr = term if shift else ("{b}+" + term if add_first else term + "+{b}")
    if product:
        expr = "(" + expr + ")*{v}" if add_first else "{v}*(" + expr + ")"
    if order >= 4:
        expr = "(" + expr + ")"
    fields = {"a": (A, a), "n": (N, n), "b": (B, b), "v": (VARIABLE, v)}
    text = "diff "
    tags = [shift] + [OTHER] * len(T.encode(text))
    for part in re.split(r"(\{.\})", expr):
        role, value = fields[part[1]] if part.startswith("{") else (OTHER, part)
        wrap = role in (A, B)
        if wrap:
            tags.append(OTHER)
        tags.extend([role] * len(T.encode(str(value))))
        if wrap:
            tags.append(OTHER)
        text += f"({value})" if wrap else str(value)
    tags.append(product)
    if len(tags) != len(prompt_ids(text)):
        raise ArithmeticError("token alignment failed")
    return text, tags


def _polynomial(family, a, n, b):
    """Binomial theorem, then a coefficient index shift. Independent of any parser or solver."""
    shift, product = BITS[family]
    if shift:
        f = {j: a * math.comb(n, j) * b ** (n - j) for j in range(n + 1)}
    else:
        f = {0: Q(b), n: a}
    f = {j + product: c for j, c in f.items()}
    return f, {j - 1: j * c for j, c in f.items() if j}


def _answer(family, a, n, b, v):
    """Short supervised target for the autoregressive baseline only."""
    shift, product = BITS[family]
    atom = f"({v}+{b})" if shift else v
    prime = f"{a * n}*{atom}**{n - 1}"
    if not product:
        return prime
    value = f"{a}*{atom}**{n}" + ("" if shift else f"+{b}")
    return f"{value}+{v}*{prime}"


def polynomial_key(terms):
    return [[k, str(v)] for k, v in sorted(terms.items(), reverse=True) if v]


def math_groups(plan):
    used = set()
    out = {}
    for stage, cfg in plan["stages"].items():
        rng = random.Random(cfg["draw"])
        catalogue = {}
        for split in ("train", "validation", *SPLITS):
            cases = []
            count = {
                "train": cfg["per_family"],
                "validation": cfg["validation"],
                "layout": cfg["layout"],
                "compose": cfg["compose"],
            }.get(split, cfg["shift"])
            families = ["composition"] if split == "compose" else plan["families"]
            for family in families:
                for i in range(count):
                    sa, sb = (-1, -1) if split == "negative" else SIGNS[i % 3]
                    for _ in range(1000):
                        lo, hi = (50_000, 89_999) if split == "magnitude" else (5000, 8999)
                        a = Q(sa * rng.randint(lo, hi))
                        if split == "rational":
                            a = Q(sa * (2 * abs(int(a)) + 1), 2)
                        b = sb * rng.randint(5000, 8999)
                        n = rng.randint(7, 9) if split == "degree" else rng.randint(2, 6)
                        f, df = map(polynomial_key, _polynomial(family, a, n, b))
                        keys = {sha(f), sha(df)}
                        if not used.intersection(keys) and len(keys) == 2 and abs(a) != abs(b):
                            used.update(keys)
                            break
                    else:
                        raise ArithmeticError("ran out of disjoint polynomials")
                    first = rng.choice("xt")
                    if split in ("train", "validation"):
                        order = rng.choice([0, 3]) + 4 * int(split == "validation")
                        choices = [("anchor", first, order)]
                    else:
                        order = rng.choice([1, 2])
                        choices = [
                            ("anchor", first, order),
                            ("rename", rng.choice("wz"), order),
                            ("reorder", first, 3 - order),
                        ]
                    views = []
                    for kind, v, idx in choices:
                        text, tags = _source(family, a, n, b, v, idx)
                        views.append(
                            {
                                "kind": kind,
                                "name": v,
                                "prompt": text,
                                "tags": tags,
                                "answer": _answer(family, a, n, b, v),
                            }
                        )
                    cases.append(
                        {
                            "group": sha(df)[:20],
                            "family": family,
                            "a": str(a),
                            "n": n,
                            "b": b,
                            "polynomial": f,
                            "derivative": df,
                            "views": views,
                        }
                    )
            catalogue[split] = cases
        out[stage] = catalogue
    return out


def audit_math(data, plan):
    """Exact canonical input AND target exclusions. Variants share one unit of inference."""
    reserved, names, stats = set(), set(), {}
    layouts = {"train": set(), "validation": set(), "test": set()}
    trees = {name: set() for name in ("train", "validation", *SPLITS)}
    for stage, parts in data.items():
        stats[stage] = {}
        for split, groups in parts.items():
            role = split if split in layouts else "test"
            local = set()
            for row in groups:
                f, df = row["polynomial"], row["derivative"]
                keys = {sha(f), sha(df)}
                if (
                    len(keys) != 2
                    or reserved.intersection(keys)
                    or row["group"] != sha(df)[:20]
                    or row["group"] in names
                    or df != [[j - 1, str(j * Q(c))] for j, c in f if j]
                ):
                    raise ValueError("duplicated polynomial group or wrong derivative")
                reserved.update(keys)
                names.add(row["group"])
                if [u["kind"] for u in row["views"]] != list(
                    VIEWS[: 3 if role == "test" else 1]
                ):
                    raise ValueError("missing view")
                for view in row["views"]:
                    src, v = view["prompt"], view["name"]
                    ids = prompt_ids(src)
                    if (
                        len(ids) != len(view["tags"])
                        or len(ids) > plan["reader"]["context"]
                        or len(T.encode(view["answer"])) >= plan["decode_limit"]
                        or len(ids) + plan["decode_limit"] > plan["decoder"]["context"]
                    ):
                        raise ValueError("data exceed context or decoding limits")
                    local.add(layout(src))
                    tree = parse(src[5:])
                    trees[split].add(tree.key(abstract=True))
                    if tree.variables != {v}:
                        raise ValueError("variable mismatch")
                    for text, expected in ((src[5:], f), (view["answer"], df)):
                        actual = coefficients(text, v, "real")
                        if actual is None or polynomial_key(dict(actual)) != expected:
                            raise ValueError("independent answer or input check failed")
            layouts[role].update(local)
            stats[stage][split] = {
                "groups": len(groups),
                "prompts": sum(len(x["views"]) for x in groups),
                "families": dict(Counter(x["family"] for x in groups)),
                "layouts": len(local),
                "sha256": sha(groups),
            }
    if any(a & b for a, b in itertools.combinations(layouts.values(), 2)):
        raise ValueError("anonymized layouts reused between development and evaluation")
    if trees["compose"].intersection(trees["train"]):
        raise ValueError("composition tree in training")
    return {
        "stages": stats,
        "canonical_polynomials": len(reserved),
        "target_groups": len(names),
        "ordered_anonymized_layouts": {k: sorted(v) for k, v in layouts.items()},
        "ac_tree_counts": {k: len(v) for k, v in trees.items()},
        "novel_ac_trees": {k: len(v - trees["train"]) for k, v in trees.items()},
    }


def signed_grids(plan):
    """The sign triples are a full factorial over each magnitude triple."""
    panels = {}
    seen = set()
    for stage, cfg in plan["stages"].items():
        rng = random.Random(f"arith-{cfg['draw']}")
        panels[stage] = {}
        for split, degrees, magnitudes, offsets in (
            ("train", range(2, 6), 10, [2, 7]),
            ("validation", [6], 4, [4]),
            ("transfer", range(7, 11), 12, [3, 6]),
            ("scale", range(7, 11), 12, [5171, 8123]),
        ):
            rows = []
            lo, hi = (5000, 8999) if split == "scale" else (11, 499)
            if split == "train":
                hi = 99
            elif split in ("validation", "transfer"):
                lo = 100
            pool = [i for i in range(lo, hi + 1) if i not in seen]
            picks = rng.sample(pool, magnitudes)
            seen.update(picks)
            for n in degrees:
                for a in picks:
                    for b in offsets:
                        for sa, sn, sb in itertools.product((-1, 1), repeat=3):
                            x = [a * sa, n * sn, b * sb, 1]
                            rows.append({"x": x, "y": [x[0] * x[1], x[1] - 1]})
            panels[stage][split] = rows
    return panels


def _batches(rng, indices, batch, passes):
    if len(indices) % batch:
        raise ValueError("whole batches required")
    for _ in range(passes):
        order = rng.sample(indices, len(indices))
        for i in range(0, len(order), batch):
            yield order[i : i + batch]


def banks(plan, stage, seed):
    """Move intact batches. Every family retains its own within-family presentation order."""
    cfg = plan["stages"][stage]
    batch = plan["training"]["batch"]
    family = cfg["per_family"]
    steps = plan["training"]["steps"]
    rng = random.Random(f"role-{seed}")
    count = family * 3
    if steps * batch % count or plan["practice_steps"] * batch % count:
        raise ValueError("curriculum must comprise full passes")
    epochs = 1 if stage == "smoke" else steps * batch // count
    suffix = 1 if stage == "smoke" else plan["practice_steps"] // 3
    streams = [
        list(_batches(rng, range(i * family, (i + 1) * family), batch, epochs))
        for i in range(3)
    ]
    early = len(streams[0]) - suffix
    if stage == "smoke":
        # Exercise early and common blocks for all three families in six minibatches.
        streams = [s + s for s in streams]
        early = 1
    labels = [i for i in range(3) for _ in range(early)]
    shuffled = rng.sample(labels, len(labels))
    cycle = [0, 1, 2] * early
    final = [0, 1, 2] * suffix
    out = {}
    for name, order in zip(
        ("shuffle", "strict", "reverse", "cycle"), (shuffled, labels, labels[::-1], cycle)
    ):
        streams_iter = list(map(iter, streams))
        out[name] = [next(streams_iter[i]) for i in order + final]
    n = 640
    steps = plan["arithmetic_steps"]
    run = list(_batches(rng, range(n), batch, steps * batch // n))
    out["arithmetic"] = run[: cfg.get("steps", steps)]
    return out


def audit_history(catalogues, audit, prior):
    keys = {
        tuple((str(j), c) for j, c in row[part])
        for groups in catalogues.values()
        for cases in groups.values()
        for row in cases
        for part in ("polynomial", "derivative")
    }
    old = {tuple(map(tuple, item)) for item in prior["polynomials"]}
    overlap = set(prior["layouts"]) & set(audit["ordered_anonymized_layouts"]["test"])
    if keys & old or overlap:
        raise ValueError(
            f"historical polynomial or masked evaluation pattern reused: {overlap}"
        )
    return {
        "prior_rows": prior["derivative_rows"],
        "prior_keys": len(old),
        "prior_sha256": sha(prior),
        "canonical_overlap": 0,
        "prior_layouts_in_test": 0,
    }


def audit_signed(data):
    """Full factorial in each split. Degree labels deliberately repeat within a split."""
    seen = set()
    report = {}
    for stage, parts in data.items():
        targets = set()
        report[stage] = {}
        for split in ("train", "validation", "transfer", "scale"):
            rows = parts[split]
            support = [{row["x"][i] for row in rows} for i in range(3)]
            grid = set(itertools.product(*support))
            pairs = {(abs(a), abs(n)) for a, n, b in grid}
            if (
                len(grid) != len(rows)
                or grid != {tuple(row["x"][:3]) for row in rows}
                or any({-x for x in axis} != axis for axis in support)
                or any(r["x"][3:] != [1] for r in rows)
                or any(r["y"] != [r["x"][0] * r["x"][1], r["x"][1] - 1] for r in rows)
                or seen & pairs
            ):
                raise ValueError("signed operand grid, target or group exclusion failed")
            seen.update(pairs)
            labels = {(i, y) for r in rows for i, y in enumerate(r["y"])}
            if split == "train":
                targets = labels
            elif targets & labels:
                raise ValueError("primitive training target repeated in evaluation")
            report[stage][split] = {
                "rows": len(rows),
                "signed_levels": list(map(len, support)),
                "distinct_products": len({r["y"][0] for r in rows}),
                "distinct_decrements": len({r["y"][1] for r in rows}),
                "sha256": sha(rows),
            }
    return report


def design(plan, prior):
    math_data, grid = math_groups(plan), signed_grids(plan)
    audit = audit_math(math_data, plan)
    audit["history"] = audit_history(math_data, audit, prior)
    audit["arithmetic"] = audit_signed(grid)
    records = {}
    for stage, cfg in plan["stages"].items():
        for name, splits in (
            ("development", ("train", "validation")),
            ("test", SPLITS),
        ):
            records[f"{stage}_{name}"] = {
                "algebra": {s: math_data[stage][s] for s in splits},
                "units": {
                    s: grid[stage][s]
                    for s in (splits if name == "development" else ("transfer", "scale"))
                },
            }
        records[f"{stage}_banks"] = {str(i): banks(plan, stage, i) for i in cfg["seeds"]}
    return records, audit
