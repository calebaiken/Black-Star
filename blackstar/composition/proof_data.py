"""New proof tasks. Compact-rule imitation labels are confined to development examples."""

import random
from collections import defaultdict

from ..generalization.grading import coefficients
from ..generalization.partition import sha
from ..geometry.records import read
from .algebra_data import layout
from .derivations import check_move, compact, context, moves, normal
from .design import STAGES, Study
from .expressions import Expr, Op, parse

# The metacharacters a..f are distinct positive integers. v is the only variable.
TRAIN = (
    "(v+a)*(b+c)",
    "((a-b)+c)*(v-d)",
    "(a*v+b)*(c*d)",
    "(v+a*b)**2",
    "(a+b)*(v-c)**2",
    "((a+b)*v)*(v+d)",
    "((v-a)*(v-b))*(c+0)",
    "(v-(a-b))*(v+(c-d))",
)
VALIDATION = ("((a*b)+c)*((v-d)+e)", "(v+(a+b))**2")
TEST = {
    "smoke": (
        "((a*b)-c)*(v+d)",
        "(a-b)*((v+c)*d)",
        "(v+a-b)**2",
        "((a-b)*v)*(c+d)",
        "(a*b)*(v+(c-d))",
    ),
    "pilot": (
        "(v-(a+b))*(c*d+e)",
        "((v+a)*b)*(v+(c-d))",
        "((a-b)*(v+c))**2",
        "(v+(a-a))*(v+b*c)",
        "((v-(a+b))*(v-c*d))*(e+f)",
    ),
    "confirm": (
        "(v+a*b)*((c+d)-e)",
        "(v-a*b)*((c-d)+v)",
        "((a+b)*(v-c))**2",
        "(v+a*b)*(v-c*(d-d))",
        "((v+a*b)*(v-(c+d)))*(e-f)",
    ),
}
FAMILIES = ("nested", "paired", "square", "zero", "chain")


def _history():
    base = Study("algebra")
    history = read(base.root / "prior.json.gz")
    old = {tuple(map(tuple, p)) for p in history["polynomials"]}
    layouts = set(history["layouts"])
    for stage in STAGES:
        for role in ("development", "test"):
            for group in base.data(stage, role)["algebra"].values():
                for row in group:
                    for key in ("polynomial", "derivative"):
                        old.add(tuple((str(j), c) for j, c in row[key]))
                    layouts.update(layout(v["prompt"]) for v in row["views"])
    return old, layouts


def _source(template, rng, variable, high):
    lo, hi = (38, 68) if high else (3, 33)
    operands = rng.sample(range(lo, hi + 1), 6)
    substitution = dict(zip("abcdef", map(str, operands), strict=True))
    tree = parse("".join(substitution.get(c, variable if c == "v" else c) for c in template))

    def reorder(x):
        if not x.children:
            return x
        parts = [reorder(p) for p in x.children]
        if x.op in (Op.ADD, Op.MUL) and rng.randrange(2):
            parts.reverse()
        return Expr.combine(x.op, *parts)

    return reorder(tree)


def canonical(text, name):
    labels = coefficients(text, name, "real")
    if labels is None:
        raise ArithmeticError("outside independent rational grader")
    return tuple((str(j), str(c)) for j, c in labels)


def _examples(template, count, rng, variable, used, role):
    result = []
    for i in range(count):
        for _ in range(1000):
            expr = _source(template, rng, variable, role == "test" and i % 2 == 1)
            source = expr.render()
            key = canonical(source, variable)
            if key and key not in used:
                break
        else:
            raise ArithmeticError("canonical draw limit")
        used.add(key)
        ctx = context(expr)
        if normal(expr):
            raise ValueError("normal source")
        row = {"id": sha(key)[:20], "source": source, "symbol": variable, "reference": key}
        if role != "test":
            actions = moves(expr)
            if len(actions) < 2:
                raise ValueError(f"ambiguous training choice required {source}")
            label = min(range(len(actions)), key=lambda j: compact(actions[j]))
            proof = check_move(expr, actions[label], ctx)
            if not proof.accepted:
                raise ArithmeticError("unverified teacher action")
            row.update(
                label=label, teacher=proof.step.result, verification=proof.report.to_dict()
            )
        result.append(row)
    return result


def _bank(plan, spec, seed):
    rng = random.Random(f"proof-batch-{seed}")
    n, batch = spec["train"], plan["training"]["batch"]
    steps = spec.get("steps", plan["training"]["steps"])
    if n % batch or steps * batch % n:
        raise ValueError("incomplete pass")
    sequence = []
    for _ in range(steps * batch // n):
        ids = rng.sample(range(n), n)
        sequence.extend(ids[i : i + batch] for i in range(0, n, batch))
    return sequence


def design(plan):
    used, previous_layouts = _history()
    prior = len(used)
    trees, layouts = defaultdict(set), defaultdict(set)
    counts = {}
    records = {}
    for stage, spec in plan["stages"].items():
        rng = random.Random(spec["draw"])
        groups = {}
        for role, templates in (
            ("train", TRAIN),
            ("validation", VALIDATION),
            ("test", TEST[stage]),
        ):
            rows = []
            name = stage if role == "test" else role
            for i, template in enumerate(templates):
                n = spec["per_family"] if role == "test" else spec[role] // len(templates)
                symbol = (
                    {"smoke": "z", "pilot": "t", "confirm": "w"}[stage]
                    if role == "test"
                    else "x"
                )
                subset = _examples(template, n, rng, symbol, used, role)
                for row in subset:
                    text = row["source"]
                    trees[name].add(parse(text).key(abstract=True))
                    layouts[name].add(layout("diff " + text))
                    row["family"] = FAMILIES[i] if role == "test" else f"{role}-{i}"
                rows.extend(subset)
            groups[role] = rows
        counts[stage] = {k: len(rows) for k, rows in groups.items()}
        records[f"{stage}_test"] = groups.pop("test")
        records[f"{stage}_development"] = groups
        records[f"{stage}_banks"] = {str(i): _bank(plan, spec, i) for i in spec["seeds"]}
    for axis in (layouts, trees):
        if len(set.union(*axis.values())) != sum(map(len, axis.values())):
            raise ValueError("reused layout or tree across development and held-out roles")
    if any(previous_layouts & layouts[k] for k in STAGES):
        raise ValueError("previously released test layout")
    return records, {
        "templates": {k: len(v) for k, v in trees.items()},
        "anonymized_layouts": {k: len(v) for k, v in layouts.items()},
        "prior_keys": prior,
        "new_canonical_groups": len(used) - prior,
        "teacher_calls": sum(row["train"] + row["validation"] for row in counts.values()),
        "counts": counts,
        "historical_overlap": 0,
    }
