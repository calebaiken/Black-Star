"""Paired leaf exchanges. No public or earlier test examples are reused for learning."""

import random
from pathlib import Path

from ..composition.algebra_data import layout
from ..composition.design import STAGES
from ..composition.expressions import Expr, Invalid, Op, Unsupported
from ..generalization.partition import sha
from ..geometry.records import read, require_hash
from . import programs_data, search_data
from .calculus import has_motif, request
from .design import ARCHIVE, epochs
from .rewrites import Goal


def _original(module, name):
    plan = read(Path(f"configs/autonomy_{name}.json"))
    index = read(ARCHIVE / name / "design/index.json")
    require_hash(plan, index["config_sha256"], "previous generator")
    data, _ = module.design(plan)
    for key, digest in index["records"].items():
        require_hash(data[key], digest, key)
    return data


def _pool(programs, proofs):
    used, layouts, shapes, _ = programs_data.previous()
    for stage in STAGES:
        dev = programs[stage + "_development"]
        for r in [*dev["train"], *dev["validation"], *dev["replacements"].values()]:
            used.update((r["source"], r["target"]))
            for v in r["views"]:
                shapes.add(request(**v).expression.key(abstract=True))
                layouts.add(layout("diff " + v["text"]))
        for v, r in zip(programs[stage + "_test"], programs[stage + "_reference"], strict=True):
            q = request(**v)
            used.update(
                (search_data._canonical(v["text"], q.variable, v["domain"]), r["target"])
            )
            if q.divide:
                used.add(search_data._canonical(q.expression.render(), q.variable, "real"))
            shapes.add(q.expression.key(abstract=True))
            layouts.add(layout("diff " + v["text"]))
        for role in ("development", "test"):
            for examples in proofs[stage + "_" + role].values():
                for row in examples:
                    goal = Goal.read(row["source"], row["target"], row["assumption"])
                    (v,) = goal.start.tree.variables
                    used.add(search_data._canonical(row["source"], v, row["assumption"]))
                    for t in (goal.start, goal.target):
                        shapes.add(t.tree.key(abstract=True))
                        layouts.add(layout("diff " + t.render()))
    return programs_data.Pool(used, layouts, shapes)


def pair(rng, panel):
    """Two trees with exactly two unequal leaves and a common operator at each site."""
    if panel not in ("shallow", "distant", "sum"):
        raise ValueError("unknown counterfactual panel")
    variable = Expr.variable("x")
    literal = Expr.number(rng.randint(2, 7))

    def grow(items):
        operations = []
        for sibling in items:
            op = rng.choice((Op.ADD, Op.SUB, Op.MUL))
            operations.append((op, rng.randrange(2), sibling))

        def apply(start):
            for op, side, other in operations:
                a, b = (start, other) if side else (other, start)
                start = Expr.combine(op, a, b)
            return start

        return apply

    def constants(n):
        return [Expr.number(rng.randint(2, 7)) for _ in range(n)]

    distant = panel == "distant"
    left = grow(constants(6 if distant else rng.randint(1, 3)))
    nodes = constants(3 if distant else rng.randint(1, 3))
    nodes.insert(rng.randrange(len(nodes) + 1), variable)
    inner = grow(nodes)
    n = Expr.number(2 if distant else rng.randint(2, 3))
    factor = variable if distant or rng.randrange(2) else Expr.combine(Op.POWER, variable, n)
    rev = rng.randrange(2)

    def build(a, b):
        power = Expr.combine(Op.POWER, inner(b), n)
        right = Expr.combine(Op.MUL, *((factor, power) if rev else (power, factor)))
        op = Op.ADD if panel == "sum" else Op.SUB
        return Expr.combine(op, left(a), right)

    return build(literal, variable), build(variable, literal)


def exchanged(a, b, depth=0):
    if a.children and b.children:
        if a.op != b.op:
            raise ValueError("unmatched layouts")
        return [
            d
            for x, y in zip(a.children, b.children, strict=True)
            for d in exchanged(x, y, depth + 1)
        ]
    if a.children or b.children or (a != b and {a.op, b.op} != {Op.VARIABLE, Op.NUMBER}):
        raise ValueError("invalid swap")
    return [] if a == b else [depth]


def draw(pool, rng, panel):
    for _ in range(1024):
        try:
            trees = pair(rng, panel)
            depths = exchanged(*trees)
            if len(depths) != 2 or (panel == "distant" and depths != [7, 7]):
                raise ValueError("depth changed")
            if not all(map(has_motif, trees)):
                raise ValueError("missing product-chain dependency")
            rows = [programs_data._example(e, False, True) for e in trees]
        except (Unsupported, Invalid):
            continue
        if pool.accept(rows, distinct=2):
            return rows, depths
    raise ArithmeticError("no fresh pairs")


def design(plan):
    programs = _original(programs_data, "programs")
    pool = _pool(programs, _original(search_data, "search"))
    result, audit = {}, {"prior_keys_shapes_layouts": list(pool.start)}
    for stage in STAGES:
        cfg = plan["stages"][stage]
        rng = random.Random(cfg["draw"])
        dev = programs[stage + "_development"]
        if len(dev["train"]) != cfg["train"]:
            raise ValueError("expected the strict training distribution")
        result[stage + "_development"] = {k: dev[k] for k in ("train", "validation")} | {
            "replacements": {}
        }
        t = plan["training"]
        result[stage + "_banks"] = {
            str(s): {"mixed": epochs(cfg["train"], t["batch"], cfg.get("steps", t["steps"]), s)}
            for s in cfg["seeds"]
        }
        inputs, labels = [], []
        audit[stage] = {}
        for panel in plan["panels"]:
            summary = []
            for _ in range(cfg["pairs"]):
                rows, depths = draw(pool, rng, panel)
                group = sha([r["shape"] for r in rows])
                summary.append([group, depths])
                for view in range(3):
                    ab = [
                        (i, r["views"][view], r["annotations"][view], r["target"])
                        for i, r in enumerate(rows)
                    ]
                    rng.shuffle(ab)
                    if {r["program"][0][0] for _, _, r, _ in ab} != {0, 1}:
                        raise ValueError("lost root intervention")
                    inputs.append([x for _, x, _, _ in ab])
                    labels.append(
                        {
                            "panel": panel,
                            "group": group,
                            "view": view,
                            "depths": depths,
                            "answers": [
                                {**annotation, "target": target, "partner": i}
                                for i, _, annotation, target in ab
                            ],
                        }
                    )
            audit[stage][panel] = {
                "pairs": len(summary),
                "pairs_sha256": sha(summary),
                "views": len(summary) * 3,
            }
        result[stage + "_test"] = inputs
        result[stage + "_reference"] = labels
    audit.update(
        new_shapes=len(pool.shapes) - pool.start[1],
        new_polynomials=len(pool.used) - pool.start[0],
    )
    return result, audit
