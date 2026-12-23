"""Fresh repeated-operator pairs. No forecasts, model weights or verdicts enter generation."""

import random
from itertools import product
from pathlib import Path

from ..composition.algebra_data import layout
from ..composition.design import STAGES
from ..composition.expressions import Expr, Invalid, Op, Unsupported
from ..generalization.partition import sha
from ..geometry.records import locked, read, require_hash
from . import height_data, programs_data, reach_data, search_data
from .calculus import has_motif, request
from .design import ARCHIVE, Study, epochs


def exclusions(work):
    pool = height_data.previous(work)
    design = work / "height/design"
    require_hash(
        read(design / "index.json"),
        sha(read(ARCHIVE / "height/design/index.json")),
        "height design",
    )
    for stage in ("pilot", "confirm"):
        inputs = locked(stage + "_test", design)
        labels = locked(stage + "_reference", design)
        for pair, info in zip(inputs, labels, strict=True):
            for item, row in zip(pair, info["answers"], strict=True):
                tree = request(**item)
                pool.shapes.add(sha(tree.expression.key(abstract=True)))
                pool.layouts.add(layout("diff " + item["text"]))
                pool.used.add(
                    search_data._canonical(item["text"], tree.variable, item["domain"])
                )
                pool.used.add(tuple(map(tuple, row["target"])))
                if tree.divide:
                    pool.used.add(
                        search_data._canonical(tree.expression.render(), tree.variable, "real")
                    )
    return pool


def pair(rng, root, repeated):
    """Exchange x and a literal, forcing a same-kind STOP versus active decision."""
    x = Expr.variable("x")
    literal = Expr.number(rng.randint(2, 6))
    power = Expr.number(rng.randint(2, 3))

    def chain(always_active):
        length = rng.randint(2, 3)
        siblings = [Expr.number(rng.randint(2, 6)) for _ in range(length)]
        if always_active:
            siblings[rng.randrange(length)] = x
        ops = [rng.choice([Op.ADD, Op.SUB, Op.MUL]) for _ in range(length - 1)] + [repeated]
        sides = [rng.randrange(2) for _ in range(length)]

        def wrap(leaf):
            for side, op, sibling in zip(sides, ops, siblings, strict=True):
                a, b = (leaf, sibling) if side else (sibling, leaf)
                leaf = Expr.combine(op, a, b)
            return leaf

        return wrap

    h, g = chain(False), chain(True)

    def build(a, b):
        right = Expr.combine(Op.MUL, x, Expr.combine(Op.POWER, g(b), power))
        return Expr.combine(root, h(a), right)

    return build(literal, x), build(x, literal)


def draw(rng, pool, root, repeated):
    for _ in range(1024):
        first, second = pair(rng, Op(root), Op(repeated))
        if len(reach_data.exchanged(first, second)) != 2 or not all(
            has_motif(t) and t.depth <= 7 for t in (first, second)
        ):
            raise ValueError("invalid paired trees")
        try:
            rows = [programs_data._example(t, False, True) for t in (first, second)]
        except (Invalid, Unsupported):
            continue
        if pool.accept(rows, distinct=2):
            return rows
    raise ArithmeticError("fresh repeated operators exhausted")


def cases(plan, cfg, pool):
    rng = random.Random(cfg["draw"])
    tasks = []
    for root, repeated in product(plan["operators"], repeat=2):
        for _ in range(cfg["per_stratum"]):
            rows = draw(rng, pool, root, repeated)
            group = sha([r["shape"] for r in rows])
            for view in range(3):
                order = rng.sample([0, 1], 2)
                x = [rows[i]["views"][view] for i in order]
                answers = [
                    {
                        **rows[i]["annotations"][view],
                        "target": rows[i]["target"],
                        "partner": i,
                    }
                    for i in order
                ]
                tasks.append(
                    (
                        x,
                        {
                            "group": group,
                            "stratum": root + repeated,
                            "view": view,
                            "answers": answers,
                        },
                    )
                )
    rng.shuffle(tasks)
    return [x for x, _ in tasks], [y for _, y in tasks]


class Generator:
    """Consume only authenticated antecedent designs, including the strict training set."""

    def __init__(self, work: Path):
        self.work = work

    def design(self, plan):
        pool = exclusions(self.work)
        source = Study("reach", self.work / "reach")

        def counts():
            return [len(pool.used), len(pool.shapes), len(pool.layouts)]

        records, audit = {}, {"prior_keys_shapes_layouts": counts()}
        for stage in STAGES:
            cfg = plan["stages"][stage]
            train = source.data(stage, "development")
            if len(train["train"]) != cfg["train"] or train["replacements"]:
                raise ValueError("expected the strict set without joint exposures")
            records[stage + "_development"] = train
            t = plan["training"]
            records[stage + "_banks"] = {
                str(s): {
                    "mixed": epochs(cfg["train"], t["batch"], cfg.get("steps", t["steps"]), s)
                }
                for s in cfg["seeds"]
            }
            inputs, labels = cases(plan, cfg, pool)
            records[stage + "_test"] = inputs
            records[stage + "_reference"] = labels
            audit[stage] = {
                "groups": len({r["group"] for r in labels}),
                "views": len(labels),
                "expressions": len(inputs) * 2,
            }
        audit["final_keys_shapes_layouts"] = counts()
        return records, audit
