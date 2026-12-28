"""Fresh, deeper swap pairs. Never consult a checkpoint, grader verdict or fit score."""

import random
from itertools import product
from pathlib import Path

from ..composition.algebra_data import layout
from ..composition.design import STAGES
from ..composition.expressions import Expr, Invalid, Op, Unsupported
from ..generalization.grading import coefficients
from ..generalization.partition import sha
from ..geometry.records import read, require_hash
from . import programs_data, reach_data, search_data
from .calculus import has_motif, render, request, structural
from .design import ARCHIVE, Study

PUBLIC = ARCHIVE / "height"
CONFIG = Path("configs/autonomy_height.json")


def previous(work):
    """Reuse earlier commitments solely as a collision blacklist."""

    def data(name, *parts):
        study = Study(name, work / name)
        return {f"{s}_{p}": study.data(s, p) for s in STAGES for p in parts}

    pool = reach_data._pool(
        reach_data._original(programs_data, "programs"),
        data("search", "development", "test"),
    )
    prior = data("reach", "test", "reference")
    proofs = data("routes", "test")
    for stage in STAGES:
        for pair, labels in zip(
            prior[stage + "_test"], prior[stage + "_reference"], strict=True
        ):
            for v, ref in zip(pair, labels["answers"], strict=True):
                q = request(**v)
                pool.shapes.add(sha(q.expression.key(abstract=True)))
                pool.layouts.add(layout("diff " + v["text"]))
                pool.used.add(search_data._canonical(v["text"], q.variable, v["domain"]))
                pool.used.add(tuple(map(tuple, ref["target"])))
        for panel in proofs[stage + "_test"].values():
            for q in panel:
                for field in ("source", "target"):
                    t = q[field]
                    parsed = request(t, "nonzero" if q["assumption"] != "real" else "real")
                    pool.shapes.add(sha(parsed.expression.key(abstract=True)))
                    pool.layouts.add(layout("diff " + t))
                    pool.used.add(search_data._canonical(t, parsed.variable, q["assumption"]))
    return pool


def swap(rng, height, root):
    """One constant spine and a compound square times a variable. Two changed leaves."""
    x = Expr.variable("x")
    n = Expr.number(rng.randint(2, 5))

    def grow(count, active):
        items = [Expr.number(rng.randint(2, 5)) for _ in range(count)]
        if active:
            items[rng.randrange(count)] = x
        edges = [
            (rng.choice((Op.ADD, Op.MUL, Op.SUB)), rng.randrange(2), item) for item in items
        ]

        def build(leaf):
            for op, rev, item in edges:
                leaf = Expr.combine(op, *((leaf, item) if rev else (item, leaf)))
            return leaf

        return build

    left = grow(height - 1, False)
    inside = grow(height - 3, True)
    reverse = rng.randrange(2)

    def build(a, b):
        power = Expr.combine(Op.POWER, inside(b), Expr.number(2))
        rhs = Expr.combine(Op.MUL, *((x, power) if reverse else (power, x)))
        return Expr.combine(root, left(a), rhs)

    return build(n, x), build(x, n)


def annotate(tree, domain):
    """No tokenizer. Use the independent limited Laurent grader for the reference."""
    inputs = []
    labels = []
    key = None
    for t in (tree, tree.rename({"x": "z"}), programs_data._permute(tree)):
        (v,) = t.variables
        source = t.render()
        divided = domain == "nonzero"
        text = f"({source})/{v}" if divided else source
        parsed = request(text, domain)
        if parsed.expression != t or parsed.divide != divided or not has_motif(t):
            raise ValueError("changed structure")
        p = coefficients(text, v, domain)
        if not p or max(i for i, _ in p) < 2:
            raise Unsupported("degenerate polynomial")
        d = tuple((i - 1, i * c) for i, c in p if i)
        answer = render({int(i): c for i, c in d}, v)
        if coefficients(answer, v, domain) != d:
            raise Unsupported("target bounds")
        if key is not None and key != (p, d):
            raise ValueError("mathematical group changed")
        key = (p, d)
        inputs.append({"text": text, "domain": domain})
        labels.append({"answer": answer, "program": structural(t)})
    return {
        "views": inputs,
        "annotations": labels,
        "shape": sha(tree.key(abstract=True)),
        "source": programs_data._key(key[0]),
        "target": programs_data._key(key[1]),
        "numerator": search_data._canonical(tree.render(), "x", "real") if divided else None,
    }


def draw(pool, rng, height, root, domain):
    for _ in range(2048):
        try:
            trees = swap(rng, height, root)
            if reach_data.exchanged(*trees) != [height, height]:
                raise ValueError("unexpected radius")
            rows = [annotate(t, domain) for t in trees]
        except (Unsupported, Invalid):
            continue
        if pool.accept(rows, distinct=2):
            return rows
    raise ArithmeticError("swap generator exhausted")


def last_weights(stage, plan):
    folder = ARCHIVE / "reach" / stage / "lock"
    records = read(folder / "training.json.gz")
    require_hash(records, read(folder / "lock.json")["training_sha256"], "reach archive")
    values = {
        f"{r['name']}-{r['seed']}": r["checkpoints"]["last"]["weights_sha256"] for r in records
    }
    if set(values) != {
        f"{n}-{s}" for n in plan["models"] for s in plan["stages"][stage]["seeds"]
    }:
        raise ValueError("incomplete frozen grid")
    return values


def design(work, plan):
    pool = previous(work)

    def counts():
        return [len(pool.used), len(pool.shapes), len(pool.layouts)]

    index = {"config_sha256": sha(plan), "before": counts(), "weights": {}, "records": {}}
    records = {}
    for stage, config in plan["stages"].items():
        index["weights"][stage] = last_weights(stage, plan)
        rng = random.Random(config["draw"])
        tasks = []
        for depth, op, domain in product(plan["depths"], plan["operators"], plan["domains"]):
            for _ in range(config["pairs_per_stratum"]):
                rows = draw(pool, rng, depth, Op(op), domain)
                group = sha([row["shape"] for row in rows])
                for view in range(3):
                    partners = [0, 1]
                    rng.shuffle(partners)
                    inputs = [rows[i]["views"][view] for i in partners]
                    answers = [
                        {
                            **rows[i]["annotations"][view],
                            "target": rows[i]["target"],
                            "partner": i,
                        }
                        for i in partners
                    ]
                    tasks.append(
                        (
                            inputs,
                            {
                                "answers": answers,
                                "group": group,
                                "view": view,
                                "depth": depth,
                                "root": op,
                                "domain": domain,
                            },
                        )
                    )
        rng.shuffle(tasks)
        records[stage + "_test"] = [x for x, _ in tasks]
        records[stage + "_reference"] = [y for _, y in tasks]
    index.update(after=counts(), records={key: sha(values) for key, values in records.items()})
    return index, records
