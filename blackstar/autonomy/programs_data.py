"""Fresh polynomial groups. Reserve every chain-power/product adjacency, even under AC."""

import random
from collections import Counter

from ..composition.algebra_data import layout
from ..composition.design import STAGES
from ..composition.expressions import Expr, Invalid, Op, Unsupported, parse
from ..generalization.grading import coefficients
from ..generalization.partition import sha
from ..jepa.design import Study as Released
from ..jepa.trees_data import history, keys
from ..nano import T, prompt_ids
from .calculus import has_motif, operators, render, request, structural

BASES = (
    "v",
    "v**n",
    "(v+c)",
    "(v-c)",
    "(c-v)",
    "(c*v)",
    "(v+v)",
    "(v*v)",
    "(v**n+c)",
    "(c-v**n)",
    "(v*v+c)",
    "(v**n-c)",
    "(v**n+v)",
    "(c*v**n)",
    "(c*v-v)",
    "(v+c**n)",
    "(v-c*c)",
    "(c*v+c)",
    "(v-c*v)",
    "(v-c+v)",
    "(v*v-c)",
    "(c**n*v)",
    "(c-v*c)",
    "((v+c)*v)",
    "(v+c*c)",
    "(v**n+c*v)",
    "(c*v**n+c)",
    "(v*v+c*v)",
    "((v+c)*(v-c))",
    "(c*(v+c))",
    "((c+v)*(v**n))",
    "((c*v+c)*v)",
    "(v+v**n+c)",
    "(v**n-v)",
)
CONSTANTS = ("c", "c", "c", "(c+c)", "(c*c)", "(c**n)", "(c-c)")
LIMIT = 768


def previous():
    used, layouts, shapes, outside = history()
    study = Released("trees")
    prompts = set()
    for stage in STAGES:
        for part in ("development", "inputs"):
            for arm in study.data(stage, part).values():
                for rows in arm.values():
                    for row in rows:
                        prompts.add(row["prompt"])
    for prompt in sorted(prompts):
        expr = parse(prompt[5:])
        (var,) = expr.variables
        used.update(keys(prompt, var))
        layouts.add(layout(prompt))
        shapes.add(expr.key(abstract=True))
    # Include target trees, even when a released target was never a scored input.
    for stage in STAGES:
        for part in ("development", "reference"):
            for arm in study.data(stage, part).values():
                for rows in arm.values():
                    for row in rows:
                        for text in row["future"]:
                            shapes.add(parse(text[5:]).key(abstract=True))
                            layouts.add(layout(text))
    sample = "x**3*(x+2)**4+5*(x-1)**2"
    shapes.add(parse(sample).key(abstract=True))
    used.update(keys("diff " + sample, "x")[:2])
    return used, layouts, shapes, outside


def _template(rng, family):
    a, b = rng.choices(BASES, k=2)
    inner = rng.choice(BASES[2:])
    inner2 = rng.choice(BASES[2:])
    c, d = rng.choices(CONSTANTS, k=2)
    if family == "separate":
        family = rng.choice(("local", "product", "chain"))
    if family == "local":
        return rng.choice(
            [
                f"{a}+{b}",
                f"{a}-{b}",
                f"({a}+{c})*{d}",
                f"{c}*{a}+{b}",
                f"{c}-{a}*{d}",
                f"{a}+{c}*v**n",
                f"{a}-{c}+{d}*v**n",
            ]
        )
    if family == "product":
        return rng.choice(
            [
                f"{a}*{b}+{c}",
                f"{c}*({a}*{b})",
                f"{a}*{b}-{d}",
                f"({a}+{c})*{b}",
                f"{a}*({b}-{d})",
                f"{a}*{b}+v**n",
            ]
        )
    if family == "chain":
        return rng.choice(
            [
                f"{c}*{inner}**n+{a}",
                f"{inner}**n-{b}",
                f"{inner}**n+{a}",
                f"({inner}**n+{c})**n",
                f"{inner}**n+{inner2}**n",
                f"{c}-{inner}**n*{d}",
            ]
        )
    if family == "nested":
        return rng.choice(
            [
                f"{inner}**n*{inner2}**n",
                f"({inner}**n*v+{c})**n",
                f"{inner}**n*{a}+{inner2}**n",
                f"({inner}**n*{a})**n",
            ]
        )
    if family in ("combo", "rational"):
        return rng.choice(
            [
                f"{a}*{inner}**n",
                f"{inner}**n*{a}+{c}",
                f"{inner}**n*{a}-v**n",
                f"{inner}**n*{a}+{b}",
                f"{c}-{inner}**n*{a}",
                f"{c}*{a}*{inner}**n",
            ]
        )
    raise ValueError("unknown mathematical family")


def _draw(pattern, rng):
    values = []
    for token in pattern:
        if token == "n":
            values.append(str(rng.choice((2, 2, 3, 4))))
        elif token == "c":
            n = rng.choice((-1, 1, 1, 1)) * rng.randint(2, 13)
            values.append(f"({n})")
        else:
            values.append("x" if token == "v" else token)
    return parse("".join(values))


def _permute(tree, rng=None):
    if not tree.children:
        return tree
    kids = [_permute(c, rng) for c in tree.children]
    if tree.op in (Op.ADD, Op.MUL) and (rng is None or rng.randrange(2)):
        kids.reverse()
    return Expr.combine(tree.op, *kids)


def motif_after_flattening(tree):
    """Guard against an immediate withheld motif hidden by regrouping products."""

    def factors(node):
        if node.op == Op.MUL:
            for child in node.children:
                yield from factors(child)
        else:
            yield node

    for _, _, _, node in operators(tree):
        if node.op is Op.MUL:
            active = [x for x in factors(node) if x.variables]
            if len(active) >= 2 and any(
                x.op == Op.POWER and x.children[0].children for x in active
            ):
                return True
    return False


def _key(poly):
    return tuple((str(j), str(c)) for j, c in poly)


def _example(tree, rational, testing):
    """Reference straight from a separate Laurent grader, never from the plan executor."""
    domain = "nonzero" if rational else "real"
    examples = [tree]
    if testing:
        examples += [tree.rename({"x": "z"}), _permute(tree)]
    inputs, annotations = [], []
    canonical = None
    for variant in examples:
        (var,) = variant.variables
        src = variant.render()
        text = f"({src})/{var}" if rational else src
        query = request(text, domain)
        if query.expression != variant or len(prompt_ids("diff " + text)) > 64:
            raise Unsupported("token limit")
        poly = coefficients(text, var, domain)
        if not poly or max(n for n, _ in poly) < 2:
            raise Unsupported("degenerate polynomial")
        raw = [(n - 1, n * c) for n, c in poly if n]
        target = render({int(n): c for n, c in raw}, var)
        if len(T.encode(target)) >= 64 or coefficients(target, var, domain) != tuple(raw):
            raise Unsupported("target budget")
        pair = _key(poly), _key(raw)
        if canonical and canonical != pair:
            raise ValueError("alias changed the mathematical group")
        canonical = pair
        inputs.append({"text": text, "domain": domain})
        annotations.append({"answer": target, "program": structural(variant)})
    return {
        "views": inputs,
        "annotations": annotations,
        "source": canonical[0],
        "target": canonical[1],
        "shape": sha(tree.key(abstract=True)),
        "numerator": _key(coefficients(tree.render(), "x", "real")) if rational else None,
    }


class Pool:
    """Reserve whole shape groups at once, including all aliases and paired variants."""

    def __init__(self, used, layouts, shapes):
        self.used = used
        self.layouts = layouts
        self.shapes = set(map(sha, shapes))
        self.start = len(used), len(self.shapes), len(layouts)

    def accept(self, rows, distinct=1):
        keys_used = {r[k] for r in rows for k in ("source", "target")}
        numerators = {r["numerator"] for r in rows if r["numerator"]}
        if (
            len(numerators) != sum(r["numerator"] is not None for r in rows)
            or not numerators.isdisjoint(keys_used)
            or not numerators.isdisjoint(self.used)
        ):
            return False
        shapes = {r["shape"] for r in rows}
        layouts = {layout("diff " + v["text"]) for r in rows for v in r["views"]}
        if (
            len(keys_used) != 2 * len(rows)
            or not self.used.isdisjoint(keys_used)
            or len(shapes) != distinct
            or not self.shapes.isdisjoint(shapes)
            or not self.layouts.isdisjoint(layouts)
        ):
            return False
        self.used.update(keys_used)
        self.used.update(numerators)
        self.shapes.update(shapes)
        self.layouts.update(layouts)
        return True

    def ordinary(self, rng, family, variants=1, testing=False):
        for _ in range(LIMIT):
            template = _template(rng, family)
            try:
                expressions = [_permute(_draw(template, rng), rng) for _ in range(variants)]
                if family in ("combo", "nested", "rational"):
                    if not all(map(has_motif, expressions)):
                        continue
                elif any(map(motif_after_flattening, expressions)):
                    raise ValueError("reserved composition in a constituent task")
                rows = [_example(e, family == "rational", testing) for e in expressions]
            except (Invalid, Unsupported):
                continue
            if self.accept(rows):
                return rows
        raise ArithmeticError(f"could not reserve fresh {family} tree")

    def switch(self, rng):
        """Swap two powered factors between sum and product, keeping every operand."""
        for _ in range(LIMIT):
            try:
                a = _draw(rng.choice(BASES), rng)
                b = _draw("v**n", rng)
                c = _draw(rng.choice(BASES[2:]) + "**n", rng)
                a, b, c = [_permute(e, rng) for e in (a, b, c)]
                flip, swap = rng.randrange(2), rng.randrange(2)

                def bind(p, q, a=a, flip=flip, swap=swap):
                    mul = Expr.combine(Op.MUL, *((p, a) if flip else (a, p)))
                    return Expr.combine(Op.ADD, *((q, mul) if swap else (mul, q)))

                strict, joint = bind(b, c), bind(c, b)
                if motif_after_flattening(strict) or not has_motif(joint):
                    raise ValueError("counterfactual switch failed")
                pair = [_example(e, False, False) for e in (strict, joint)]
            except (Invalid, Unsupported):
                continue
            if self.accept(pair, 2):
                return pair
        raise ArithmeticError("could not reserve fresh matched pair")


def _practice(plan, stage, seed):
    cfg = plan["stages"][stage]
    batch = plan["training"]["batch"]
    steps = cfg.get("steps", plan["training"]["steps"])
    count = cfg["tier"]
    boundary = steps - cfg["practice"]
    epoch = 3 * count // batch
    if count % batch or steps % epoch or cfg["practice"] % epoch:
        raise ValueError("require complete periods before and after practice")
    rng = random.Random(f"tier-{seed}")
    buckets = [[] for _ in range(3)]
    for tier, bucket in enumerate(buckets):
        for _ in range(steps // epoch):
            row = rng.sample(range(tier * count, (tier + 1) * count), count)
            bucket.extend(row[j : j + batch] for j in range(0, count, batch))
    n = boundary // 3
    tail = [i for i in range(3) for _ in range(cfg["practice"] // 3)]
    rng.shuffle(tail)
    prefix = [i for i in range(3) for _ in range(n)]
    # Stage j introduces the next task and interleaves a quarter of each earlier task.
    # Start with the easiest half. Retain a quarter of the middle tier for the end.
    replay = [0] * (n - 2 * (n // 4))
    for section in (
        [0] * (n // 4) + [1] * (n - n // 4),
        [0] * (n // 4) + [1] * (n // 4) + [2] * n,
    ):
        rng.shuffle(section)
        replay.extend(section)
    schedules = {"strict": prefix, "replay": replay, "mixed": rng.sample(prefix, len(prefix))}
    result = {}
    for order, tiers in schedules.items():
        stream = [iter(b) for b in buckets]
        result[order] = [next(stream[j]) for j in tiers + tail]
    return result


def _describe(rows):
    plans = [r["annotations"][0]["program"] for r in rows]
    return {
        "unique_problems": len(rows),
        "masked_trees": len({r["shape"] for r in rows}),
        "views": sum(len(r["views"]) for r in rows),
        "candidates": sum(len(p) for p in plans),
        "expanded": sum(step[0] for p in plans for step in p),
        "multiple_powers": sum(sum(step[1] == 4 for step in p) >= 2 for p in plans),
        "rules": dict(Counter(str(step[1]) for p in plans for step in p)),
    }


def _development(pool, plan, cfg, rng):
    train, validation, replacements = [], [], {}
    for tier in plan["tiers"]:
        switched = max(plan["doses"]) if tier == "chain" else 0
        variants = 1 if cfg["tier"] < 100 else 5
        for _ in range((cfg["tier"] - switched) // variants):
            train.extend({**row, "tier": tier} for row in pool.ordinary(rng, tier, variants))
        for _ in range(switched):
            base, joint = pool.switch(rng)
            replacements[str(len(train))] = {**joint, "tier": tier}
            train.append({**base, "tier": tier})
        for _ in range(cfg["validation"]):
            validation.extend({**row, "tier": tier} for row in pool.ordinary(rng, tier))
    if len(train) != cfg["tier"] * 3:
        raise ValueError("unequal training blocks")
    return {"train": train, "validation": validation, "replacements": replacements}


def design(plan):
    old, layouts, shapes, outside = previous()
    pool = Pool(old, layouts, shapes)
    audit = {
        "prior_keys_shapes_layouts": list(pool.start),
        "prior_unparsed": outside,
        "sections": {},
    }
    result = {}
    for stage in STAGES:
        cfg = plan["stages"][stage]
        rng = random.Random(cfg["draw"])
        dev = _development(pool, plan, cfg, rng)
        info = audit["sections"][stage] = {
            "train": _describe(dev["train"]),
            "replacement": _describe(list(dev["replacements"].values())),
            "validation": _describe(dev["validation"]),
        }
        test, reference = [], []
        for panel, groups in zip(plan["panels"], cfg["groups"], strict=True):
            rows = [
                row
                for _ in range(groups)
                for row in pool.ordinary(rng, panel, cfg["variants"], testing=True)
            ]
            info[panel] = _describe(rows)
            for row in rows:
                for j, (view, labels) in enumerate(
                    zip(row["views"], row["annotations"], strict=True)
                ):
                    test.append(view)
                    reference.append(
                        {
                            **labels,
                            "panel": panel,
                            "shape": row["shape"],
                            "view": j,
                            "target": row["target"],
                            "problem": sha(row["source"]),
                        }
                    )
        result[stage + "_development"] = dev
        result[stage + "_banks"] = {str(s): _practice(plan, stage, s) for s in cfg["seeds"]}
        result[stage + "_test"] = test
        result[stage + "_reference"] = reference
    audit["new_keys_including_numerators"] = len(pool.used) - pool.start[0]
    audit["new_shapes"] = len(pool.shapes) - pool.start[1]
    audit["new_masked_layouts"] = len(pool.layouts) - pool.start[2]
    return result, audit
