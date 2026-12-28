"""Finite X grammar. Freeze masked input groups, target exclusions and counterbalanced banks."""

import random
from collections import Counter, defaultdict

from ..composition.algebra_data import layout
from ..composition.design import STAGES
from ..composition.design import Study as Earlier
from ..composition.expressions import Invalid, Unsupported, parse
from ..composition.locality_data import _prior, _source, _tags
from ..composition.proof_data import canonical
from ..composition.readers import copy_roles, source
from ..generalization.partition import sha
from .design import banks
from .tree_rules import render

INNER = (
    "(v+v+v+v+v)*v",
    "(v+v)*(v+v)+v*v",
    "v*(v+v+v+v)+v*v",
    "v*(v+v+v)+v*(v+v)",
    "v*(v+v+v)+v*v+v*v",
    "v*(v+v)+v*(v+v)+v*v",
    "v*(v+v)+v*v+v*v+v*v",
    "v*v+v*v+v*v+v*v+v*v",
    "v*(v+v+v+v+v+v-v)",
)
OUTER = ("", "v*(v+v)", "v*v+v*v")
PANELS = ("combo", "seen", "novel")
PATTERN = ((0, 0), (0, 0), (1, 0), (1, 0), (0, 1), (0, 2), (0, 1), (0, 2))


def masked(prompt):
    return parse(source(prompt)).key(abstract=True)


def keys(text, v):
    p = canonical(source(text), v)
    d = tuple((str(int(k) - 1), str(int(k) * int(c))) for k, c in p if int(k))
    times = tuple((str(int(k) + 1), c) for k, c in p)
    return p, d, times


def history():
    used, layouts = _prior()
    earlier = Earlier("locality")
    for stage in STAGES:
        for role in ("development", "test"):
            for rows in earlier.data(stage, role).values():
                for row in rows:
                    layout_key = layout(row["prompt"])
                    layouts.add(layout_key)
                    p, d, _ = keys(row["prompt"], row["fields"]["variable"])
                    used.update((p, d))
    shapes = set()
    outside = 0
    for text in layouts:
        try:
            shapes.add(parse(text.replace("#", "1")).key(abstract=True))
        except (Invalid, Unsupported):
            outside += 1
    return used, layouts, shapes, outside


def draw(rng, h, variants, role, index, used):
    """Sample the same three values in both arms. Reject canonical collisions jointly."""
    order = {"train": (0, 3), "validation": (4, 7)}.get(role, (1, 2))[index % 2]
    v = "z" if role in PANELS else "x"
    for _ in range(1024):
        a, b = rng.sample(range(100, 1000), 2)
        n = 2 if role == "novel" else 2 + index % 2
        values = rng.choice((-a, a)), n, rng.choice((-b, b))
        prompts = [_source(INNER[h], OUTER[j], s, order, values, v) for s, j in variants]
        references = [keys(text, v) for text in prompts]
        pending = {key for group in references for key in group}
        if len(pending) == 3 * len(variants) and pending.isdisjoint(used):
            used.update(pending)
            break
    else:
        raise ArithmeticError("canonical redraw limit")
    rows = []
    for (s, j), p, (poly, d, m) in zip(variants, prompts, references, strict=True):
        tags = _tags(p, values, v, s, int(j != 0))
        reading = copy_roles(p, tags)
        answer = render(reading)
        future = ["diff " + answer, f"diff {v}*" + source(p)]
        if any(
            canonical(source(text), v) != ref for text, ref in zip(future, (d, m), strict=True)
        ):
            raise ValueError("target disagrees with independent coefficient map")
        # Enforce the same parsing limits on auxiliary and observable inputs.
        for text in [p, *future]:
            parse(source(text))
        rows.append(
            {
                "prompt": p,
                "template": [h, j, s],
                "input_key": sha(poly),
                "derivative": [[int(k), c] for k, c in d],
                "future": future,
                **reading.record(),
            }
        )
    return rows


def development(cfg, rng, used):
    out = {system: {"train": [], "validation": []} for system in ("strict", "bridge")}
    for role, repeats in (
        ("train", cfg["train"] // 48),
        ("validation", cfg["validation_per_template"]),
    ):
        for h in range(6):
            for i in range(repeats):
                for slot, pair in enumerate(PATTERN):
                    variants = [pair]
                    if h == 5 and role == "train":
                        if slot == 2:
                            variants.append((1, 1 + i % 2))
                        if slot == 4 + i % 2:
                            variants.append((0, 0))
                    rows = draw(rng, h, variants, role, i + slot, used)
                    out["strict"][role].append(rows[0])
                    out["bridge"][role].append(rows[-1])
    return out


def evaluation(cfg, rng, used):
    panels = {name: [] for name in PANELS}
    for name, block in panels.items():
        novel = name == "novel"
        for h in [cfg["novel"]] if novel else cfg["combo"]:
            for j in (1, 2):
                for s in (0, 1) if novel else (int(name == "combo"),):
                    for i in range(cfg["test"]):
                        block.extend(draw(rng, h, [(s, j)], name, i, used))
    inputs = {k: [{"prompt": r["prompt"]} for r in block] for k, block in panels.items()}
    references = {
        k: [{f: v for f, v in r.items() if f != "prompt"} for r in block]
        for k, block in panels.items()
    }
    return inputs, references


def paired_banks(plan, stage, dev):
    """Condition random within-batch permutations on both actual source templates."""
    count = plan["stages"][stage]["train"]
    exposure = banks(plan, stage, list(range(count)))
    templates = [[tuple(r["template"]) for r in sections["train"]] for sections in dev.values()]
    for seed, bank in exposure.items():
        rng = random.Random(f"paired-tree-negative-{seed}")
        for i, ids in enumerate(bank["order"]):
            for _ in range(8192):
                order = rng.sample(range(len(ids)), len(ids))
                if all(
                    group[j] != group[ids[k]]
                    for j, k in zip(ids, order, strict=True)
                    for group in templates
                ):
                    bank["shuffle"][i] = order
                    break
            else:
                raise ValueError("cannot derange masked templates in both studies")
    return exposure


def audit_shuffles(exposure, records):
    details = {}
    for arm, sections in records.items():
        rows = sections["train"]
        sources = [masked(r["prompt"]) for r in rows]
        targets = [tuple(map(masked, r["future"])) for r in rows]
        stats = Counter()
        for bank in exposure.values():
            for ids, order in zip(bank["order"], bank["shuffle"], strict=True):
                for i, j in zip(ids, order, strict=True):
                    k = ids[j]
                    if sources[i] == sources[k]:
                        raise ValueError("reused masked source template in shuffled pair")
                    stats["examples"] += 1
                    stats["same_derivative_shape"] += int(targets[i][0] == targets[k][0])
                    stats["same_multiple_shape"] += int(targets[i][1] == targets[k][1])
        details[arm] = dict(stats)
    return details


def describe(rows):
    return {
        "count": len(rows),
        "templates": len({tuple(r["template"]) for r in rows}),
        "layouts": len({layout(r["prompt"]) for r in rows}),
        "trees": len({masked(r["prompt"]) for r in rows}),
        "derivative_trees": len({masked(r["future"][0]) for r in rows}),
        "multiple_trees": len({masked(r["future"][1]) for r in rows}),
        "tokens": sum(len(r["tags"]) for r in rows),
        "switches": dict(Counter(f"{r['shift']}{r['product']}" for r in rows)),
    }


def design(plan):
    old, layouts, shapes, outside = history()
    audit = {
        "prior_keys": len(old),
        "prior_layouts": len(layouts),
        "prior_layouts_out_of_grammar": outside,
        "sections": {},
    }
    records = {}
    dev_trees, dev_layouts = set(), set()
    held = defaultdict(set)
    previous_layouts = set()
    for stage in STAGES:
        cfg = plan["stages"][stage]
        rng = random.Random(cfg["draw"])
        dev = development(cfg, rng, old)
        x, y = evaluation(cfg, rng, old)
        exposure = paired_banks(plan, stage, dev)
        info = {"shuffle": audit_shuffles(exposure, dev)}
        for arm, sections in dev.items():
            info[arm] = {k: describe(rows) for k, rows in sections.items()}
            for rows in sections.values():
                dev_trees.update(masked(r["prompt"]) for r in rows)
                dev_layouts.update(layout(r["prompt"]) for r in rows)
        for panel, inputs in x.items():
            rows = [{**i, **r} for i, r in zip(inputs, y[panel], strict=True)]
            info[panel] = describe(rows)
            prompts = [r["prompt"] for r in rows]
            ids = {layout(p) for p in prompts}
            if ids & (previous_layouts | layouts):
                raise ValueError("reused test layout")
            previous_layouts.update(ids)
            if panel != "seen":
                held[stage, panel].update(map(masked, prompts))
            elif not set(map(masked, prompts)) <= dev_trees:
                raise ValueError("seen structures must be represented in training")
        audit["sections"][stage] = info
        records[stage + "_banks"] = exposure
        records[stage + "_development"] = dev
        records[stage + "_inputs"] = {k: x for k in dev}
        records[stage + "_reference"] = {k: y for k in dev}
    if previous_layouts & dev_layouts:
        raise ValueError("development and evaluation share a masked layout")
    unique = set.union(*held.values())
    if len(unique) != sum(map(len, held.values())) or unique & (shapes | dev_trees):
        raise ValueError("shared primary or novel associative-commutative tree")
    audit["unique_new_polynomials"] = len(old) - audit["prior_keys"]
    audit["new_input_groups"] = audit["unique_new_polynomials"] // 3
    audit["unseen_trees"] = len(unique)
    return records, audit
