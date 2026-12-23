"""Independent long witnesses, grouped by motif even when the surrounding expression changes."""

import random
from collections import Counter

from ..composition.algebra_data import layout
from ..composition.design import STAGES
from ..composition.expressions import Invalid, Unsupported
from ..generalization.partition import sha
from . import programs_data, reach_data, search_data
from .calculus import request
from .design import epochs
from .rewrites import Goal
from .search_data import ATOMS, DEEP, _canonical, _instantiate, witness

# Use the common conventions c=ab, d=a+b, e=a², f=a-b, g=a(a+b).
# Every arrow is checked explicitly against the trusted grammar and SENTINEL.
DIFFERENT = (
    (
        "(v-a)**2",
        "(v-a)*(v-a)",
        "(v-a)*v-(v-a)*a",
        "(v*v-a*v)-(v-a)*a",
        "(v*v-a*v)-(v*a-a*a)",
        "(v**2-a*v)-(v*a-a*a)",
        "(v**2-a*v)-(v*a-e)",
    ),
    (
        "(v+a)*(v-b)",
        "v*(v-b)+a*(v-b)",
        "(v*v-v*b)+a*(v-b)",
        "(v*v-v*b)+(a*v-a*b)",
        "(v**2-v*b)+(a*v-a*b)",
        "(v**2-v*b)+(a*v-c)",
    ),
    (
        "a*(b+(v+a))",
        "a*((b+v)+a)",
        "a*(b+v)+a*a",
        "a*(v+b)+a*a",
        "(a*v+a*b)+a*a",
        "(a*v+c)+a*a",
        "(a*v+c)+e",
        "a*v+(c+e)",
        "a*v+g",
    ),
    (
        "(a*v+v*b)*(a*v+b*v)",
        "(a*v+b*v)*(a*v+b*v)",
        "((a+b)*v)*(a*v+b*v)",
        "(d*v)*(a*v+b*v)",
        "(d*v)*((a+b)*v)",
        "(d*v)*(d*v)",
        "(d*v)**2",
    ),
    (
        "a*(v+b)+a*(v+a)",
        "a*((v+b)+(v+a))",
        "a*((v+b)+(a+v))",
        "a*(((v+b)+a)+v)",
        "a*((v+(b+a))+v)",
        "a*((v+d)+v)",
        "a*(v+(d+v))",
        "a*(v+(v+d))",
        "a*((v+v)+d)",
    ),
    (
        "((a+v)-(v+a))*b+v*b",
        "((v+a)-(v+a))*b+v*b",
        "0*b+v*b",
        "0+v*b",
        "v*b",
        "b*v",
    ),
    (
        "v*(a*(b*v))",
        "v*((a*b)*v)",
        "v*(c*v)",
        "v*(v*c)",
        "(v*v)*c",
        "v**2*c",
        "c*v**2",
    ),
    (
        "a*(v+a)-a*(v-b)",
        "(a*v+a*a)-a*(v-b)",
        "(a*v+e)-a*(v-b)",
        "(v*a+e)-a*(v-b)",
        "(v*a+e)-(a*v-a*b)",
        "(v*a+e)-(a*v-c)",
        "(v*a+e)-(v*a-c)",
    ),
)
PANELS = {"recurring": DEEP, "different": DIFFERENT}


def wrap(rng, motif, v):
    long = _instantiate(motif, rng, v)
    short = _instantiate(rng.choice(ATOMS), rng, v)
    reverse = rng.randrange(2)
    op, outer = rng.choices(["+", "-", "*"], k=2)
    extra = rng.choice(["", v, v + "**2", str(rng.randint(2, 45))])

    def merge(a, b):
        if reverse:
            a, b = b, a
        term = f"({a}){op}({b})"
        return f"({term}){outer}({extra})" if extra else term

    return [merge(x, short[0]) for x in long] + [merge(long[-1], x) for x in short[1:]]


def prior():
    # Use the earlier generators only to reserve algebraic groups. They have no
    # policy imports, no model checkpoints and no access to fitted scores.
    programs = reach_data._original(programs_data, "programs")
    proofs = reach_data._original(search_data, "search")
    reach = reach_data._original(reach_data, "reach")
    pool = reach_data._pool(programs, proofs)
    for stage in STAGES:
        for pair, labels in zip(
            reach[stage + "_test"], reach[stage + "_reference"], strict=True
        ):
            for view, answer in zip(pair, labels["answers"], strict=True):
                expr = request(**view)
                pool.shapes.add(sha(expr.expression.key(abstract=True)))
                pool.layouts.add(layout("diff " + view["text"]))
                pool.used.add(_canonical(view["text"], expr.variable, "real"))
                pool.used.add(tuple(map(tuple, answer["target"])))
    return proofs, pool


def draw(rng, pattern, index, pool):
    variable = "u"
    for _ in range(4096):
        chain = wrap(rng, pattern, variable)
        domain = rng.choice(("real", "real", "nonzero", "positive"))
        try:
            task = Goal.read(chain[0], chain[-1], domain)
            key = _canonical(chain[0], variable, domain)
            ends = (task.start, task.target)
            shapes = {sha(term.tree.key(abstract=True)) for term in ends}
            layouts = {layout("diff " + term.render()) for term in ends}
            if (
                key in pool.used
                or not pool.shapes.isdisjoint(shapes)
                or not pool.layouts.isdisjoint(layouts)
            ):
                continue
            states, steps, key = witness(chain, variable, domain)
        except (Unsupported, Invalid):
            continue
        pool.used.add(key)
        pool.shapes.update(shapes)
        pool.layouts.update(layouts)
        question = {
            "source": states[0].render(),
            "target": states[-1].render(),
            "assumption": domain,
        }
        answer = {
            "group": sha(sorted(shapes)),
            "coefficient": key,
            "witness": steps,
            "motif": str(index),
        }
        return question, answer
    raise ArithmeticError("too few fresh long identities")


def design(plan):
    data, pool = prior()
    result = {}
    before = len(pool.used), len(pool.shapes), len(pool.layouts)
    audit = {"prior_keys_shapes_layouts": list(before)}
    for stage in STAGES:
        spec = plan["stages"][stage]
        rng = random.Random(spec["draw"])
        audit[stage] = {}
        dev = data[stage + "_development"]
        if any(len(dev[k]) != spec[k] for k in ("train", "validation")):
            raise ValueError("changed source sizes")
        result[stage + "_development"] = dev
        cfg = plan["training"]
        result[stage + "_banks"] = {
            str(s): epochs(spec["train"], cfg["batch"], spec.get("steps", cfg["steps"]), s)
            for s in spec["seeds"]
        }
        questions, answers = {}, {}
        for (panel, motifs), n in zip(PANELS.items(), spec["repeats"], strict=True):
            rows = [
                draw(rng, chain, i, pool) for _ in range(n) for i, chain in enumerate(motifs)
            ]
            rng.shuffle(rows)
            questions[panel] = [item[0] for item in rows]
            labels = answers[panel] = [item[1] for item in rows]
            audit[stage][panel] = {
                "groups": len(motifs),
                "identities": len(rows),
                "lengths": dict(Counter(str(len(row["witness"])) for row in labels)),
                "first": dict(Counter(row["witness"][0][0] for row in labels)),
                "steps": sum(len(row["witness"]) for row in labels),
            }
        result[stage + "_test"] = questions
        result[stage + "_reference"] = answers
    audit.update(
        new_identities=len(pool.used) - before[0],
        new_shapes=len(pool.shapes) - before[1],
        new_layouts=len(pool.layouts) - before[2],
    )
    return result, audit
