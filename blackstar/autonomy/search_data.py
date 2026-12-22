"""Construct independent witness chains. The searcher never gets the witnesses or costs."""

import itertools
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

from ..composition.design import STAGES
from ..composition.expressions import Invalid, Unsupported, parse
from ..generalization.grading import coefficients
from ..generalization.partition import sha
from ..geometry.records import read, require_hash
from . import programs_data
from .design import ARCHIVE, epochs
from .rewrites import Goal, Term, proposals, verify

# These identities were written directly. Each tuple is a complete local subproof.
# The symbols a,b are literals, c=a*b, d=a+b and e=a*a.
ATOMS = (
    ("a*(v+b)", "a*v+a*b", "a*v+c"),
    ("(v-a)*b", "v*b-a*b", "v*b-c"),
    ("a*v+b*v", "(a+b)*v", "d*v"),
    ("v*a-v*b", "v*(a-b)", "v*f"),
    ("a*(b*v)", "(a*b)*v", "c*v"),
    ("(v*a)*b", "v*(a*b)", "v*c"),
    ("v*a+b*v", "a*v+b*v", "(a+b)*v", "d*v"),
    ("(v+a)*(v+a)", "(v+a)**2"),
    ("(v-a)**2", "(v-a)*(v-a)", "v*(v-a)-a*(v-a)"),
    ("(v+b)+a", "v+(b+a)", "v+d"),
    ("(a-a)*v", "0*v", "0"),
    ("v+(a+b)", "v+d"),
    ("v*(v+b)", "v*v+v*b", "v**2+v*b"),
    ("a*(v+b)-a*(v-b)", "a*((v+b)-(v-b))"),
    ("(v+a)-(v+a)", "0"),
    ("(v+0)*a", "v*a", "a*v"),
    ("a+(b+v)", "(a+b)+v", "d+v"),
)
DEEP = (
    (
        "(v+a)**2",
        "(v+a)*(v+a)",
        "v*(v+a)+a*(v+a)",
        "(v*v+v*a)+a*(v+a)",
        "(v*v+v*a)+(a*v+a*a)",
        "(v**2+v*a)+(a*v+a*a)",
        "(v**2+v*a)+(a*v+e)",
    ),
    ("a*(v*b+v*a)", "a*(v*(b+a))", "a*(v*d)", "a*(d*v)", "(a*d)*v", "g*v"),
    (
        "(a*v+b*v)*(v+a)",
        "((a+b)*v)*(v+a)",
        "(d*v)*(v+a)",
        "(d*v)*v+(d*v)*a",
        "d*(v*v)+(d*v)*a",
        "d*v**2+(d*v)*a",
    ),
)
PANELS = ("compose", "deep", "quotient")


def _instantiate(pattern, rng, v):
    a, b = sorted(rng.sample(range(3, 74), 2), reverse=True)
    values = dict(
        zip(
            "abcdefgv",
            map(str, [a, b, a * b, a + b, a * a, a - b, a * (a + b), v]),
            strict=True,
        )
    )
    return ["".join(values.get(k, k) for k in text) for text in pattern]


def _chain(rng, panel, idx, v):
    if panel in ("train", "validation"):
        pattern = ATOMS[idx % len(ATOMS)]
        first = _instantiate(pattern, rng, v)
        text = rng.choice(programs_data.BASES).replace("n", "2").replace("c", "a")
        other = _instantiate((text,), rng, v)
    else:
        first = _instantiate(rng.choice(DEEP) if panel == "deep" else rng.choice(ATOMS), rng, v)
        other = _instantiate(rng.choice(ATOMS), rng, v)
    op = rng.choice(("+", "-", "*"))
    flip = rng.randrange(2)

    def join(a, b):
        left, right = (b, a) if flip else (a, b)
        return f"({left}){op}({right})"

    chain = [join(f, other[0]) for f in first] + [join(first[-1], f) for f in other[1:]]
    if panel == "quotient" or (
        panel in ("train", "validation") and idx % 7 == 1 and len(chain) <= 3
    ):
        chain.insert(0, f"({v}*({chain[0]}))/{v}")
    return chain


@lru_cache(maxsize=4096)
def _neighbors(term):
    return tuple(p.result for p in proposals(term))


def remaining(state, target):
    """Exact min(distance, 3) by complete enumeration to depth two. Syntax only."""
    if state == target:
        return 0
    first = _neighbors(state)
    if target in first:
        return 1
    return 2 if any(target in _neighbors(n) for n in first) else 3


def _canonical(text, v, domain):
    value = coefficients(text, v, "nonzero" if domain != "real" else "real")
    if not value:
        raise Unsupported("degenerate proof")
    return tuple((str(n), str(c)) for n, c in value)


def witness(chain, variable, domain):
    """Independently check every planted edge and the canonical identity."""
    goal = Goal.read(chain[0], chain[-1], domain)
    canonical = _canonical(chain[0], variable, domain)
    if goal.start == goal.target or max(int(n) for n, _ in canonical) < 1:
        raise Unsupported("trivial identity")
    states = [goal.start] + [Term(parse(t)) for t in chain[1:]]
    if any(t.tree.size > 31 or len(t.render()) > 192 for t in states):
        raise Unsupported("over-budget witness")
    if len(states) != len(set(states)):
        raise Unsupported("cyclic witness")
    steps = []
    for a, b in itertools.pairwise(states):
        if _canonical(b.render(), variable, domain) != canonical:
            raise ValueError("invalid hand-written identity")
        action = next((p for p in proposals(a) if p.result == b), None)
        if action is None or not verify(a, action, goal.context).accepted:
            raise ValueError(f"unverified planted move {a.render()} to {b.render()}")
        steps.append([action.rule, list(action.address), b.render()])
    return states, steps, canonical


def _prior():
    """Block PRs #1–7 plus the entire independent differentiation catalogue."""
    prior = read(ARCHIVE / "programs/design/index.json")
    spec = read(Path("configs/autonomy_programs.json"))
    records, _ = programs_data.design(spec)
    used, _, old, _ = programs_data.previous()
    shapes = set(map(sha, old))
    for key, value in records.items():
        require_hash(value, prior["records"][key], "earlier mathematics")
        if key.endswith("development"):
            rows = [*value["train"], *value["validation"], *value["replacements"].values()]
            for row in rows:
                used.update((row["source"], row["target"]))
                shapes.add(row["shape"])
        if key.endswith("_test"):
            for item in value:
                q = programs_data.request(**item)
                value_key = _canonical(item["text"], q.variable, item["domain"])
                used.add(value_key)
                used.add(_canonical(q.expression.render(), q.variable, "real"))
        if key.endswith("_reference"):
            for record in value:
                used.add(record["target"])
                shapes.add(record["shape"])
    return used, shapes


def _draw(rng, panel, idx, used, blocked):
    training = panel in ("train", "validation")
    v = "x" if training else "z"
    for attempt in range(2048):
        numbers = idx if attempt < 20 else rng.randrange(100)
        chain = _chain(rng, panel, numbers, v)
        domain = (
            "nonzero"
            if "/" in chain[0]
            else rng.choice(("real", "real", "positive", "nonzero"))
        )
        try:
            goal = Goal.read(chain[0], chain[-1], domain)
            key = _canonical(chain[0], v, domain)
            structures = {sha(t.tree.key(abstract=True)) for t in (goal.start, goal.target)}
            if key in used or not blocked.isdisjoint(structures):
                continue
            states, steps, key = witness(chain, v, domain)
        except (Invalid, Unsupported):
            continue
        item = {
            "source": states[0].render(),
            "target": states[-1].render(),
            "assumption": domain,
        }
        annotation = {"witness": steps, "coefficient": key, "group": sha(sorted(structures))}
        if training:
            choices = proposals(goal.start)
            if not 2 <= len(choices) <= 32:
                continue
            costs = [remaining(p.result, goal.target) for p in choices]
            if min(costs) > 2 or min(costs) == max(costs):
                continue
            annotation.update(costs=costs)
        used.add(key)
        blocked.update(structures)
        return item, annotation
    raise ArithmeticError(f"could not reserve fresh proof {panel} {idx}")


def design(plan):
    used, blocked = _prior()
    audit = {"prior_keys": len(used), "prior_shapes": len(blocked)}
    result = {}
    for stage in STAGES:
        rng = random.Random(plan["stages"][stage]["draw"])
        cfg = plan["stages"][stage]
        dev, inputs, labels = {}, {}, {}
        sections = audit[stage] = {}
        counts = {
            "train": cfg["train"],
            "validation": cfg["validation"],
            **dict(zip(PANELS, cfg["groups"], strict=True)),
        }
        for panel, count in counts.items():
            rows = [_draw(rng, panel, i, used, blocked) for i in range(count)]
            lengths = Counter(str(len(y["witness"])) for _, y in rows)
            first = Counter(y["witness"][0][0] for _, y in rows)
            sections[panel] = {
                "groups": count,
                "lengths": dict(lengths),
                "first": dict(first),
                "domain": dict(Counter(q["assumption"] for q, _ in rows)),
                "witness_checks": sum(len(y["witness"]) for _, y in rows),
            }
            if panel in ("train", "validation"):
                dev[panel] = [{**q, **y} for q, y in rows]
            else:
                inputs[panel] = [q for q, _ in rows]
                labels[panel] = [y for _, y in rows]
        if stage != "smoke" and len(sections["compose"]["first"]) < 4:
            raise ArithmeticError("too few first actions")
        result[stage + "_development"] = dev
        result[stage + "_test"] = inputs
        result[stage + "_reference"] = labels
        t = plan["training"]
        result[stage + "_banks"] = {
            str(s): epochs(cfg["train"], t["batch"], cfg.get("steps", t["steps"]), s)
            for s in cfg["seeds"]
        }
    audit.update(
        new_keys=len(used) - audit["prior_keys"],
        new_shapes=len(blocked) - audit["prior_shapes"],
    )
    _neighbors.cache_clear()
    return result, audit
