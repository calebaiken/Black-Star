"""Trusted local AXIOM problems and unchanged, independently checked searchers."""

from dataclasses import asdict, dataclass
from random import Random

import torch

from ..autonomy import routing, search, search_data
from ..autonomy.rewrites import Goal
from ..autonomy.routes_data import DIFFERENT
from ..autonomy.routes_score import Bag
from ..autonomy.search_data import ATOMS, DEEP, _canonical, _instantiate, witness
from ..autonomy.search_score import audit_trace, recheck
from ..composition.derivations import Limits
from ..composition.expressions import Invalid, Unsupported
from ..generalization.partition import sha

ACTIONS = (*routing.METHODS, "bag", "beam_bag")
LIMITS = Limits(12, 16)

# New multi-step motifs. One statistical block per row, regardless of literals.
NOVEL = (
    (
        "(a-v)**2",
        "(a-v)*(a-v)",
        "a*(a-v)-v*(a-v)",
        "(a*a-a*v)-v*(a-v)",
        "(e-a*v)-v*(a-v)",
        "(e-a*v)-(v*a-v*v)",
        "(e-a*v)-(v*a-v**2)",
    ),
    (
        "(a+v)*(b-v)",
        "a*(b-v)+v*(b-v)",
        "(a*b-a*v)+v*(b-v)",
        "(c-a*v)+v*(b-v)",
        "(c-a*v)+(v*b-v*v)",
        "(c-a*v)+(v*b-v**2)",
    ),
    ("(a*v-b*v)*v", "((a-b)*v)*v", "(f*v)*v", "f*(v*v)", "f*v**2", "v**2*f"),
    (
        "(v+a)*b-(v-a)*b",
        "((v+a)-(v-a))*b",
        "b*((v+a)-(v-a))",
        "b*(v+a)-b*(v-a)",
        "(b*v+b*a)-b*(v-a)",
        "(b*v+c)-b*(v-a)",
    ),
    ("a*(v*(v*b))", "a*((v*v)*b)", "a*(v**2*b)", "a*(b*v**2)", "(a*b)*v**2", "c*v**2"),
    (
        "(v*b+v*a)*(v-b)",
        "(v*(b+a))*(v-b)",
        "(v*d)*(v-b)",
        "(v*d)*v-(v*d)*b",
        "v*(d*v)-(v*d)*b",
        "v*(v*d)-(v*d)*b",
        "(v*v)*d-(v*d)*b",
        "v**2*d-(v*d)*b",
    ),
    (
        "(a-v)*a+(v+b)*a",
        "((a-v)+(v+b))*a",
        "((a-v)+(b+v))*a",
        "(((a-v)+b)+v)*a",
        "a*(((a-v)+b)+v)",
        "a*((a-v)+b)+a*v",
        "(a*(a-v)+a*b)+a*v",
        "(a*(a-v)+c)+a*v",
    ),
    ("v*(a-b)+v*b", "v*f+v*b", "v*(f+b)", "v*a", "a*v"),
)


@dataclass(frozen=True)
class Problem:
    source: str
    target: str
    assumption: str


def bank(counts, auxiliary):
    """Allocate unordered motif pairs once. Reject AC/renaming and polynomial collisions."""
    used, shapes, routes = set(), set(), set()
    rng = Random(781100)
    lessons = []
    for i in range(auxiliary):
        q, label = search_data._draw(rng, "train", i, used, shapes)
        lessons.append({**q, "costs": label["costs"]})
    search_data._neighbors.cache_clear()
    base = (*ATOMS, *DEEP, *DIFFERENT)
    pairs = [
        (i, j)
        for i in range(len(base))
        for j in range(len(ATOMS))
        if i > j and len(base[i]) + len(ATOMS[j]) >= 6
    ]
    Random(781101).shuffle(pairs)
    result = {}
    for split, n in counts.items():
        rng = Random("metis-v1/" + split)
        held = split == "confirmation"
        rows = []
        while len(rows) < n:
            k = len(rows)
            i, j = (k % len(NOVEL), k // len(NOVEL)) if held else pairs.pop()
            motif = NOVEL[i] if held else base[i]
            for _ in range(32):
                left, right = (_instantiate(m, rng, "x") for m in (motif, ATOMS[j]))
                op, outer = rng.choice("+-*"), rng.choice("+-")
                # An untouched quadratic or quartic context adds competing moves.

                literal = rng.randint(2, 73)
                tag = rng.choice(
                    [
                        "(x**2)**2",
                        "x**2",
                        f"x**2-{literal}",
                        f"{literal}*x**2",
                        f"{literal}*(x**2)**2",
                        f"(x**2)**2-{literal}",
                        f"{literal}-(x**2)**2",
                    ]
                )
                flip = rng.randrange(4)

                def join(a, b, flip=flip, op=op, outer=outer, tag=tag):
                    if flip % 2:
                        a, b = b, a
                    return (
                        f"(({a}){op}({b})){outer}({tag})"
                        if flip < 2
                        else f"({tag}){outer}(({a}){op}({b}))"
                    )

                chain = [join(a, right[0]) for a in left] + [
                    join(left[-1], b) for b in right[1:]
                ]
                try:
                    p = Problem(chain[0], chain[-1], "real")
                    g = Goal.read(**asdict(p))
                    keys = {sha(t.tree.key(abstract=True)) for t in (g.start, g.target)}
                    coef = _canonical(p.source, "x", "real")
                    if coef in used or not shapes.isdisjoint(keys):
                        continue
                    _, steps, _ = witness(chain, "x", "real")
                    route = sha([s[:2] for s in steps])
                    if route in routes:
                        continue
                except (Invalid, Unsupported):
                    continue
                used.add(coef)
                shapes.update(keys)
                routes.add(route)
                rows.append(
                    (
                        p,
                        {
                            "group": f"novel-{i}" if held else f"{i}-{j}",
                            "parent": [held, i, j],
                            "shapes": sorted(keys),
                            "polynomial": sha(coef),
                            "route": route,
                            "length": len(steps),
                        },
                    )
                )
                break
            else:
                if not held:
                    continue
                raise ArithmeticError(f"no fresh composition {split} {i} {j}")
        result[split] = rows
    return result, lessons


def specialists(lessons, steps):
    result = {"bag": Bag()}
    for kind in ("rank", "value"):
        torch.manual_seed(781102)
        model = routing.Policy(kind, 24)
        x, y = search._data(lessons, kind)
        opt = torch.optim.Adam(model.parameters(), lr=0.003)
        rng = Random(781103)
        for _ in range(steps):
            idx = rng.sample(range(len(x)), min(16, len(x)))
            opt.zero_grad()
            search.objective(model, x[idx], y[idx])[0].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        result[kind] = model.eval()
    return result


def execute(p: Problem, action: str, models: dict, limits: Limits = LIMITS):
    if action not in ACTIONS:
        raise ValueError("unknown proof strategy")
    question = asdict(p)
    trace = routing.solve(
        **question,
        method=action.replace("bag", "value"),
        limits=limits,
        model=models.get(action.removeprefix("beam_")),
    )
    if "context" not in trace:
        raise ValueError(trace["outcome"])
    goal = Goal.read(**question)
    coeff = _canonical(p.source, next(iter(goal.context.symbols)), p.assumption)
    proof = audit_trace(
        question, trace, {"coefficient": [list(c) for c in coeff]}, asdict(limits)
    )
    replay = recheck(proof) if proof else 0
    return {
        "success": bool(replay),
        "verification": "exact" if replay else "unresolved",
        "reason": trace["reason"],
        "completed": not trace["reason"].endswith("budget"),
        "expansions": trace["nodes"],
        "calls": trace["calls"] + replay,
        "search_calls": trace["calls"],
        "candidates": trace["candidates"],
        "length": replay,
        "proof": proof,
        "cost": (trace["nodes"] + trace["calls"] + replay) / (limits.nodes + 2 * limits.calls),
    }
