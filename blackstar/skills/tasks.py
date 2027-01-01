"""Frozen task generators for algebraic/calculus skill acquisition and physics.

Shape groups are the unit of splitting: every concrete structure shape belongs
to exactly one split (train, dev, test, or physics), so no shape can leak across
train/dev/final.  Instances within a group vary coefficients only.

Targets are constructed by executing the manifest ``intended`` sequence of
primitive rules and are then independently validated with ``verify_trace``
(MIR equivalence / SymPy differentiation / structural substitution).  No
target is accepted without that independent check.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from functools import partial

from ..mir import Assumptions, Store, guard_implied, parse, required_guards
from .rules import apply_rule
from .verify import ProofStep, verify_trace


@dataclass(frozen=True)
class TaskSpec:
    id: str
    group: str
    family: str
    shape: str
    split: str
    domain: str
    source: str
    target: str
    assumptions: Assumptions
    variable: str | None = None
    substitutions: tuple[tuple[str, str], ...] = ()
    intended: tuple[str, ...] = ()
    note: str = ""

    def assumptions_dict(self) -> dict:
        A = self.assumptions
        return {
            "positive": sorted(A.positive),
            "negative": sorted(A.negative),
            "nonnegative": sorted(A.nonnegative),
            "nonpositive": sorted(A.nonpositive),
            "nonzero": sorted(A.nonzero),
            "integer": sorted(A.integer),
            "excluded": sorted(A.excluded),
        }

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "group": self.group,
            "family": self.family,
            "shape": self.shape,
            "split": self.split,
            "domain": self.domain,
            "source": self.source,
            "target": self.target,
            "assumptions": self.assumptions_dict(),
            "variable": self.variable,
            "substitutions": [list(pair) for pair in self.substitutions],
            "intended": list(self.intended),
            "note": self.note,
        }

    @staticmethod
    def from_dict(record: dict) -> TaskSpec:
        a = record["assumptions"]
        assumptions = Assumptions(
            positive=frozenset(a.get("positive", ())),
            negative=frozenset(a.get("negative", ())),
            nonnegative=frozenset(a.get("nonnegative", ())),
            nonpositive=frozenset(a.get("nonpositive", ())),
            nonzero=frozenset(a.get("nonzero", ())),
            integer=frozenset(a.get("integer", ())),
            excluded=frozenset(a.get("excluded", ())),
        )
        return TaskSpec(
            id=record["id"],
            group=record["group"],
            family=record["family"],
            shape=record["shape"],
            split=record["split"],
            domain=record["domain"],
            source=record["source"],
            target=record["target"],
            assumptions=assumptions,
            variable=record.get("variable"),
            substitutions=tuple(tuple(p) for p in record.get("substitutions", ())),
            intended=tuple(record.get("intended", ())),
            note=record.get("note", ""),
        )


# ---------------------------------------------------------------------------
# target construction and independent validation


def close_assumptions(
    store: Store,
    source: int,
    replacements: list[int],
    base: Assumptions | None = None,
) -> Assumptions:
    """Add ``!=0`` definedness guards of the source and substitutions."""
    base = base or Assumptions()
    excluded = set(base.excluded)
    extra: list[tuple[str, str]] = []
    for nid in [source, *replacements]:
        for guard in required_guards(store, nid):
            if guard.kind == "!=0":
                label = store.render(guard.nid)
                if label not in excluded:
                    excluded.add(label)
                    extra.append(("excluded", label))
            elif not guard_implied(store, guard, base):
                raise ValueError(f"unsupported undischarged domain guard {guard.kind}")
    return replace(base, excluded=frozenset(excluded))


def _trace_steps(store: Store, source_nid: int, actions) -> list[ProofStep]:
    steps: list[ProofStep] = []
    current = source_nid
    for action in actions:
        guards = tuple(store.render(nid) for _, nid in action.guards)
        steps.append(
            ProofStep(
                rule=action.rule,
                before=store.render(current),
                after=store.render(action.result),
                guards=guards,
                var=action.var,
                target=action.target,
                replacement=action.replacement,
                macro=action.macro,
                address=action.address,
            )
        )
        current = action.result
    return steps


def materialize_task(
    task_id: str,
    group: str,
    family: str,
    shape: str,
    split: str,
    domain: str,
    source: str,
    intended: tuple[str, ...],
    variable: str | None = None,
    substitutions: tuple[tuple[str, str], ...] = (),
    base_assumptions: Assumptions | None = None,
    note: str = "",
) -> TaskSpec:
    """Execute ``intended`` to build the target and validate it independently."""
    store = Store()
    source_nid = parse(store, source)
    subs_nids = tuple((name, parse(store, expr)) for name, expr in substitutions)
    assumptions = close_assumptions(
        store, source_nid, [nid for _, nid in subs_nids], base_assumptions
    )
    current = source_nid
    actions = []
    for rule in intended:
        action = apply_rule(store, current, rule, var=variable, substitutions=subs_nids)
        if action is None:
            raise ValueError(f"intended rule {rule!r} not applicable for {task_id}")
        actions.append(action)
        current = action.result
    target = store.render(current)
    if parse(store, target) != current:
        raise ValueError("target failed MIR round trip")
    steps = _trace_steps(store, source_nid, actions)
    check = verify_trace(
        source, target, steps, assumptions, variable=variable, substitutions=substitutions
    )
    if not check.ok or not check.total:
        raise ValueError(
            f"intended derivation failed independent validation for {task_id}: "
            f"{check.status} {check.detail} residual={check.residual_guards}"
        )
    return TaskSpec(
        id=task_id,
        group=group,
        family=family,
        shape=shape,
        split=split,
        domain=domain,
        source=source,
        target=target,
        assumptions=assumptions,
        variable=variable,
        substitutions=substitutions,
        intended=intended,
        note=note,
    )


# ---------------------------------------------------------------------------
# small expression string helpers


def _poly(coeffs: list[int], var: str = "x") -> str:
    """Build a parenthesised polynomial from low-to-high integer coefficients."""
    parts: list[tuple[str, str]] = []
    for power in range(len(coeffs) - 1, -1, -1):
        coeff = coeffs[power]
        if coeff == 0:
            continue
        magnitude = abs(coeff)
        if power == 0:
            body = str(magnitude)
        elif power == 1:
            body = var if magnitude == 1 else f"{magnitude}*{var}"
        else:
            body = f"{var}**{power}" if magnitude == 1 else f"{magnitude}*{var}**{power}"
        parts.append(("-" if coeff < 0 else "+", body))
    if not parts:
        return "0"
    text = ("-" if parts[0][0] == "-" else "") + parts[0][1]
    for sign, body in parts[1:]:
        text += f" {sign} {body}"
    return f"({text})"


def _nonzero_choices(rng: random.Random, low: int, high: int, count: int) -> list[int]:
    pool = [v for v in range(low, high + 1) if v != 0]
    return rng.sample(pool, count)


# ---------------------------------------------------------------------------
# algebra generators


def _gen_ratio(kind: str, rng: random.Random) -> dict:
    if kind == "lin_basic":
        a, b = _nonzero_choices(rng, -6, 6, 2)
        A, B = _poly([a, 1]), _poly([b, 1])
    elif kind == "lin_shift":
        a, b = _nonzero_choices(rng, 1, 6, 2)
        A, B = _poly([a, 1]), _poly([-b, 1])
    elif kind == "lin_coeff":
        a = rng.randint(2, 4)
        c = rng.choice([d for d in (1, 2, 3, 4) if d != a])
        b, d = _nonzero_choices(rng, -5, 5, 2)
        A, B = _poly([b, a]), _poly([d, c])
    elif kind == "quad_monomial":
        a, b = _nonzero_choices(rng, -6, 6, 2)
        A, B = _poly([a, 0, 1]), _poly([b, 0, 1])
    elif kind == "quad_lin":
        a, c = _nonzero_choices(rng, -4, 4, 2)
        b = rng.choice([d for d in (1, 2, 3, 4)])
        A, B = _poly([a, 0, 1]), _poly([c, b])
    elif kind == "mixed_poly":
        a = rng.randint(2, 3)
        c = rng.choice([d for d in (1, 2, 3) if d != a])
        b, e = _nonzero_choices(rng, -4, 4, 2)
        A, B = _poly([b, 1, a]), _poly([e, c])
    else:  # pragma: no cover
        raise KeyError(kind)
    source = f"({A}**2 - {B}**2)/({A} - {B})"
    return {
        "source": source,
        "intended": ("diff_squares", "cancel_common"),
        "domain": "algebra",
        "variable": None,
        "substitutions": (),
    }


def _gen_factor(kind: str, rng: random.Random) -> dict:
    a, b, c = _nonzero_choices(rng, -5, 5, 3)
    if kind == "lin_C":
        C, A, B = _poly([c, 1]), _poly([a, 1]), _poly([b, 1])
        source = f"{C}*{A} + {C}*{B}"
        intended = ("factor_common", "collect_terms")
    elif kind == "poly_C":
        p, q = _nonzero_choices(rng, 2, 4, 2)
        C = _poly([c, 2])
        A, B = _poly([a, p]), _poly([b, q])
        source = f"{C}*{A} + {C}*{B}"
        intended = ("factor_common", "collect_terms")
    elif kind == "quad_C":
        C, A, B = _poly([c, 0, 1]), _poly([a, 1]), _poly([b, 1])
        source = f"{C}*{A} + {C}*{B}"
        intended = ("factor_common", "collect_terms")
    elif kind == "two_factor_C":
        C = f"{_poly([a, 1])}*{_poly([b, 1])}"
        A, B = _poly([c, 1]), _poly([-a, 1])
        if A == B:
            A = _poly([c + 3, 1])
        source = f"{C}*{A} + {C}*{B}"
        intended = ("factor_common", "collect_terms")
    elif kind == "neg_term":
        C, A, B = _poly([c, 1]), _poly([b, 2]), _poly([a, 3])
        source = f"{C}*{A} - {C}*{B}"
        intended = ("factor_common",)
    elif kind == "with_num":
        C, A, B = _poly([c, 1]), _poly([a, 1]), _poly([b, 1])
        source = f"2*{C}*{A} + 2*{C}*{B}"
        intended = ("factor_common", "collect_terms")
    elif kind == "single_diff_C":
        p, q = rng.sample([2, 3, 4, 5], 2)
        C, A, B = _poly([c, 1]), f"{p}*x", f"{q}*x"
        source = f"{C}*{A} - {C}*{B}"
        intended = ("factor_common", "collect_terms")
    else:  # pragma: no cover
        raise KeyError(kind)
    return {
        "source": source,
        "intended": intended,
        "domain": "algebra",
        "variable": None,
        "substitutions": (),
    }


def _gen_fraction(kind: str, rng: random.Random) -> dict:
    a, b = _nonzero_choices(rng, -6, 6, 2)
    p, q = rng.sample([2, 3, 4], 2)
    c, d = rng.sample([2, 3, 4, 5, 6], 2)
    Qp, Sp = _poly([-a, 1]), _poly([b, 1])
    if kind == "unit_den_plus":
        source = f"1/{Qp} + 1/{Sp}"
        intended = ("add_fractions", "collect_terms")
    elif kind == "unit_den_coeff":
        Qc, Sc = _poly([-a, p]), _poly([b, q])
        source = f"1/{Qc} + 1/{Sc}"
        intended = ("add_fractions", "collect_terms")
    elif kind == "const_num_den_plus":
        source = f"{c}/{Qp} + {d}/{Sp}"
        intended = ("add_fractions", "expand", "collect_terms")
    elif kind == "unit_mixed_num":
        source = f"{c}/{Qp} + 1/{Sp}"
        intended = ("add_fractions", "expand", "collect_terms")
    elif kind == "const_num_den_coeff":
        Qc, Sc = _poly([-a, p]), _poly([b, q])
        source = f"{c}/{Qc} + {d}/{Sc}"
        intended = ("add_fractions", "expand", "collect_terms")
    elif kind == "three_unit_fracs":
        third = rng.choice([v for v in range(1, 7) if v not in (a, b)])
        Tp = _poly([-third, 1])
        source = f"1/{Qp} + 1/{Sp} + 1/{Tp}"
        intended = ("add_fractions", "add_fractions", "expand", "collect_terms")
    else:  # pragma: no cover
        raise KeyError(kind)
    return {
        "source": source,
        "intended": intended,
        "domain": "algebra",
        "variable": None,
        "substitutions": (),
    }


def _gen_derivative(kind: str, rng: random.Random) -> dict:
    a, b, c = _nonzero_choices(rng, -5, 5, 3)
    n = rng.choice([2, 3, 4])
    if kind == "monic_shift":
        A = _poly([a, 1])
        source = f"{A}**{n}"
        intended = ("differentiate", "arith")
    elif kind == "quad_base":
        A = _poly([c, b, 1])
        source = f"{A}**{rng.choice([2, 3])}"
        intended = ("differentiate", "arith")
    elif kind == "neg_power":
        A = _poly([a, 1])
        source = f"{A}**-{rng.choice([2, 3])}"
        intended = ("differentiate", "arith")
    elif kind == "scaled_const":
        A = _poly([a, 1])
        coeff = rng.randint(2, 5)
        source = f"{coeff}*{A}**{n}"
        intended = ("differentiate", "arith")
    elif kind == "trig_linear":
        p, q = rng.sample([1, 2, 3, 4, 5], 2)
        source = f"{p}*sin(x) + {q}*cos(x)"
        intended = ("differentiate", "arith", "collect_terms")
    elif kind == "chain_exp":
        A = _poly([b, rng.choice([2, 3, 4])])
        source = f"exp({A})"
        intended = ("differentiate", "arith")
    elif kind == "div_quotient":
        N = _poly([a, 0, 1])
        D = _poly([-b, 1])
        source = f"{N}/{D}"
        intended = ("differentiate", "arith", "expand", "collect_terms")
    elif kind == "product_rule":
        A, B = _poly([a, 1]), _poly([b, 1])
        source = f"{A}*{B}"
        intended = ("differentiate", "arith", "collect_terms")
    else:  # pragma: no cover
        raise KeyError(kind)
    return {
        "source": source,
        "intended": intended,
        "domain": "calculus",
        "variable": "x",
        "substitutions": (),
    }


def _gen_substitute(kind: str, rng: random.Random) -> dict:
    c = rng.randint(2, 7)
    if kind == "two_term":
        source = f"{c}*w*z*u + p*q*z"
        substitution = ("u", f"-(p*q)/({c}*w)")
    elif kind == "three_term":
        source = f"{c}*w*z*u + p*q*z + r"
        substitution = ("u", f"-(p*q)/({c}*w)")
    elif kind == "scaled":
        source = f"w*z*u + {c}*p*q*z"
        substitution = ("u", f"-({c}*p*q)/w")
    elif kind == "coefficient_two_term":
        source = f"{c}*w*z*u + {c}*p*z"
        substitution = ("u", "-p/w")
    elif kind == "different_sub":
        source = f"{c}*w*z*u - {c}*p*q*z"
        substitution = ("u", "(p*q)/w")
    elif kind == "scaled_three":
        source = f"w*z*u + {c}*p*q*z"
        substitution = ("u", f"-({c}*p*q)/w")
    else:  # pragma: no cover
        raise KeyError(kind)
    return {
        "source": source,
        "intended": ("substitute", "cancel_product", "collect_terms"),
        "domain": "algebra",
        "variable": None,
        "substitutions": (substitution,),
    }


ALGEBRA_SHAPES: dict[str, tuple[str, str, str, callable]] = {}
for _shape, _split in (
    ("lin_basic", "train"),
    ("lin_shift", "train"),
    ("lin_coeff", "train"),
    ("quad_monomial", "dev"),
    ("quad_lin", "test"),
    ("mixed_poly", "test"),
):
    ALGEBRA_SHAPES[f"ratio_sqdiff/{_shape}"] = (
        "ratio_sqdiff",
        _shape,
        _split,
        partial(_gen_ratio, _shape),
    )
for _shape, _split in (
    ("lin_C", "train"),
    ("poly_C", "train"),
    ("quad_C", "train"),
    ("with_num", "dev"),
    ("neg_term", "dev"),
    ("two_factor_C", "test"),
    ("single_diff_C", "test"),
):
    ALGEBRA_SHAPES[f"common_factor/{_shape}"] = (
        "common_factor",
        _shape,
        _split,
        partial(_gen_factor, _shape),
    )
for _shape, _split in (
    ("unit_den_plus", "train"),
    ("unit_den_coeff", "train"),
    ("const_num_den_plus", "train"),
    ("const_num_den_coeff", "dev"),
    ("unit_mixed_num", "test"),
    ("three_unit_fracs", "test"),
):
    ALGEBRA_SHAPES[f"fraction_add/{_shape}"] = (
        "fraction_add",
        _shape,
        _split,
        partial(_gen_fraction, _shape),
    )
for _shape, _split in (
    ("monic_shift", "train"),
    ("quad_base", "train"),
    ("neg_power", "train"),
    ("scaled_const", "train"),
    ("trig_linear", "dev"),
    ("chain_exp", "dev"),
    ("div_quotient", "test"),
    ("product_rule", "test"),
):
    ALGEBRA_SHAPES[f"derivative_power/{_shape}"] = (
        "derivative_power",
        _shape,
        _split,
        partial(_gen_derivative, _shape),
    )
for _shape, _split in (
    ("two_term", "train"),
    ("three_term", "train"),
    ("scaled", "train"),
    ("coefficient_two_term", "dev"),
    ("different_sub", "test"),
    ("scaled_three", "test"),
):
    ALGEBRA_SHAPES[f"substitute_conserve/{_shape}"] = (
        "substitute_conserve",
        _shape,
        _split,
        partial(_gen_substitute, _shape),
    )


# ---------------------------------------------------------------------------
# physics generators


def _gen_physics(kind: str, rng: random.Random) -> dict:
    # Numeric prefactors vary across instances while the symbolic structure of
    # each physical law is fixed, so groups stay structurally disjoint.
    if kind == "harmonic":
        c = rng.randint(1, 6)
        source, variable = f"({c}/2)*k*x**2", "x"
        intended = ("differentiate", "arith")
        substitutions = ()
    elif kind == "coupled":
        c1, c2 = rng.randint(1, 4), rng.randint(1, 4)
        source = f"({c1}/2)*k1*x1**2 + ({c2}/2)*k2*(x2 - x1)**2"
        variable = "x1"
        intended = ("differentiate", "arith")
        substitutions = ()
    elif kind == "pendulum":
        c = rng.randint(1, 6)
        source, variable = f"{c}*m*g*L*(1 - cos(theta))", "theta"
        intended = ("differentiate", "arith")
        substitutions = ()
    elif kind == "quartic":
        c, d = rng.randint(1, 4), rng.randint(1, 4)
        source = f"({c}/2)*k*x**2 + ({d}/4)*lam*x**4"
        variable = "x"
        intended = ("differentiate", "arith")
        substitutions = ()
    elif kind == "central_gravity":
        c = rng.randint(1, 6)
        source, variable = f"-({c}*G*M*m/r)", "r"
        intended = ("differentiate", "arith")
        substitutions = ()
    elif kind == "driven":
        c, d = rng.randint(1, 4), rng.randint(1, 4)
        source = f"({c}/2)*k*(x - {d}*sin(w*t))**2"
        variable = "x"
        intended = ("differentiate", "arith")
        substitutions = ()
    elif kind == "double_well":
        c, d = rng.randint(1, 4), rng.randint(1, 4)
        source, variable = f"-({c}*A*x**2) + {d}*B*x**4", "x"
        intended = ("differentiate", "arith")
        substitutions = ()
    elif kind == "ho_conserve":
        c = rng.randint(1, 6)
        source, variable = f"m*v*a + {c}*k*x*v", None
        intended = ("substitute", "cancel_product", "collect_terms")
        substitutions = (("a", f"-({c}*k*x)/m"),)
    elif kind == "quartic_conserve":
        c, d = rng.randint(1, 4), rng.randint(1, 4)
        source = f"m*v*a + {c}*k*x*v + {d}*lam*x**3*v"
        variable = None
        intended = ("substitute", "cancel_product", "expand", "collect_terms")
        substitutions = (("a", f"(-({c}*k*x) - {d}*lam*x**3)/m"),)
    elif kind == "pendulum_conserve":
        c = rng.randint(1, 6)
        source = f"m*L*L*v*a + {c}*m*g*L*sin(theta)*v"
        variable = None
        intended = ("substitute", "cancel_product", "collect_terms")
        substitutions = (("a", f"-({c}*g*sin(theta))/L"),)
    elif kind == "double_well_conserve":
        c, d = rng.randint(1, 4), rng.randint(1, 4)
        source = f"m*v*a + (-2*{c}*A*x + 4*{d}*B*x**3)*v"
        variable = None
        intended = ("substitute", "cancel_product", "expand", "collect_terms")
        substitutions = (("a", f"(2*{c}*A*x - 4*{d}*B*x**3)/m"),)
    else:  # pragma: no cover
        raise KeyError(kind)
    return {
        "source": source,
        "intended": intended,
        "domain": "physics",
        "variable": variable,
        "substitutions": substitutions,
    }


PHYSICS_SHAPES: dict[str, tuple[str, str, str, callable]] = {}
for _shape in (
    "harmonic",
    "coupled",
    "pendulum",
    "quartic",
    "central_gravity",
    "driven",
    "double_well",
    "ho_conserve",
    "quartic_conserve",
    "pendulum_conserve",
    "double_well_conserve",
):
    PHYSICS_SHAPES[f"physics/{_shape}"] = (
        "physics",
        _shape,
        "physics",
        partial(_gen_physics, _shape),
    )


# ---------------------------------------------------------------------------
# dataset construction


def generate_dataset(
    seed: int,
    *,
    per_shape: dict[str, int] | None = None,
    include: tuple[str, ...] = ("train", "dev", "test", "physics"),
) -> list[TaskSpec]:
    """Deterministically generate the frozen dataset for the given seed."""
    per_shape = per_shape or {"train": 6, "dev": 5, "test": 6, "physics": 5}
    rng = random.Random(seed)
    tasks: list[TaskSpec] = []
    table = dict(ALGEBRA_SHAPES)
    table.update(PHYSICS_SHAPES)
    for key in sorted(table):
        family, shape, split, generator = table[key]
        if split not in include:
            continue
        count = per_shape.get(split, 0)
        seen: set[str] = set()
        made = 0
        attempts = 0
        while made < count:
            attempts += 1
            if attempts > count * 40 + 100:
                raise RuntimeError(f"could not generate enough instances for {key}")
            params = generator(rng)
            if params["source"] in seen:
                continue
            seen.add(params["source"])
            task_id = f"{split}-{family}-{shape}-{made:03d}"
            try:
                task = materialize_task(
                    task_id,
                    key,
                    family,
                    shape,
                    split,
                    params["domain"],
                    params["source"],
                    params["intended"],
                    variable=params.get("variable"),
                    substitutions=tuple(params.get("substitutions", ())),
                )
            except ValueError:
                continue
            tasks.append(task)
            made += 1
    return tasks


def generate_pilot(seed: int = 123) -> list[TaskSpec]:
    """Small pilot set for smoke tests; never included in confirm counts."""
    tasks = generate_dataset(
        seed,
        per_shape={"train": 2, "dev": 2, "test": 2, "physics": 2},
        include=("train", "dev", "test", "physics"),
    )
    return [
        replace(
            t,
            split="pilot-" + t.split if t.split != "physics" else "pilot-physics",
            id="pilot-" + t.id,
        )
        for t in tasks
    ]


__all__ = [
    "ALGEBRA_SHAPES",
    "PHYSICS_SHAPES",
    "TaskSpec",
    "close_assumptions",
    "generate_dataset",
    "generate_pilot",
    "materialize_task",
]
