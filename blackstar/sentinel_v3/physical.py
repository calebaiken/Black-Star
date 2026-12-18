"""Physical laws are conditional. Numerical evidence is limited to supplied samples."""

import math
from dataclasses import replace

import sympy as sp
import torch

from .grammar import Term, combine, guard, same_units
from .identities import allowed, compare, smooth_region
from .types import Evidence, Refusal, Report, require
from .types import Outcome as O


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), "finite real number required")
    return float(value)


def samples(values):
    """Bound the sample count before materialization. Real arrays with rank ≤ 3."""
    if isinstance(values, torch.Tensor):
        require(
            values.numel() <= 65536
            and values.ndim <= 3
            and not values.is_complex()
            and values.dtype != torch.bool,
            "unsupported tensor",
        )
        return values.detach().to("cpu", dtype=torch.float64)
    budget = 65536

    def visit(items, level):
        nonlocal budget
        budget -= 1
        require(budget >= 0, "sample limit exceeded")
        if isinstance(items, (tuple, list)):
            require(level < 3 and len(items) <= budget, "invalid sample shape")
            return [visit(i, level + 1) for i in items]
        require(type(items) in (int, float), "non-numeric observation")
        return float(items)

    return torch.tensor(visit(values, 0), dtype=torch.float64)


def representable(values, precision):
    """The relative epsilon model applies to finite normal numbers and exact zeros."""
    require(precision in ("float32", "float64"), "invalid precision")
    limits = torch.finfo(getattr(torch, precision))
    magnitude = values.abs()
    return bool(
        ((magnitude == 0) | ((magnitude >= limits.tiny) & (magnitude <= limits.max))).all()
    )


def residual(
    values, tolerance=1e-6, scale=1.0, precision="float64", check="residual", conditioning=1.0
):
    tol = number(tolerance)
    size = number(scale)
    require(
        tol >= 0 and size > 0 and precision in ("float32", "float64"),
        "invalid tolerance, scale or precision",
    )
    data = samples(values)
    if not data.numel():
        return Report(O.INCONCLUSIVE, check, "empty sample")
    if not representable(data, precision) or not representable(samples(size), precision):
        return Report(O.NUMERICALLY_UNRESOLVED, check, "samples outside the stated precision")
    err = data.abs().max().item() / size
    eps = torch.finfo(getattr(torch, precision)).eps
    # Normalization can round both input and scale. At large ratios an
    # absolute epsilon even disappears from err + epsilon in double precision.
    margin = 2 * eps * max(1.0, conditioning, err)
    if not (math.isfinite(err) and math.isfinite(margin)):
        return Report(O.NUMERICALLY_UNRESOLVED, check, "nonfinite samples or normalization")
    gap = tol - err
    if gap < -margin:
        outcome = O.CONTRADICTED
    elif gap > margin:
        outcome = O.VERIFIED
    else:
        outcome = O.NUMERICALLY_UNRESOLVED
    evidence = Evidence(
        "sampled maximum",
        "dimensionless error and resolution screen",
        {"error": err, "tolerance": tol, "resolution": margin, "sample_count": data.numel()},
    )
    return Report(
        outcome, check, "sampled residual only", "sampled", evidence=(evidence,), error=err
    )


# Conditions for inferring a conserved quantity with zero net exchange.
CLOSED = {
    "energy": {"isolated", "conservative"},
    "momentum": {"isolated", "zero_external_force"},
    "angular_momentum": {"isolated", "central", "zero_external_torque"},
}
OPEN = {
    "energy": {"damped", "driven", "damped_driven"},
    "momentum": {"external_force"},
    "angular_momentum": {"external_torque"},
}


def balance(
    law,
    values,
    environment=None,
    exchanges=None,
    tolerance=1e-6,
    scale=1.0,
    precision="float64",
):
    require(law in CLOSED, "unknown balance")
    data = samples(values)
    require(
        data.ndim in (1, 2) and data.size(0) >= 2 and data.numel() > 0,
        "expected [time] or [time,component]",
    )
    if law == "energy":
        require(data.ndim == 1, "total energy is scalar at each time")
    assumptions = (f"{law}: {environment}",)
    if environment not in CLOSED[law] | OPEN[law]:
        return Report(
            O.ASSUMPTION_DEPENDENT,
            "balance",
            "applicability has not been established",
            obligations=("declare the physical environment and net exchanges",),
        )
    if environment in OPEN[law] and exchanges is None:
        return Report(
            O.CONTRADICTED,
            "balance",
            "unconditional conservation does not follow in this environment",
            evidence=(Evidence("applicability", "exchange term required"),),
            assumptions=assumptions,
            obligations=("supply work, impulse or angular impulse per interval",),
        )
    delta = data.diff(dim=0)
    supplied = torch.zeros_like(delta) if exchanges is None else samples(exchanges)
    require(delta.shape == supplied.shape, "one signed exchange per interval and component")
    if not representable(data, precision) or not representable(supplied, precision):
        return Report(O.NUMERICALLY_UNRESOLVED, "balance", "unresolved states or exchanges")
    if (environment in CLOSED[law] and supplied.ne(0).any()) or (
        environment == "damped" and supplied.gt(0).any()
    ):
        return Report(
            O.CONTRADICTED,
            "balance",
            "exchange inconsistent with system assumptions",
            assumptions=assumptions,
        )
    mismatch = delta - supplied
    # Check local balance and accumulated drift to catch a small systematic bias.
    checks = torch.stack((mismatch, mismatch.cumsum(0)))
    size = number(scale)
    require(size > 0, "positive balance scale required")
    conditioning = (2 * data.abs().max().item() + supplied.abs().sum().item()) / size
    result = residual(checks, tolerance, scale, precision, "balance", conditioning)
    return replace(
        result, assumptions=assumptions, detail=f"{law} increments and cumulative balance"
    )


def particle_invariants(positions, velocities, masses, potential):
    """[time,particle,3] inertial Cartesian samples. Potential is total per time."""
    q, v, m, u = map(samples, (positions, velocities, masses, potential))
    require(
        q.shape == v.shape
        and q.ndim == 3
        and q.shape[2] == 3
        and m.shape == (q.shape[1],)
        and (m > 0).all()
        and u.shape == (q.shape[0],),
        "expected matching Cartesian data, positive masses and per-time potential",
    )
    p = v * m[:, None]
    return {
        "energy": 0.5 * (v * p).sum((1, 2)) + u,
        "momentum": p.sum(1),
        "angular_momentum": torch.linalg.cross(q, p, dim=-1).sum(1),
    }


def probability(density, spacing, tolerance=1e-6, precision="float64"):
    rho = samples(density)
    dx = number(spacing)
    require(
        1 <= rho.ndim <= 2 and rho.numel() > 0 and dx > 0,
        "expected uniform positive grid spacing and densities",
    )
    if not representable(rho, precision) or not representable(samples(dx), precision):
        return Report(O.NUMERICALLY_UNRESOLVED, "probability", "unresolved density")
    if (rho < 0).any():
        return Report(O.DOMAIN_VIOLATION, "probability", "negative probability density")
    mass = rho.sum(-1) * dx
    result = residual(
        mass - 1,
        tolerance,
        precision=precision,
        check="probability",
        conditioning=mass.abs().max().item(),
    )
    return replace(result, detail="rectangular quadrature of nonnegative density")


def convergence(estimates, min_order=1.0, ratio=2.0, precision="float64"):
    """Successive resolutions, aligned samples, constant refinement factor."""
    data = samples(estimates)
    ratio = number(ratio)
    minimum = number(min_order)
    require(
        data.ndim
        and 3 <= len(data) <= 16
        and ratio > 1
        and minimum > 0
        and precision in ("float32", "float64"),
        "invalid resolution study",
    )
    if not representable(data, precision):
        return Report(O.NUMERICALLY_UNRESOLVED, "convergence", "unresolved estimates")
    if not data.numel():
        return Report(O.INCONCLUSIVE, "convergence", "empty sample")
    result = _refinement(data, ratio, minimum, precision)
    if precision == "float32" and result.outcome != O.NUMERICALLY_UNRESOLVED:
        # JSON decimals arrive as doubles. A borderline claim must survive the
        # precision the experimenter actually declared, including quantization.
        rounded = _refinement(data.float().double(), ratio, minimum, precision)
        if result.outcome != rounded.outcome:
            return Report(
                O.NUMERICALLY_UNRESOLVED,
                "convergence",
                "rounding the estimates to float32 changes the order decision",
                evidence=result.evidence + rounded.evidence,
            )
    return result


def _refinement(data, ratio, minimum, precision):
    # Scale by an exact power of two before subtraction and Euclidean norms.
    # Otherwise even normal inputs can overflow or underflow when squared.
    _, exponent = math.frexp(data.abs().max().item())
    data = data / math.ldexp(0.5, exponent)
    increments = data.diff(dim=0).reshape(len(data) - 1, -1).norm(dim=1)
    threshold = 8 * torch.finfo(getattr(torch, precision)).eps * data.norm().item()
    if not increments.isfinite().all() or (increments <= threshold).any():
        return Report(
            O.NUMERICALLY_UNRESOLVED, "convergence", "differences below resolution or nonfinite"
        )
    # Subtracting logs loses relative precision for nearly equal increments.
    ratios = increments[:-1] / increments[1:]
    if not ratios.isfinite().all() or (ratios <= 0).any():
        return Report(O.NUMERICALLY_UNRESOLVED, "convergence", "unresolved refinement ratio")
    orders = ratios.log() / math.log(ratio)
    observed = orders.min().item()
    # A fixed additive tolerance can certify order zero against a small
    # positive requirement. Only allow a few relative float64 rounding units.
    ok = observed >= minimum or math.isclose(
        observed, minimum, rel_tol=8 * torch.finfo(torch.float64).eps
    )
    if (
        minimum <= 8 * torch.finfo(getattr(torch, precision)).eps
        and (increments.diff().abs() <= threshold).any()
    ):
        return Report(O.NUMERICALLY_UNRESOLVED, "convergence", "order below resolution")
    evidence = Evidence(
        "refinement",
        "minimum observed order",
        {"minimum": minimum, "observed": observed, "ratio": ratio},
    )
    return Report(
        O.VERIFIED if ok else O.CONTRADICTED,
        "convergence",
        "empirical order on aligned samples",
        "sampled",
        evidence=(evidence,),
    )


def symmetry(scope, candidate, variable="x", parity="even"):
    require(parity in ("even", "odd"), "unsupported parity")
    x = scope.variable(variable)
    if not allowed(scope, x.value, -x.value) or scope.excluded:
        raise Refusal("domain not established reflection invariant", O.ASSUMPTION_DEPENDENT)
    f = scope.parse(candidate)
    scope.check_dependencies(f, variable)
    reflected = scope.parse(candidate, {variable: replace(x, value=-x.value)})
    if parity == "odd":
        f = replace(f, value=-f.value)
    return compare(scope, reflected, f, "symmetry", parity)


def ode(scope, candidate, coefficients, forcing, variable="x", conditions=()):
    """Linear ODE coefficients listed from order zero through order four."""
    require(
        isinstance(coefficients, (list, tuple)) and 2 <= len(coefficients) <= 5,
        "expected two to five coefficients",
    )
    terms = [{"axes": [variable] * i, "coefficient": a} for i, a in enumerate(coefficients)]
    require(
        isinstance(conditions, (list, tuple)) and len(conditions) <= 12,
        "invalid ODE conditions",
    )
    converted = []
    for bc in conditions:
        require(
            isinstance(bc, dict)
            and set(bc) == {"kind", "order", "at", "value"}
            and type(bc["order"]) is int
            and 0 <= bc["order"] < len(coefficients),
            "invalid condition order",
        )
        converted.append(
            {
                "axes": [variable] * bc["order"],
                "at": {variable: bc["at"]},
                "value": bc["value"],
                "kind": bc["kind"],
            }
        )
    return differential(scope, candidate, terms, forcing, converted, "ode")


def restrict(scope, term, points):
    for x in points:
        scope.check_dependencies(term, x.name)
    remaining = tuple(r for g in term.guards for r in guard(g.value.xreplace(points), g.kind))
    return replace(term, value=term.value.xreplace(points), guards=remaining)


def differential(scope, candidate, terms, forcing, conditions=(), kind="pde"):
    """Sum coefficient * partial derivatives. Coefficients may depend on coordinates."""
    f = scope.parse(candidate)
    require(
        scope.real and not f.value.has(sp.Abs, sp.Piecewise), "requires smooth real trial field"
    )
    require(
        isinstance(terms, (tuple, list)) and 1 <= len(terms) <= 12,
        "bounded differential operator required",
    )
    require(
        isinstance(conditions, (list, tuple)) and len(conditions) <= 12,
        "invalid boundary conditions",
    )

    def derivative(axes):
        require(
            isinstance(axes, (tuple, list)) and len(axes) <= 4, "at most fourth derivatives"
        )
        field = f
        for name in axes:
            x = scope.variable(name)
            require(not x.value.is_integer, "continuous variable required")
            scope.check_dependencies(field, name)
            smooth_region(scope, field)
            field = replace(
                field,
                value=sp.diff(field.value, x.value),
                dimension=field.dimension / x.dimension,
            )
            require(sp.count_ops(field.value) <= 192, "derivative too complex")
        return field

    total = Term(sp.Integer(0))
    operator = {}
    for entry in terms:
        require(
            isinstance(entry, dict) and set(entry) == {"axes", "coefficient"},
            "invalid differential term",
        )
        coefficient = scope.parse(entry["coefficient"])
        if coefficient.value == 0 and not coefficient.guards:
            continue
        axes = entry["axes"]
        require(isinstance(axes, (list, tuple)) and len(axes) <= 4, "invalid derivative axes")
        key = tuple(sorted(axes))
        operator[key] = combine(operator.get(key, Term(sp.Integer(0))), coefficient, "+")
    for axes, coefficient in operator.items():
        total = combine(total, combine(coefficient, derivative(axes), "*"), "+")
    require(
        # A coefficient can vanish identically only after expanding it or
        # combining equivalent mixed partials. Require evidence for at least
        # one nontrivial differential term, even for a zero trial field.
        any(
            axes and compare(scope, c, Term(sp.Integer(0))).outcome == O.CONTRADICTED
            for axes, c in operator.items()
        ),
        "a provably nontrivial derivative term is required",
    )
    reports = [compare(scope, total, scope.parse(forcing), "equation")]
    for condition in conditions:
        require(
            isinstance(condition, dict)
            and set(condition) == {"axes", "at", "value", "kind"}
            and condition["kind"] in ("initial", "boundary"),
            "invalid boundary condition fields",
        )
        field = derivative(condition["axes"])
        require(
            isinstance(condition["at"], dict) and 1 <= len(condition["at"]) <= 4,
            "point or boundary required",
        )
        points = {}
        for name, text in condition["at"].items():
            x = scope.variable(name)
            point = scope.parse(text)
            same_units(point, x)
            require(
                not point.guards and not point.value.free_symbols, "fixed coordinate required"
            )
            points[x.value] = point.value
        if any(not allowed(scope, x, value, points) for x, value in points.items()):
            raise Refusal("condition outside declared domain", O.DOMAIN_VIOLATION)

        expected = scope.parse(condition["value"])
        reports.append(
            compare(
                scope,
                restrict(scope, field, points),
                restrict(scope, expected, points),
                condition["kind"],
            )
        )
    status = O.VERIFIED
    if any(r.outcome == O.CONTRADICTED for r in reports):
        status = O.CONTRADICTED
    elif any(r.outcome != O.VERIFIED for r in reports):
        status = (
            O.PARTIALLY_VERIFIED
            if any(r.outcome == O.VERIFIED for r in reports)
            else O.INCONCLUSIVE
        )
    return Report(
        status,
        kind,
        "differential residual and supplied conditions only",
        evidence=tuple(Evidence(r.check, r.outcome.value + " " + r.detail) for r in reports),
        obligations=tuple(o for r in reports for o in r.obligations),
    )
