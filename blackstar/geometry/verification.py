"""Bounded geometric checks returning SENTINEL v3 evidence for local Python callers."""

from typing import Literal

from ..sentinel_v3.types import Evidence, Outcome, Report

MetricClaim = Literal["identity", "polar", "round", "inverse_round", "round_without_radius"]


def verify_metric(chart: str, claim: MetricClaim) -> Report:
    """Check a closed list of symbolic covariant metric claims. No input expression parsing."""
    if chart not in ("cartesian", "polar", "sphere") or claim not in (
        "identity",
        "polar",
        "round",
        "inverse_round",
        "round_without_radius",
    ):
        return Report(
            Outcome.UNSUPPORTED, "metric", "outside the finite chart and metric library"
        )
    import sympy as sp

    x, y, r, theta, phi, R = sp.symbols("x y r theta phi R", real=True)
    c, s = sp.cos(phi), sp.sin(phi)
    coords, embedding, assumptions = {
        "cartesian": ((x, y), (x, y), ("real plane",)),
        "polar": ((r, phi), (r * c, r * s), ("r>0", "-pi<phi<pi")),
        "sphere": (
            (theta, phi),
            (R * sp.sin(theta) * c, R * sp.sin(theta) * s, R * sp.cos(theta)),
            ("R>0", "0<theta<pi", "-pi<phi<pi"),
        ),
    }[chart]
    if (claim == "polar" and chart != "polar") or (
        claim.startswith(("round", "inverse")) and chart != "sphere"
    ):
        return Report(Outcome.UNSUPPORTED, "metric", "claim uses unbound chart symbols")
    metric = {
        "identity": sp.eye(2),
        "polar": sp.diag(1, r**2),
        "round": R**2 * sp.diag(1, sp.sin(theta) ** 2),
        "round_without_radius": sp.diag(1, sp.sin(theta) ** 2),
        "inverse_round": sp.diag(1, 1 / sp.sin(theta) ** 2) / R**2,
    }[claim]
    j = sp.Matrix(embedding).jacobian(coords)
    difference = (j.T * j - metric).applyfunc(sp.trigsimp)
    assumptions += ("Cartesian ambient metric", "covariant slots")
    if difference == sp.zeros(2):
        return Report(
            Outcome.VERIFIED,
            "metric",
            "pullback agrees identically",
            "identity",
            evidence=(Evidence("symbolic pullback", "J^T J minus claim is zero"),),
            assumptions=assumptions,
        )
    witness = difference.subs({r: 2, theta: sp.pi / 2, phi: 0, R: 2})
    if witness == sp.zeros(2):
        return Report(
            Outcome.INCONCLUSIVE, "metric", "identity unresolved", assumptions=assumptions
        )
    point = "r=2, phi=0" if chart == "polar" else "theta=pi/2, phi=0, R=2"
    return Report(
        Outcome.CONTRADICTED,
        "metric",
        "not an identity on this chart",
        evidence=(Evidence("counterexample", f"At {point}, J^T J minus claim = {witness}"),),
        assumptions=assumptions,
    )
