"""Independent SENTINEL curvature identities from the second fundamental form."""

from ..sentinel_v3.types import Evidence, Outcome, Report


def verify_curvature(chart: str, claim: str):
    """A closed symbolic library for 2-surfaces. No formula or external callback is parsed."""
    if chart not in ("cartesian", "polar", "sphere") or claim not in (
        "flat",
        "round",
        "negative",
        "unit",
    ):
        return Report(
            Outcome.UNSUPPORTED, "curvature", "unknown metric or Gaussian curvature claim"
        )
    if chart != "sphere" and claim in ("round", "negative"):
        return Report(Outcome.UNSUPPORTED, "curvature", "radius is unbound on this plane")
    import sympy as sp

    u, v = sp.symbols("u v", real=True)
    r = sp.Symbol("R", positive=True)
    c, s = sp.cos(v), sp.sin(v)
    x = {
        "cartesian": sp.Matrix([u, v, 0]),
        "polar": sp.Matrix([u * c, u * s, 0]),
        "sphere": r * sp.Matrix([sp.sin(u) * c, sp.sin(u) * s, sp.cos(u)]),
    }[chart]
    n = x / r if chart == "sphere" else sp.Matrix([0, 0, 1])
    j = x.jacobian([u, v])
    first = (j.T * j).applyfunc(sp.trigsimp)
    second = sp.Matrix([[n.dot(x.diff(i, k)) for k in (u, v)] for i in (u, v)]).applyfunc(
        sp.trigsimp
    )
    value = sp.trigsimp(second.det() / first.det())
    candidate = {"flat": 0, "round": 1 / r**2, "negative": -1 / r**2, "unit": 1}[claim]
    difference = sp.simplify(value - candidate)
    inputs = {
        "cartesian": ("real Euclidean plane",),
        "polar": ("u>0", "-pi<v<pi"),
        "sphere": ("R>0", "0<u<pi", "-pi<v<pi"),
    }[chart]
    proof = Evidence("Gauss equation", f"det(II)/det(I) = {value}")
    if difference == 0:
        return Report(
            Outcome.VERIFIED,
            "curvature",
            "symbolic identity",
            evidence=(proof,),
            assumptions=inputs,
        )
    test = difference.subs({r: 2, u: 1, v: 1})
    if test.is_zero is False:
        return Report(
            Outcome.CONTRADICTED,
            "curvature",
            "failed on a regular point",
            evidence=(
                proof,
                Evidence("counterexample", f"u=v=1, R=2 if defined. Residual {test}"),
            ),
            assumptions=inputs,
        )
    return Report(Outcome.INCONCLUSIVE, "curvature", "identity unresolved", assumptions=inputs)
