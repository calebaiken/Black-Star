"""Stream exact, locally generated records. Only trusted constructors build SymPy trees."""

import hashlib
from dataclasses import dataclass

import sympy as s

VERSION = "academy-2.0"
x, y = s.symbols("x y", real=True)


@dataclass(frozen=True)
class Record:
    id: str
    family: str
    difficulty: int
    prompt: str
    representation: str
    assumptions: tuple[str, ...]
    domain: str
    steps: tuple[str, ...]
    answer: str
    laws: tuple[str, ...]
    verification: str
    split: str
    distractor: str
    version: str = VERSION
    provenance: str = "blackstar.academy_v2 / exact procedural construction"


def text(expr):
    return str(expr).replace(" ", "")


def record(
    family,
    prompt,
    expr,
    proposed,
    reference,
    *,
    level=1,
    split="train",
    domain="real",
    assumptions=(),
    laws=(),
    steps=(),
):
    """Check scalar or ordered tuple coordinates separately. Never parse supplied text."""
    values = proposed if isinstance(proposed, tuple) else (proposed,)
    refs = reference if isinstance(reference, tuple) else (reference,)
    if len(values) != len(refs) or any(s.simplify(a - b) != 0 for a, b in zip(values, refs)):
        raise ValueError(f"label mismatch for {prompt}")
    wrong = values[0] + 1
    if s.simplify(wrong - refs[0]) != 1:
        raise ValueError("invalid distractor")
    negative = (wrong, *values[1:]) if isinstance(proposed, tuple) else wrong
    uid = hashlib.sha256(f"{VERSION}/{family}/{prompt}".encode()).hexdigest()[:20]
    return Record(
        uid,
        family,
        level,
        prompt,
        s.srepr(expr),
        assumptions,
        domain,
        steps or (f"{text(expr)}={text(proposed)}",),
        text(proposed),
        laws,
        "VERIFIED",
        split,
        text(negative),
    )


def stream(size=8):
    """size parameter groups, deliberately distinct from the frozen transfer study."""
    if size < 1:
        raise ValueError("size must be positive")
    for a in range(2, size + 2):
        b = a + 1
        r = s.Rational
        yield record("integer", f"{a}*{b}", s.Mul(a, b, evaluate=False), a * b, sum([a] * b))
        yield record("signed", f"-{b}-{a}", s.Add(-b, -a, evaluate=False), -(a + b), -b - a)
        yield record("rational", f"-{a}/{b}*{b}", -r(a, b) * b, -a, -r(a, b) * b)
        yield record(
            "fractions", f"1/{a}+1/{b}", r(1, a) + r(1, b), r(a + b, a * b), r(1, a) + r(1, b)
        )
        yield record(
            "power", f"{a}**3", s.Pow(a, 3, evaluate=False), a * a * a, s.Integer(a) ** 3
        )
        yield record(
            "root",
            f"sqrt({a * a})",
            s.sqrt(a * a, evaluate=False),
            a,
            s.sqrt(a * a),
            domain="principal root",
        )
        yield record(
            "scientific", f"{a}e-3 as fraction", r(a, 1000), r(a, 1000), a * s.Integer(10) ** -3
        )
        yield record(
            "precedence", f"{a}+{b}*2", s.Add(a, 2 * b, evaluate=False), 3 * a + 2, a + b * 2
        )

        linear = a * x + b - a * b
        roots = (x - a) * (x - b)
        system = (x + y - a - b, x - y + 1)
        for name, prompt, expr, ans, ref in [
            (
                "linear",
                f"solve {a}*x+{b}={a * b}",
                linear,
                r(a * b - b, a),
                s.solve(linear, x)[0],
            ),
            (
                "quadratic",
                f"roots ascending {text(roots.expand())}",
                roots,
                (a, b),
                tuple(sorted(s.solve(roots, x))),
            ),
            (
                "system",
                f"solve x+y={a + b},x-y=-1",
                system,
                (a, b),
                tuple(next(iter(s.linsolve(system, (x, y))))),
            ),
            (
                "rearrange",
                f"solve F={a}*m for m",
                s.Symbol("F") - a * s.Symbol("m"),
                s.Symbol("F") / a,
                s.solve(s.Symbol("F") - a * s.Symbol("m"), s.Symbol("m"))[0],
            ),
        ]:
            yield record(
                name,
                prompt,
                expr,
                ans,
                ref,
                level=2,
                steps=(f"solve({text(expr)})={text(ans)}",),
                laws=("Newton II",) if name == "rearrange" else (),
            )
        yield record(
            "expand",
            f"expand (x+{a})**2",
            (x + a) ** 2,
            x * x + 2 * a * x + a * a,
            ((x + a) ** 2).expand(),
            level=2,
        )
        yield record(
            "factor",
            f"factor x**2-{a * a}",
            x * x - a * a,
            (x - a) * (x + a),
            s.factor(x * x - a * a),
            level=2,
        )
        yield record(
            "simplify",
            f"simplify (x**2-{a * a})/(x-{a})",
            (x * x - a * a) / (x - a),
            x + a,
            s.cancel((x * x - a * a) / (x - a)),
            domain=f"x!={a}",
            level=2,
        )

        for name, f, df, domain in [
            ("polynomial", a * x**3 + b * x, 3 * a * x * x + b, "real"),
            ("product", x * s.sin(a * x), s.sin(a * x) + a * x * s.cos(a * x), "real"),
            ("quotient", x / (x + a), a / (x + a) ** 2, f"x!=-{a}"),
            ("chain", (x * x + a) ** 3, 6 * x * (x * x + a) ** 2, "real"),
            ("trig", s.cos(a * x), -a * s.sin(a * x), "real radians"),
            ("exp", s.exp(a * x), a * s.exp(a * x), "real"),
            ("log", s.log(x + a), 1 / (x + a), f"x>-{a}"),
            ("partial", x**2 * y + a * x * y, (2 * x + a) * y, "real, y fixed"),
        ]:
            op = s.Derivative(f, x)
            yield record(name, f"d/dx {text(f)}", op, df, op.doit(), domain=domain, level=3)
        for definite in (False, True):
            op = s.Integral(a * x, (x, 0, b) if definite else x)
            ans = r(a, 2) * (b * b if definite else x * x)
            yield record(
                "definite" if definite else "integral",
                f"integrate {a}*x " + (f"0..{b}" if definite else "C=0"),
                op,
                ans,
                op.doit(),
                level=3,
                assumptions=() if definite else ("C=0",),
            )

        mat = s.Matrix([[a, 1], [0, b]])
        vec = s.Matrix([a, b])
        for name, prompt, ans, ref in [
            ("dot", f"dot ({a},{b}) with itself", a * a + b * b, vec.dot(vec)),
            (
                "matrix",
                f"square [[{a},1],[0,{b}]] row-major",
                (a * a, a + b, 0, b * b),
                tuple(mat * mat),
            ),
            ("det", f"det [[{a},1],[0,{b}]]", a * b, mat.det()),
            (
                "matrix_solve",
                f"[[{a},1],[0,{b}]]v=({a + b},{b * b})",
                (1, b),
                tuple(mat.inv() * s.Matrix([a + b, b * b])),
            ),
            (
                "eigen",
                f"eigenvalues [[{a},1],[0,{b}]] ascending",
                (a, b),
                tuple(sorted(mat.eigenvals())),
            ),
        ]:
            yield record(
                name,
                prompt,
                vec if name == "dot" else mat,
                ans,
                ref,
                level=2,
                steps=(f"{prompt}={text(ans)}",),
            )

        for name, prompt, law, ans, ref, assumption in [
            (
                "dimensions",
                f"SI exponents of {a} N",
                "F=ma",
                (1, 1, -2, 0, 0, 0, 0),
                tuple(u + v for u, v in zip((1, 0, 0, 0, 0, 0, 0), (0, 1, -2, 0, 0, 0, 0))),
                "kg,m,s,A,K,mol,cd",
            ),
            ("convert", f"{a} km in m", "1km=1000m", 1000 * a, a * 10**3, "SI"),
            (
                "kinematics",
                f"distance from rest a={a} t={b}",
                "s=at**2/2",
                r(a * b * b, 2),
                s.integrate(a * x, (x, 0, b)),
                "constant acceleration",
            ),
            (
                "newton",
                f"force m={a} a={b}",
                "F=ma",
                a * b,
                s.diff(a * b * x, x),
                "constant mass",
            ),
            (
                "work",
                f"work F={a} distance={b}",
                "W=F*d",
                a * b,
                s.integrate(a, (x, 0, b)),
                "parallel constant force",
            ),
            (
                "energy",
                f"kinetic m={a} v={b}",
                "K=m*v**2/2",
                r(a * b * b, 2),
                s.integrate(a * x, (x, 0, b)),
                "nonrelativistic",
            ),
            (
                "momentum",
                f"momentum m={a} v={b}",
                "p=mv",
                a * b,
                s.diff(a * x * x / 2, x).subs(x, b),
                "nonrelativistic",
            ),
            (
                "harmonic",
                f"omega k={a * a} m=1",
                "omega**2=k/m",
                a,
                s.sqrt(a * a),
                "positive frequency",
            ),
            (
                "gravity",
                f"force magnitude G=1 M={a} m=1 r={b}",
                "F=GMm/r**2",
                r(a, b * b),
                s.diff(-a / x, x).subs(x, b),
                "scaled units, point masses",
            ),
        ]:
            yield record(
                name,
                prompt,
                (law, a, b),
                ans,
                ref,
                level=2,
                laws=(law,),
                assumptions=(assumption, "SI unless scaled"),
                steps=(
                    law,
                    f"{prompt}={text(ans)}",
                ),
            )
