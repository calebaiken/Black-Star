"""Convert an emitted grammar word and a validated local system into an isolated verifier request."""

import argparse
from pathlib import Path

from blackstar.conjecture.ir import Candidate
from blackstar.conjecture.panels import program_terms
from blackstar.discovery.data import validate
from blackstar.geometry.records import publish, read


def polynomial(terms):
    pieces = []
    for i, j, c in terms:
        factors = [v if n == 1 else f"{v}**{n}" for v, n in zip("xy", (i, j)) if n]
        if abs(c) != 1 or not factors:
            factors.insert(0, str(abs(c)))
        sign = "-" if c < 0 else "+" if pieces else ""
        pieces.append(sign + "*".join(factors))
    return "(" + "".join(pieces) + ")" if pieces else "0"


def divide_speed(component, speed):
    """Divide by x^2+y^2+speed over Z[y][x], retaining a checked zero remainder."""
    from collections import Counter

    residual = Counter({(i, j): v for i, j, v in component})
    quotient = []
    for i in range(max((i for i, j in residual), default=0), 1, -1):
        for (degree, j), v in list(residual.items()):
            if degree == i and v:
                quotient.append((i - 2, j, v))
                residual[i, j] -= v
                residual[i - 2, j + 2] -= v
                residual[i - 2, j] -= speed * v
    if any(residual.values()):
        raise ValueError("declared common speed is not an exact factor")
    return quotient


def request(e, terms):
    c = Candidate(e.domain, tuple(terms))
    if e.domain == "A":
        left = []
        right = []
        for part in e.system:
            for size in part.sizes():
                right.append(f"(1-q**{size})")
                if part.cap is not None:
                    left.append(f"(1-q**{size * (1 + part.cap)})")
        for w in c.terms:
            (left if w > 0 else right).append(f"(1-q**{2 * abs(w)})")
        candidate = "*".join(left) or "1"
        reference = "*".join(right) or "1"
        symbols = {"q": "1"}
    else:
        t = program_terms(c)
        hx = polynomial([(i - 1, j, i * a) for i, j, a in t if i])
        hy = polynomial([(i, j - 1, j * a) for i, j, a in t if j])
        speed = 3 + e.draw % 3
        u, v = (polynomial(divide_speed(p, speed)) for p in (e.system.dx, e.system.dy))
        candidate = f"{hx}*{u}"
        reference = f"-{hy}*{v}"
        symbols = {"x": "1", "y": "1"}
    return {
        "version": "nexus-2",
        "operation": "verify",
        "inputs": {
            "check": "identity",
            "context": {"symbols": symbols},
            "candidate": candidate,
            "reference": reference,
        },
    }


def samples(archive, output):
    from tempfile import TemporaryDirectory

    from blackstar.discovery.config import config
    from blackstar.discovery.external import verify_file

    cases = {e.uid: e for e in validate(read(archive / "dataset.json.gz"))}
    checked = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        for category in ("certificates", "counterexamples"):
            events = read(archive / (category + ".json.gz"))
            for d in "AB":
                event = next(r for r in events if r["domain"] == d)
                claim = request(cases[event["parent"]], event["signed_actions"])
                path = Path(temp) / (category + "-" + d + ".json")
                publish(path, claim)
                verdict = verify_file(path, config(overrides={"symbolic_seconds": 15}))
                checked.append({**event, "request": claim, "verdict": verdict})
    publish(output, checked)
    print([(r["domain"], r["status"], r["verdict"]["outcome"]) for r in checked])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest",
        type=Path,
        help="validated manifest, or profile archive when using --samples",
    )
    parser.add_argument("parent", nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("signed_atom", type=int, nargs="*")
    parser.add_argument(
        "--samples",
        type=Path,
        help="check the first accepted and first refuted receipt per domain",
    )
    args = parser.parse_args()
    if args.samples:
        samples(args.manifest, args.samples)
    else:
        if not args.parent or not args.output or not args.signed_atom:
            parser.error("provide a parent id, output filename and signed atoms")
        cases = validate(read(args.manifest))
        example = next(e for e in cases if e.uid == args.parent)
        publish(args.output, request(example, args.signed_atom))
