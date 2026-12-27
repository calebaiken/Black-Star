"""Exact, bounded benchmark construction. Evaluation records stay on the grader side."""

from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from random import Random

import sympy as sp

from .domains import GRID, Field, Observation, coefficients, partitions
from .ir import BASIS, Candidate, Parts, identifier

VERSION = "conjecture-panel-2"
# A action j represents actual part size 2j. B has a fresh monomial basis.
ATOMS = {
    "A": tuple((2 * i, 0) for i in range(1, 13)),
    "B": ((5, 0), (6, 0), (7, 0), (0, 5), (0, 6), (0, 7), (4, 1), (4, 2), (2, 4), (3, 3)),
}
PANEL_SEED = 65291
SPLITS = ("train", "validation", "S0", "S1", "S2", "S3", "S4", "S5", "S7")
SIZES = {"train": 24, "validation": 4, **{f"S{i}": 4 for i in range(8)}}


def pack(poly):
    return tuple((i, j, c) for (i, j), c in sorted(poly.items()) if c)


def euler(parts):
    """Unique finite Euler exponents. The least differing index changes that coefficient."""
    values = Counter()
    for part in parts:
        for n in part.sizes():
            values[n, 0] += 1
            if part.cap is not None:
                values[n * (part.cap + 1), 0] -= 1
    return pack(values)


def affine_key(terms):
    """Quotient exact polynomials by additive constants and nonzero rational scale."""
    combined = Counter()
    for i, j, a in terms:
        if i or j:
            combined[i, j] += Fraction(a)
    terms = pack(combined)
    if not terms:
        return ()
    return tuple((i, j, str(a / terms[0][2])) for i, j, a in terms)


def orbit(domain, terms):
    if domain == "A":
        return identifier([domain, terms])
    return identifier(
        [domain, min(affine_key(terms), affine_key((j, i, a) for i, j, a in terms))]
    )


def expression_key(expr, variables):
    """Trusted polynomial objects, rational coefficients, any declared variable names."""
    if len(variables) != 2:
        raise ValueError("expected a planar polynomial")
    p = sp.Poly(expr, *variables, domain=sp.QQ)
    return orbit("B", [(i, j, a) for (i, j), a in p.terms()])


def field_key(field):
    def vector(components, swap):
        cells = sorted(
            (k, j if swap else i, i if swap else j, c)
            for k, p in enumerate(components)
            for i, j, c in p
            if c
        )
        return [(k, i, j, str(Fraction(c, cells[0][3]))) for k, i, j, c in cells]

    return identifier(
        min(vector([field.dx, field.dy], False), vector([field.dy, field.dx], True))
    )


def polynomial_field(terms, speed):
    dx, dy = Counter(), Counter()
    for i, j, a in terms:
        for k, l, s in ((0, 0, speed), (2, 0, 1), (0, 2, 1)):
            if j:
                dx[i + k, j + l - 1] += a * j * s
            if i:
                dy[i + k - 1, j + l] -= a * i * s
    return Field(pack(dx), pack(dy))


def program_terms(candidate):
    return pack(
        {ATOMS[candidate.domain][abs(t) - 1]: 1 if t > 0 else -1 for t in candidate.terms}
    )


def reachable(domain, terms, max_terms=3):
    """Construct a witness or certify exclusion in the finite signed-atom grammar."""
    if terms is None:
        return "unknown", None
    if domain == "B":
        terms = tuple(t for t in terms if t[:2] != (0, 0) and t[2])
    if not 1 <= len(terms) <= max_terms or any(
        (i, j) not in ATOMS[domain] for i, j, _ in terms
    ):
        return "unreachable", None
    by_atom = sorted((ATOMS[domain].index((i, j)) + 1, a) for i, j, a in terms)
    scale = by_atom[0][1] if domain == "B" else 1
    if (
        not scale
        or any(abs(a) != abs(scale) for _, a in by_atom)
        or (domain == "A" and by_atom[0][1] < 0)
    ):
        return "unreachable", None
    return "reachable", Candidate(domain, tuple(k if a * scale > 0 else -k for k, a in by_atom))


@dataclass(frozen=True)
class Example:
    domain: str
    split: str
    family: str
    template: str
    seed: int
    draw: int
    ancestry: tuple
    system: tuple | Field
    target: tuple
    observation: Observation
    decoy: tuple = ()

    @property
    def uid(self):
        return identifier([VERSION, self.domain, self.seed, self.split, self.draw])

    def record(self, history):
        target_key = orbit(self.domain, self.target)
        reach, witness = reachable(self.domain, self.target)
        novelty = (
            "N0"
            if self.split == "train" or target_key in history
            else "N1"
            if self.split in ("S0", "S1", "validation")
            else "N2"
        )
        return {
            "id": self.uid,
            "generator": VERSION,
            "seed": self.seed,
            "draw": self.draw,
            "domain": self.domain,
            "family": self.family,
            "template": self.template,
            "split": self.split,
            "novelty": novelty,
            "synthetic_planted": True,
            "external_review": "unreviewed",
            "structure_id": identifier(
                [
                    self.domain,
                    min(
                        sorted((i, j) for i, j, _ in self.target),
                        sorted((j, i) for i, j, _ in self.target),
                    )
                    if self.domain == "B"
                    else sorted((i, 1 if a > 0 else -1) for i, j, a in self.target),
                ]
            ),
            "target_id": target_key,
            "construction": {
                "recipe": self.template,
                "parents": self.ancestry,
                "operations": [
                    "restrict parts",
                    "apply caps",
                    "combine colors",
                    "extract coefficients",
                ]
                if self.domain == "A"
                else [
                    "plant polynomial",
                    "take Hamiltonian gradient",
                    "multiply by positive speed",
                    "sample fixed grid",
                ],
            },
            "ancestry": self.ancestry,
            "system_id": orbit("A", euler(self.system))
            if self.domain == "A"
            else field_key(self.system),
            "complexity": {
                "terms": len(self.target),
                "max_degree": max(i + j for i, j, _ in self.target),
            },
            "observability": {
                "channels": ["coefficient"] if self.domain == "A" else ["x", "y", "dx", "dy"],
                "rows": len(self.observation.rows),
                "exact": True,
                "finite_differences": False,
            },
            "observation": asdict(self.observation),
            "target": self.target,
            "decoy": self.decoy,
            "system": [asdict(p) for p in self.system]
            if self.domain == "A"
            else asdict(self.system),
            "reachability": reach,
            "witness": witness.terms if witness else None,
        }


def historical_targets():
    keys = set()
    for domain in ATOMS:
        for rows in partitions(domain).values():
            for r in rows:
                terms = (
                    euler(r.system)
                    if domain == "A"
                    else pack({BASIS[abs(i) - 1]: 1 if i > 0 else -1 for i in r.truth.terms})
                )
                keys.add(orbit(domain, terms))
    return keys


def construct(domain, split, seed, draw):
    rng = Random(identifier([VERSION, domain, split, seed, draw]))
    decoy = ()
    if domain == "A":
        # Draw slots alternate families. A held parameter is the free part of size 24.
        a, b, c, d = rng.sample(range(1, 12), 4)

        def free(k):
            return Parts(2 * k, 2 * k)

        factor = rng.choice((2, 3, 4))
        capped = rng.randint(1, 12 // factor)
        cap = Parts(2 * capped, 2 * capped, cap=factor - 1)
        if split in ("train", "S0", "validation") and draw % 2 == 0:
            family, template, system = "bounded", "single_cap", (cap,)
        elif split in ("train", "S0", "S1", "validation"):
            family, template, system = (
                "free",
                "pair",
                (free(a), free(12 if split == "S1" else b)),
            )
        elif split == "S2":
            family, template, system = "free", "triple", (free(a), free(b), free(c))
        elif split == "S3":
            family, template, system = (
                "double_bounded",
                "two_caps",
                (cap, Parts(2 * a, 2 * a, cap=1)),
            )
        elif split in ("S4", "S6"):
            family, template, system = "composition", "free_plus_cap", (free(a), cap)
        elif split == "S5":
            family, template, system = "free", "four_colors", tuple(map(free, (a, b, c, d)))
        else:
            family, template = "delayed_cap", "finite_tail"
            system = (Parts(2 * a, 2 * a, cap=24), free(b))
            decoy = euler((free(a), free(b)))
        target = euler(system)
        obs = Observation("A", tuple((v,) for v in coefficients(system, 24).values))
    else:
        pure = rng.randrange(3)
        other = rng.randrange(3, 6)
        mixed = rng.randrange(6, 10)
        speed = 7 if split == "S1" else rng.choice((1, 2))
        if split in ("train", "S0", "S1", "validation"):
            family, template, atoms = (
                ("separable", "two_axes", [pure, other])
                if draw % 2
                else ("interaction", "one_mixed", [rng.choice((pure, other)), mixed])
            )
        elif split == "S2":
            family, template, atoms = (
                "separable",
                "repeated_axis",
                [pure, (pure + 1) % 3, other],
            )
        elif split == "S3":
            family, template, atoms = "mixed_only", "two_mixed", rng.sample(range(6, 10), 2)
        elif split in ("S4", "S6"):
            family, template, atoms = "composition", "two_axes_mixed", [pure, other, mixed]
        elif split == "S5":
            family, template, atoms = (
                "higher_order",
                "four_terms",
                [pure, (pure + 1) % 3, other, mixed],
            )
        else:
            family, template, atoms = "grid_alias", "vanishing_gradient", [pure, other, mixed]
        base = {ATOMS["B"][k]: rng.choice((1, -1)) for k in atoms}
        if split == "S7":
            decoy = pack(base)
            # Add [(x²-1)(x²-4)]². Its gradient vanishes at every observed abscissa.
            for i, a in ((8, 1), (6, -10), (4, 33), (2, -40), (0, 16)):
                base[i, 0] = base.get((i, 0), 0) + a
        target = pack(base)
        system = polynomial_field(target, speed)
        obs = Observation("B", tuple((x, y, *system.at(x, y)) for x, y in GRID))
    parents = tuple(sorted({orbit(domain, t) for t in (target, decoy) if t}))
    return Example(
        domain, split, family, template, seed, draw, parents, system, target, obs, decoy
    )


def audit(examples):
    """Recompute semantic keys; fail closed on shared roots, targets, systems or measurements."""
    claims = {}
    ids = set()
    for e in examples:
        if e.uid in ids:
            raise ValueError("duplicate example id")
        ids.add(e.uid)
        actual = euler(e.system) if e.domain == "A" else e.target
        if orbit(e.domain, actual) != orbit(e.domain, e.target):
            raise ValueError("partition target disagrees with restriction")
        keys = [("root", v) for v in (*e.ancestry, orbit(e.domain, e.target))]
        if e.decoy:
            keys.append(("root", orbit(e.domain, e.decoy)))
        keys.append(("system", orbit("A", actual) if e.domain == "A" else field_key(e.system)))
        keys.append(("observation", identifier(asdict(e.observation))))
        for key in keys:
            if key in claims and claims[key] != e.split:
                raise ValueError(f"cross-partition {key[0]} in {claims[key]} and {e.split}")
            claims[key] = e.split
    return len(ids)


def panel(splits=SPLITS, seed=PANEL_SEED, previous=()):
    rows = list(previous)
    used = {v for e in rows for v in e.ancestry}
    observations = {identifier(asdict(e.observation)) for e in rows}
    added = []
    for split in splits:
        for domain in ATOMS:
            count = 0
            for draw in range(5000):
                e = construct(domain, split, seed, draw)
                obs = identifier(asdict(e.observation))
                if used.intersection(e.ancestry) or obs in observations:
                    continue
                if split in ("S4", "S6") and len(e.target) != 3:
                    continue  # Definition of the composition stratum, before inference.
                added.append(e)
                used.update(e.ancestry)
                observations.add(obs)
                count += 1
                if count == SIZES[split]:
                    break
            if count != SIZES[split]:
                raise ValueError(f"insufficient distinct parents for {domain}/{split}")
    audit([*rows, *added])
    return added


def restore(row):
    domain = row["domain"]
    system = (
        tuple(Parts(**{**p, "residues": tuple(p["residues"])}) for p in row["system"])
        if domain == "A"
        else Field(*(tuple(map(tuple, row["system"][k])) for k in ("dx", "dy")))
    )
    return Example(
        domain,
        row["split"],
        row["family"],
        row["template"],
        row["seed"],
        row["draw"],
        tuple(row["ancestry"]),
        system,
        tuple(map(tuple, row["target"])),
        Observation(domain, tuple(map(tuple, row["observation"]["rows"]))),
        tuple(map(tuple, row["decoy"])),
    )
