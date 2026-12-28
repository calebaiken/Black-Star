"""Public records for SENTINEL v3. Reports contain plain, JSON-serializable evidence."""

from dataclasses import asdict, dataclass, field
from enum import Enum

VERSION = "sentinel-3"


class Outcome(str, Enum):
    VERIFIED = "VERIFIED"
    CONTRADICTED = "CONTRADICTED"
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"
    INCOMPLETE_SOLUTION = "INCOMPLETE_SOLUTION"
    EXTRANEOUS_SOLUTION = "EXTRANEOUS_SOLUTION"
    DOMAIN_VIOLATION = "DOMAIN_VIOLATION"
    DIMENSIONALLY_INCONSISTENT = "DIMENSIONALLY_INCONSISTENT"
    ASSUMPTION_DEPENDENT = "ASSUMPTION_DEPENDENT"
    NUMERICALLY_UNRESOLVED = "NUMERICALLY_UNRESOLVED"
    UNSUPPORTED = "UNSUPPORTED"
    INCONCLUSIVE = "INCONCLUSIVE"


@dataclass(frozen=True)
class Context:
    symbols: dict[str, str | tuple[int, ...]] = field(default_factory=lambda: {"x": "1"})
    domain: str = "real"
    positive: tuple[str, ...] = ()
    negative: tuple[str, ...] = ()
    nonnegative: tuple[str, ...] = ()
    nonpositive: tuple[str, ...] = ()
    nonzero: tuple[str, ...] = ()
    integers: tuple[str, ...] = ()
    dependencies: dict[str, tuple[str, ...]] = field(default_factory=dict)
    branch: str = "principal"


@dataclass(frozen=True)
class Step:
    previous: str
    result: str
    transformation: str
    justification: str = ""
    operand: str | None = None
    substitutions: dict[str, str] = field(default_factory=dict)
    variable: str = "x"
    claim: str = "equivalent"


@dataclass(frozen=True)
class Derivation:
    problem: str
    expression: str
    steps: tuple[Step, ...]
    context: Context = field(default_factory=Context)


@dataclass(frozen=True)
class Evidence:
    method: str
    detail: str
    measurements: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Report:
    outcome: Outcome
    check: str
    detail: str
    relation: str = ""
    evidence: tuple[Evidence, ...] = ()
    obligations: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    extraneous: tuple[str, ...] = ()
    error: float | None = None
    derivation: dict | None = None
    version: str = VERSION

    def to_dict(self):
        return asdict(self)


class Refusal(ValueError):
    """Bounded reasoning stopped without accepting the claim."""

    def __init__(self, reason, outcome=Outcome.UNSUPPORTED, obligations=()):
        super().__init__(reason)
        self.outcome = outcome
        self.obligations = tuple(obligations)


def require(condition, message):
    if not condition:
        raise Refusal(message)
