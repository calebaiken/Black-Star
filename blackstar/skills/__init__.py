"""Compositional skills over the guard-aware MIR.

The package separates four concerns:

* ``rules``   — deterministic mathematical executors (supplied primitives) and
  a thin interpreter for consolidated rule compositions (macros);
* ``verify``  — an independent replay verifier that never trusts engine flags;
* ``macro``   — trace mining, abstraction and validation of reusable skills;
* ``engine``  — search over skill sequences and compact learned selectors.
"""

from .rules import PURE_RULES, RULE_ORDER, Action, apply_macro, apply_rule, raws
from .verify import Verification, verify_primitive, verify_trace

__all__ = [
    "PURE_RULES",
    "RULE_ORDER",
    "Action",
    "Verification",
    "apply_macro",
    "apply_rule",
    "raws",
    "verify_primitive",
    "verify_trace",
]
