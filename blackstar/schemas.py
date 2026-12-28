"""NEXUS v2. JSON Schema 2020-12 definitions and strict local validation."""

import json

from jsonschema import Draft202012Validator

from .benchmarks import CLASSICAL
from .sentinel_v3 import VERSION as REPORT_VERSION
from .sentinel_v3 import Outcome

VERSION = "nexus-2"
TEXT = {"type": "string", "maxLength": 256, "minLength": 1}
NUMBER = {"type": "number"}
NONNEG = {"type": "integer", "minimum": 0}
SHA = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
TOKEN = {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_]{0,23}$"}
EMPTY = {"type": "object", "maxProperties": 0}


def seq(item, n=64, minimum=0):
    return {"type": "array", "items": item, "maxItems": n, "minItems": minimum}


def record(required, optional=None):
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": required | (optional or {}),
        "required": list(required),
    }


def choice(*values):
    return {"enum": list(values)}


def ref(name):
    return {"$ref": f"#/$defs/{name}"}


def either(*variants):
    return {"anyOf": list(variants)}


def named_values(definition):
    return {
        "type": "object",
        "maxProperties": 12,
        "propertyNames": TOKEN,
        "additionalProperties": definition,
    }


def kind(value):
    return {"const": value}


def claim(check, required, optional=None):
    return record(
        {"check": kind(check), **required}, {"context": ref("context"), **(optional or {})}
    )


TEXTS = seq(TEXT, 32)
FLOATS = seq(NUMBER, 4096, 1)
SAMPLES = either(FLOATS, seq(FLOATS, 1024, 1))
NUMERIC = {
    "tolerance": {"type": "number", "minimum": 0},
    "precision": choice("float32", "float64"),
}
SCALING = {**NUMERIC, "scale": {"type": "number", "exclusiveMinimum": 0}}
AXES = seq(TOKEN, 4)
CTX = record(
    {},
    {
        "symbols": named_values(
            either(TEXT, seq({"type": "integer", "minimum": -32, "maximum": 32}, 7, 7))
        ),
        "domain": choice("real", "complex", "integer"),
        "branch": kind("principal"),
        "dependencies": named_values(seq(TOKEN, 12)),
        "nonzero": seq(TEXT, 12),
        **{
            s: seq(TOKEN, 12)
            for s in ("positive", "negative", "nonnegative", "nonpositive", "integers")
        },
    },
)
STEP_REQUIRED = {"previous": TEXT, "result": TEXT, "transformation": TEXT}
STEP_OPTIONS = {
    "variable": TOKEN,
    "justification": {"type": "string", "maxLength": 512},
    "operand": TEXT,
    "claim": choice("equivalent", "implies", "implied_by"),
    "substitutions": named_values(TEXT),
}
DERIVATION = {
    "problem": {"type": "string", "minLength": 1, "maxLength": 1024},
    "expression": TEXT,
    "steps": seq(ref("step"), 32, 1),
}
PAIR = {"candidate": TEXT, "reference": TEXT}
VARIABLE = {"variable": TOKEN}
AT = {"kind": choice("initial", "boundary"), "value": TEXT}
ODE = claim(
    "ode",
    {"coefficients": seq(TEXT, 5, 2), "forcing": TEXT, "candidate": TEXT},
    {**VARIABLE, "conditions": seq(record({**AT, "at": TEXT, "order": NONNEG}), 12)},
)
PDE = claim(
    "pde",
    {
        "candidate": TEXT,
        "forcing": TEXT,
        "terms": seq(record({"axes": AXES, "coefficient": TEXT}), 12, 1),
    },
    {"conditions": seq(record({**AT, "axes": AXES, "at": named_values(TEXT)}), 12)},
)
MAGNITUDE = either(TEXT, {"type": "integer"})
QUANTITY = record({"magnitude": TEXT, "unit": TEXT})
CONVERSION = {"value": MAGNITUDE, "source": TEXT, "target": TEXT}
CLAIMS = [
    claim("identity", PAIR),
    claim("step", STEP_REQUIRED, STEP_OPTIONS),
    claim("derivation", DERIVATION),
    claim("solution_set", {"reference": TEXT, "solutions": seq(TEXT, 16)}, VARIABLE),
    claim("derivative", PAIR, VARIABLE),
    claim("primitive", PAIR, VARIABLE),
    claim("general_integral", PAIR, {**VARIABLE, "constant": TOKEN}),
    claim("definite_integral", PAIR | {"bounds": seq(TEXT, 2, 2)}, VARIABLE),
    claim("limit", PAIR | {"at": TEXT}, VARIABLE),
    claim("symmetry", {"candidate": TEXT}, {**VARIABLE, "parity": choice("even", "odd")}),
    claim("conversion", CONVERSION | {"candidate": MAGNITUDE}),
    claim(
        "natural",
        {"source": TEXT, "candidate": {"type": "integer"}, "convention": kind("hbar=c=1")},
    ),
    claim(
        "balance",
        {"law": choice("momentum", "energy", "angular_momentum"), "values": SAMPLES},
        {**SCALING, "environment": TEXT, "exchanges": SAMPLES},
    ),
    claim("probability", {"density": SAMPLES, "spacing": NUMBER}, NUMERIC),
    claim(
        "convergence",
        {"estimates": SAMPLES},
        {"min_order": NUMBER, "ratio": NUMBER, "precision": NUMERIC["precision"]},
    ),
    claim("residual", {"values": SAMPLES}, SCALING),
    ref("differential_equation"),
]

DEFINITIONS = {
    "context": CTX,
    "step": record(STEP_REQUIRED, STEP_OPTIONS),
    "mathematical_derivation": claim("derivation", DERIVATION),
    "mathematical_problem": {"oneOf": CLAIMS},
    "physical_quantity": QUANTITY,
    "differential_equation": {"oneOf": [ODE, PDE]},
    "simulation_request": record(
        {
            "system": choice(*CLASSICAL),
            "amplitude": {"type": "number", "minimum": 0.01, "maximum": 2.8},
        },
        {"steps": {"type": "integer", "minimum": 1, "maximum": 1024}},
    ),
    "experimental_measurement": record(
        {
            "value": ref("physical_quantity"),
            "instrument": TEXT,
            "uncertainty": ref("uncertainty"),
        }
    ),
    "uncertainty": record({"method": TEXT, "standard_deviation": ref("physical_quantity")}),
    "scientific_evidence": record(
        {
            "method": TEXT,
            "detail": {"type": "string"},
            "measurements": {"type": "object", "additionalProperties": NUMBER},
        }
    ),
    "verification_report": record(
        {
            "version": kind(REPORT_VERSION),
            "check": TEXT,
            "outcome": choice(*(o.value for o in Outcome)),
            "detail": {"type": "string"},
            "relation": {"type": "string"},
            "assumptions": seq({"type": "string"}, 128),
            "obligations": seq({"type": "string"}, 512),
            "evidence": seq(ref("scientific_evidence"), 64),
            "error": either(NUMBER, {"type": "null"}),
            "missing": TEXTS,
            "extraneous": TEXTS,
            "derivation": either(
                {"type": "null"},
                record(
                    {
                        "problem": {"type": "string"},
                        "expression": TEXT,
                        "context": ref("context"),
                        "steps": seq(
                            record(
                                STEP_REQUIRED | {"report": ref("verification_report")},
                                STEP_OPTIONS | {"operand": either(TEXT, {"type": "null"})},
                            ),
                            32,
                            1,
                        ),
                    }
                ),
            ),
        }
    ),
    "checkpoint_metadata": record(
        {
            "sha256": SHA,
            "model": TEXT,
            "step": {"type": "integer", "minimum": 1},
            "method": TEXT,
            "parameters": {"type": "integer", "minimum": 1},
            "dataset_sha256": SHA,
            "seed": {"type": "integer"},
            "tokenizer": TEXT,
            "torch": TEXT,
        },
        {"dataset_version": TEXT, "config_sha256": SHA},
    ),
    "prediction": record(
        {
            "text": either({"type": "string"}, {"type": "null"}),
            "checkpoint": ref("checkpoint_metadata"),
            "uncertainty": either(ref("uncertainty"), {"type": "null"}),
        }
    ),
    "capability": record(
        {
            "operation": TEXT,
            "subsystem": TEXT,
            "kind": choice(
                "deterministic_symbolic",
                "classical_numerical",
                "trained_neural",
                "untrained_architecture",
                "experimental_research",
            ),
            "available": {"type": "boolean"},
            "description": TEXT,
        }
    ),
}

OPERATIONS = {
    "verify": ref("mathematical_problem"),
    "simulate": ref("simulation_request"),
    "convert": record(CONVERSION),
    "predict": record({"prompt": TEXT}),
    "verified_derivative": record(
        {
            "prompt": {**TEXT, "pattern": "^diff .+"},
            "domain": choice("real", "nonzero", "positive"),
        }
    ),
    "inspect": EMPTY,
    "evaluate": EMPTY,
    "capabilities": EMPTY,
}
DEFINITIONS["request"] = {
    "oneOf": [
        record({"version": kind(VERSION), "operation": kind(op), "inputs": inputs})
        for op, inputs in OPERATIONS.items()
    ]
}
DEFINITIONS["simulation"] = record(
    {
        "system": choice(*CLASSICAL),
        "states": seq(record({"time": NUMBER, "coordinates": seq(NUMBER, 4, 2)}), 1025, 2),
        "solver": choice("Richardson midpoint", "closed form"),
        "units": kind("dimensionless"),
    }
)
SCORE = record({k: NONNEG for k in ("count", "exact", "verified", "invalid")})
NULL = {"type": "null"}
ATTEMPT = record(
    {
        "route": choice("D", "G_nmu", "E"),
        "candidate": either({"type": "string"}, NULL),
        "report": either(ref("verification_report"), NULL),
    }
)
PROVENANCE = {
    "checkpoint": ref("checkpoint_metadata"),
    "arithmetic_checkpoint": ref("checkpoint_metadata"),
    "uncertainty": NULL,
}
DEFINITIONS["verified_derivative"] = either(
    record(
        {
            **PROVENANCE,
            "text": TEXT,
            "route": choice("D", "G_nmu", "E"),
            "attempts": seq(ATTEMPT, 3, 1),
        }
    ),
    record(
        {
            **PROVENANCE,
            "text": NULL,
            "route": kind("abstain"),
            "reason": choice("unsupported_query", "no_verified_candidate"),
            "attempts": seq(ATTEMPT, 3),
        }
    ),
)
OUTPUTS = {
    "verify": ref("verification_report"),
    "simulate": ref("simulation"),
    "convert": ref("physical_quantity"),
    "predict": ref("prediction"),
    "verified_derivative": ref("verified_derivative"),
    "inspect": ref("checkpoint_metadata"),
    "evaluate": record(
        {"checkpoint": ref("checkpoint_metadata"), "scores": named_values(SCORE)}
    ),
    "capabilities": named_values(ref("capability")),
}
DEFINITIONS["response"] = {
    "oneOf": [
        record(
            {
                "version": kind(VERSION),
                "operation": kind(op),
                "provenance": {
                    "allOf": [
                        ref("capability"),
                        {"properties": {"operation": kind(op), "available": kind(True)}},
                    ]
                },
                "payload": payload,
            }
        )
        for op, payload in OUTPUTS.items()
    ]
}


class ContractError(ValueError):
    """Malformed or unavailable local request."""


def schema(name="request"):
    if name not in DEFINITIONS:
        raise ContractError("unknown schema")
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"urn:blackstar:{VERSION}:{name}",
        "$defs": DEFINITIONS,
        **ref(name),
    }


def validate(name, data):
    """Round trip plain data to normalize tuples. No remote schema resolution."""
    try:
        encoded = json.dumps(data, allow_nan=False)
        if len(encoded) > (65536 if name == "request" else 1024 * 1024):
            raise ContractError("payload too large")
        normalized = json.loads(encoded)
        error = next(Draft202012Validator(schema(name)).iter_errors(normalized), None)
    except (TypeError, ValueError, RecursionError, OverflowError) as exc:
        raise ContractError("expected bounded finite JSON data") from exc
    if error:
        raise ContractError(f"invalid {VERSION} {name} at {error.json_path}")
    return normalized
