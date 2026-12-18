"""Versioned local scientific requests. Only explicitly registered handlers are callable."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .benchmarks import CLASSICAL, reference
from .language import evaluate, predict, restore
from .sentinel import Dimension, parse
from .training import load
from .verification import convert, verify

VERSION = "nexus-1"


@dataclass(frozen=True)
class Assumptions:
    statements: tuple[str, ...]
    domain: str = "real"
    version: str = VERSION


@dataclass(frozen=True)
class Expression:
    source: str
    symbols: dict[str, tuple[int, ...]]
    version: str = VERSION


@dataclass(frozen=True)
class PhysicalQuantity:
    magnitude: str
    unit: str
    version: str = VERSION


@dataclass(frozen=True)
class Uncertainty:
    standard_deviation: PhysicalQuantity
    method: str
    version: str = VERSION


@dataclass(frozen=True)
class Measurement:
    value: PhysicalQuantity
    uncertainty: Uncertainty
    instrument: str
    version: str = VERSION


@dataclass(frozen=True)
class State:
    time: float
    coordinates: list[float]
    version: str = VERSION


@dataclass(frozen=True)
class Simulation:
    system: str
    states: list[State]
    units: str = "dimensionless"
    version: str = VERSION


@dataclass(frozen=True)
class Prediction:
    text: str | None
    model: str
    uncertainty: Uncertainty | None = None
    version: str = VERSION


@dataclass(frozen=True)
class Problem:
    operation: str
    inputs: dict
    version: str = VERSION


@dataclass(frozen=True)
class Result:
    operation: str
    subsystem: str
    payload: dict
    version: str = VERSION


class Registry:
    def __init__(self):
        self.handlers = {}

    def register(self, subsystem, operation, handler):
        if operation in self.handlers:
            raise ValueError("duplicate operation")
        self.handlers[operation] = (subsystem, handler)

    def capabilities(self):
        return {k: v[0] for k, v in self.handlers.items()}

    def request(self, problem):
        if problem.version != VERSION or problem.operation not in self.handlers:
            raise ValueError("unsupported protocol or operation")
        name, handler = self.handlers[problem.operation]
        return Result(problem.operation, name, handler(**problem.inputs))


def simulate(system, amplitude, steps=32):
    if system not in CLASSICAL or not 1 <= steps <= 1024 or not 0.01 <= amplitude <= 2.8:
        raise ValueError("invalid simulation range")
    trajectory = reference(system, torch.tensor([amplitude], dtype=torch.double), steps)[0]
    return asdict(
        Simulation(system, [State(i * 0.1, row.tolist()) for i, row in enumerate(trajectory)])
    )


def registry(checkpoint=None):
    api = Registry()

    def check(candidate, reference, symbols, **kwargs):
        return asdict(
            verify(
                candidate,
                reference,
                {k: Dimension(tuple(v)) for k, v in symbols.items()},
                **kwargs,
            )
        )

    def dimensions(source, symbols):
        parsed = parse(source, {k: Dimension(tuple(v)) for k, v in symbols.items()})
        return {"powers": parsed.dimension.powers}

    def conversion(magnitude, unit, target):
        return asdict(PhysicalQuantity(str(convert(magnitude, unit, target)), target))

    api.register("SENTINEL", "verify", check)
    api.register("SENTINEL", "dimensions", dimensions)
    api.register("SENTINEL", "convert", conversion)
    api.register("COSMOS", "simulate", simulate)
    if checkpoint is not None:
        path = Path(checkpoint)

        def inference(prompt):
            model, meta = restore(path)
            spec = meta["task"]["spec"]
            answer = predict(
                model, [prompt], derive=spec["method"] in ("combined", "derivation")
            )[0]
            return asdict(Prediction(answer, spec["model"]))

        def inspect():
            state = load(path)
            log = state.get("log", state)
            return {"meta": log["meta"], "step": log["step"]}

        api.register("LOGOS", "predict", inference)
        api.register("LOGOS", "evaluate", lambda: evaluate(path))
        api.register("LOGOS", "inspect", inspect)
    return api
