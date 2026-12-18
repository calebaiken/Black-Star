"""Strict local NEXUS v2 adapter. Checkpoint paths come only from the local caller."""

import hashlib
from pathlib import Path

from .generalization import service
from .generalization.train import restore as restore_transfer
from .language import evaluate, predict, restore
from .nexus import simulate
from .schemas import VERSION, ContractError, validate
from .sentinel_v3 import check, convert
from .sentinel_v3.isolation import isolated
from .sentinel_v3.types import Refusal
from .training import load

CAPABILITIES = {
    "verify": (
        "SENTINEL",
        "deterministic_symbolic",
        "Bounded exact claims and sampled physical diagnostics",
    ),
    "convert": (
        "SENTINEL",
        "deterministic_symbolic",
        "Exact SI scales and absolute temperatures",
    ),
    "simulate": (
        "COSMOS",
        "classical_numerical",
        "Dimensionless analytic and extrapolated-midpoint references",
    ),
    "predict": (
        "LOGOS",
        "trained_neural",
        "Greedy mathematical completion, no correctness guarantee",
    ),
    "verified_derivative": (
        "LOGOS + SENTINEL",
        "experimental_research",
        "Check generated, learned arithmetic and exact arithmetic candidates in order",
    ),
    "inspect": ("LOGOS", "trained_neural", "Local training provenance and fingerprint"),
    "evaluate": (
        "LOGOS",
        "experimental_research",
        "Score the supplied decoder on its frozen transfer dataset",
    ),
    "genesis": (
        "LOGOS",
        "untrained_architecture",
        "Forward-tested large preset, no bundled training",
    ),
    "proto": (
        "LOGOS",
        "untrained_architecture",
        "Forward-tested large preset, no bundled training",
    ),
    "capabilities": ("NEXUS", "deterministic_symbolic", "Local capability discovery"),
}
TRAINED = {"predict", "inspect", "evaluate"}


def checkpoint_metadata(path):
    """Read a trusted local training artifact, never a path supplied by a request."""
    path = Path(path)
    state = load(path)
    try:
        record = state.get("log", state)
        meta = record["meta"]
        task = meta["task"]
        spec = service.specification(task)
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        return validate(
            "checkpoint_metadata",
            {
                "sha256": digest.hexdigest(),
                "step": record["step"],
                "parameters": meta["parameters"],
                **spec,
                "dataset_sha256": task["sha256"],
                "seed": meta["settings"]["seed"],
                "tokenizer": task["tokenizer"],
                "torch": meta["torch"],
            },
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise ContractError("expected a Black Star training checkpoint") from exc


class LocalProvider:
    """Construct with an optional, trusted checkpoint. All dispatch is allowlisted."""

    def __init__(self, checkpoint=None, isolate=True, *, arithmetic_checkpoint=None):
        self.path = Path(checkpoint) if checkpoint is not None else None
        self.isolate = isolate
        self.transfer = False
        self.model = self.metadata = None
        self.arithmetic = self.arithmetic_metadata = None
        if self.path:
            self.metadata = checkpoint_metadata(self.path)
            self.transfer = "dataset_version" in self.metadata
            if self.transfer and self.metadata["method"] in service.METHODS:
                raise ContractError("expected a text decoder as the primary checkpoint")
            self.model = self._restore(self.path, self.metadata, self.transfer)
        if arithmetic_checkpoint is not None:
            aux = checkpoint_metadata(arithmetic_checkpoint)
            if (
                not self.transfer
                or self.metadata["method"] != "D_extract"
                or aux["method"] != "nmu"
                or any(
                    self.metadata[key] != aux.get(key)
                    for key in (
                        "dataset_version",
                        "config_sha256",
                        "dataset_sha256",
                        "seed",
                        "tokenizer",
                    )
                )
            ):
                raise ContractError("expected paired D_extract and nmu checkpoints")
            self.arithmetic_metadata = aux
            self.arithmetic = self._restore(arithmetic_checkpoint, aux, True)

    @staticmethod
    def _restore(path, metadata, transfer):
        try:
            model, _ = (restore_transfer if transfer else restore)(Path(path))
        except (KeyError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
            raise ContractError("incompatible checkpoint") from exc
        if sum(p.numel() for p in model.parameters()) != metadata["parameters"]:
            raise ContractError("parameter count does not match the checkpoint")
        return model

    def _verify(self, claim):
        data = isolated(claim) if self.isolate else check(claim).to_dict()
        return validate("verification_report", data)

    def capabilities(self):
        result = {}
        for op, (subsystem, category, description) in CAPABILITIES.items():
            available = category != "untrained_architecture" and (
                op not in TRAINED or self.model is not None
            )
            if op == "verified_derivative":
                available = self.arithmetic is not None
            if op == "evaluate" and self.transfer:
                description = "Score the decoder on public training and validation rows only"
            result[op] = validate(
                "capability",
                {
                    "operation": op,
                    "subsystem": subsystem,
                    "kind": category,
                    "available": available,
                    "description": description,
                },
            )
        return result

    def request(self, request):
        if not isinstance(request, dict) or request.get("version") != VERSION:
            raise ContractError(f"expected {VERSION}")
        message = validate("request", request)
        op = message["operation"]
        args = message["inputs"]
        caps = self.capabilities()
        if not caps[op]["available"]:
            raise ContractError("operation requires a compatible local checkpoint")
        if op == "verify":
            payload = self._verify(args)
            if args["check"] in {"probability", "balance", "convergence", "residual"}:
                caps[op].update(
                    kind="classical_numerical",
                    description="Sampled physical diagnostic under declared assumptions",
                )
        elif op == "convert":
            try:
                value = convert(**args)
            except (Refusal, ValueError) as exc:
                raise ContractError("invalid units or magnitude") from exc
            payload = validate(
                "physical_quantity", {"magnitude": str(value), "unit": args["target"]}
            )
        elif op == "simulate":
            if type(args.get("steps", 1)) is not int:
                raise ContractError("expected an integer number of steps")
            result = simulate(**args)
            payload = {
                "system": result["system"],
                "states": [
                    {"time": s["time"], "coordinates": s["coordinates"]}
                    for s in result["states"]
                ],
                "units": result["units"],
                "solver": "Richardson midpoint"
                if result["system"] in ("double", "duffing", "pendulum")
                else "closed form",
            }
        elif op == "predict":
            derive = not self.transfer and self.metadata["method"] in ("derivation", "combined")
            try:
                text = predict(
                    self.model,
                    [args["prompt"]],
                    limit=service.LIMIT if self.transfer else 25,
                    derive=derive,
                )[0]
            except ValueError as exc:
                raise ContractError("prompt exceeds the supplied decoder context") from exc
            payload = validate(
                "prediction", {"text": text, "checkpoint": self.metadata, "uncertainty": None}
            )
        elif op == "verified_derivative":
            payload = {
                **service.verified_derivative(
                    self.model, self.arithmetic, self._verify, **args
                ),
                "checkpoint": self.metadata,
                "arithmetic_checkpoint": self.arithmetic_metadata,
                "uncertainty": None,
            }
        elif op == "inspect":
            payload = self.metadata
        elif op == "evaluate":
            if checkpoint_metadata(self.path) != self.metadata:
                raise ContractError("checkpoint changed after registration")
            scores = (
                service.evaluate_development(self.model)
                if self.transfer
                else evaluate(self.path)
            )
            payload = {"checkpoint": self.metadata, "scores": scores}
        elif op == "capabilities":
            payload = caps
        else:
            raise ContractError("unsupported operation")
        return validate(
            "response",
            {"version": VERSION, "operation": op, "provenance": caps[op], "payload": payload},
        )
