"""Local Black Star experimentation CLI."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from .academy_v2 import stream
from .benchmarks import CLASSICAL, FIELDS, QUANTUM, benchmark, suite
from .language import experiment
from .nexus import Problem, registry


def main():
    if sys.argv[1:2] == ["discovery"]:
        from .discovery.cli import main as discovery

        return discovery(sys.argv[2:])
    parser = argparse.ArgumentParser(prog="python -m blackstar")
    parser.add_argument("--threads", default=1, type=int)
    cmds = parser.add_subparsers(dest="command", required=True)
    cmds.add_parser("discovery", help="bounded mathematical discovery profiles")
    train = cmds.add_parser("train")
    train.add_argument("config", type=Path)
    train.add_argument("directory", type=Path)
    train.add_argument("--resume", action="store_true")
    for name in ("evaluate", "inspect", "predict"):
        cmd = cmds.add_parser(name)
        cmd.add_argument("checkpoint", type=Path)
        if name == "predict":
            cmd.add_argument("prompt")
    bench = cmds.add_parser("benchmark")
    bench.add_argument("system", choices=(*CLASSICAL, *FIELDS, *QUANTUM, "all"))
    bench.add_argument("--steps", default=100, type=int)
    bench.add_argument("--seed", default=7, type=int)
    bench.add_argument("--output", type=Path)
    data = cmds.add_parser("dataset")
    data.add_argument("--size", default=8, type=int)
    req = cmds.add_parser("request")
    req.add_argument("file", type=Path)
    req.add_argument("--checkpoint", type=Path)
    req.add_argument("--arithmetic-checkpoint", type=Path)
    schemas = cmds.add_parser("schema")
    schemas.add_argument("name", nargs="?", default="request")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == "schema":
        from .schemas import schema

        try:
            print(json.dumps(schema(args.name), indent=2))
        except ValueError as exc:
            parser.error(str(exc))
        return
    if args.command == "train":
        experiment(json.loads(args.config.read_text()), args.directory, args.resume)
        return
    if args.command == "dataset":
        for row in stream(args.size):
            print(json.dumps(asdict(row)))
        return
    if args.command == "benchmark":
        if args.steps < 1:
            parser.error("positive training steps required")
        result = (
            suite(args.seed, args.steps)
            if args.system == "all"
            else benchmark(args.system, args.seed, args.steps)
        )
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            with args.output.open("x") as f:
                json.dump(result, f, indent=2, allow_nan=False)
            return
    else:
        api = registry(args.checkpoint)
        if args.command == "request":
            from .schemas import VERSION, ContractError

            try:
                with args.file.open("rb") as source:
                    data = source.read(65537)
                if len(data) > 65536:
                    raise ContractError("request exceeds 64 KiB")
                message = json.loads(data)
                if not isinstance(message, dict):
                    raise ContractError("expected a request object")
                if message.get("version") == VERSION:
                    from .provider import LocalProvider

                    result = LocalProvider(
                        args.checkpoint, arithmetic_checkpoint=args.arithmetic_checkpoint
                    ).request(message)
                    print(json.dumps(result, indent=2, allow_nan=False))
                    return
                if args.arithmetic_checkpoint:
                    raise ContractError("arithmetic checkpoints require nexus-2")
                problem = Problem(**message)
                if problem.version != "nexus-1":
                    raise ContractError("unknown NEXUS version")
            except (TypeError, ValueError, RecursionError, OSError) as exc:
                parser.error(str(exc))
        else:
            problem = Problem(
                args.command, {"prompt": args.prompt} if args.command == "predict" else {}
            )
        try:
            if args.command in {"inspect", "predict", "evaluate"}:
                from .generalization.dataset import VERSION as TRANSFER
                from .training import load

                state = load(args.checkpoint)
                version = state.get("log", state)["meta"]["task"].get("version")
                del state
                if version == TRANSFER:
                    from .provider import LocalProvider
                    from .schemas import VERSION

                    result = LocalProvider(args.checkpoint).request(
                        {**asdict(problem), "version": VERSION}
                    )
                    print(json.dumps(result, indent=2, allow_nan=False))
                    return
            result = asdict(api.request(problem))
        except (TypeError, ValueError, KeyError, RecursionError, OSError) as exc:
            parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
