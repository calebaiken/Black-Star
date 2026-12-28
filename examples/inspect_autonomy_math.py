"""Inspect a local frozen upward reader on a polynomial or a restricted rational function."""

import argparse
import json
from pathlib import Path

import torch

from blackstar.autonomy.portable import Weights
from blackstar.autonomy.trace import explain
from blackstar.generalization.train import digest_weights
from blackstar.geometry.records import publish

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument(
        "--readers-only",
        action="store_true",
        help="Use the compact reader pack in place of the complete pack",
    )
    cli.add_argument("text", nargs="?", default="x**3*(x+2)**4+5*(x-1)**2")
    cli.add_argument("--domain", choices=("real", "nonzero"), default="real")
    cli.add_argument("--reader", choices=("upward6", "upward10"), default="upward10")
    cli.add_argument("--seed", type=int, default=1811, choices=range(1811, 1816))
    cli.add_argument("--schedule", choices=("fixed", "sweep"), default="sweep")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    with Weights(args.weights, readers_only=args.readers_only) as pack:
        model = pack.model("reach", "confirm", args.reader, args.seed)
    data = explain(model, args.text, args.domain, schedule=args.schedule)
    data.update(model=args.reader, seed=args.seed, weights_sha256=digest_weights(model))
    if args.output:
        publish(args.output, data)
    print(json.dumps(data, indent=2))
