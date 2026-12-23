"""Export the last learned models or frozen data to small local, checksummed ZIP files."""

import argparse
import json
from pathlib import Path

import torch

from blackstar.autonomy import portable
from blackstar.autonomy.design import STUDIES
from blackstar.autonomy.frozen import restored
from blackstar.generalization.manifest import file_sha
from blackstar.generalization.train import digest_weights
from blackstar.geometry.tasks import memory_check


def data(work):
    for key, expected in portable.datasets():
        raw = (work / key).read_bytes()
        portable.check_member(raw, expected)
        yield key, raw
        memory_check()


def models(work):
    """The exporter requires trusted local training runs. Only new tensor blocks leave them."""
    seen = set()
    for study in STUDIES:
        for stage in portable.STAGES:
            locked = restored(work, study, stage)
            for (arm, seed), digest in sorted(portable.catalogue(study, stage).items()):
                model = locked.model(arm, seed)
                if digest_weights(model) != digest:
                    raise ValueError("changed source tensor")
                if digest not in seen:
                    yield digest + ".bin", portable.encode(model)
                    seen.add(digest)
            memory_check()


def readers(weights):
    """Extract both schedules of the five final upward fits from an audited full pack."""
    with portable.Weights(weights) as reader:
        seen = set()
        for (arm, seed), digest in sorted(portable.catalogue("reach", "confirm").items()):
            if arm in ("upward6", "upward10"):
                model = reader.model("reach", "confirm", arm, seed)
                if digest not in seen:
                    yield digest + ".bin", portable.encode(model)
                    seen.add(digest)


def check_models(path):
    count = 0
    with portable.Weights(path) as reader:
        for study in STUDIES:
            for stage in portable.STAGES:
                for arm, seed in portable.catalogue(study, stage):
                    reader.model(study, stage, arm, seed)
                    count += 1
                memory_check()
    return count


def main():
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument(
        "operation", choices=("data", "models", "unpack", "verify", "readers")
    )
    arguments.add_argument("pack", type=Path)
    arguments.add_argument(
        "work", nargs="?", type=Path, help="Run directory, or the full weight pack for readers"
    )
    args = arguments.parse_args()
    if args.operation != "verify" and args.work is None:
        arguments.error("specify the full pack for readers or a local work directory")
    torch.set_num_threads(1)
    result = {}
    if args.operation == "readers":
        result["members"] = portable.write_pack(args.pack, readers(args.work))
        with portable.Weights(args.pack, readers_only=True) as subset:
            for arm, seed in portable.catalogue("reach", "confirm"):
                if arm in ("upward6", "upward10"):
                    subset.model("reach", "confirm", arm, seed)
    if args.operation in ("models", "data"):
        items = models if args.operation == "models" else data
        result["members"] = portable.write_pack(args.pack, items(args.work))
    if args.operation in ("verify", "models"):
        result["models"] = check_models(args.pack)
    if args.operation == "unpack":
        portable.unpack_data(args.pack, args.work)
    print(
        json.dumps(
            {
                **result,
                "bytes": args.pack.stat().st_size,
                "sha256": file_sha(args.pack),
                "peak_bytes": memory_check(),
            }
        )
    )


if __name__ == "__main__":
    main()
