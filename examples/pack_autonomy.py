"""Export the last learned models or frozen data to small local, checksummed ZIP files."""

import argparse
import json
from pathlib import Path

import torch

from blackstar.autonomy import height_score, portable
from blackstar.autonomy.design import STUDIES, Study
from blackstar.autonomy.frozen import restored
from blackstar.autonomy.run import stage_directory
from blackstar.generalization.manifest import file_sha
from blackstar.generalization.train import digest_weights
from blackstar.geometry.tasks import memory_check


def data(work):
    for key, expected in portable.datasets():
        raw = (work / key).read_bytes()
        portable.check_member(raw, expected)
        yield key, raw
        memory_check()


def regenerate(work):
    """Reconstruct only the ordered data. New groups must match every published hash."""
    with stage_directory(work) as folder:
        for name in STUDIES:
            Study(name, folder / name).generate()
        # The height exclusion list depends on the reach, search and route designs.
        height_score.register(folder)


def models(work, *, readers_only=False):
    """The exporter requires trusted local training runs. Only new tensor blocks leave them."""
    seen = set()
    grids = (
        [("reach", "confirm")]
        if readers_only
        else ((study, stage) for study in STUDIES for stage in portable.STAGES)
    )
    for study, stage in grids:
        locked = restored(work, study, stage)
        for (arm, seed), digest in sorted(portable.catalogue(study, stage).items()):
            if readers_only and arm not in ("upward6", "upward10"):
                continue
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
        "operation",
        choices=(
            "data",
            "generate",
            "models",
            "unpack",
            "verify",
            "readers",
            "trained-readers",
        ),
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
    if args.operation == "generate":
        if args.pack.exists():
            raise FileExistsError(args.pack)
        regenerate(args.work)
    if args.operation in ("readers", "trained-readers"):
        items = (
            readers(args.work)
            if args.operation == "readers"
            else models(args.work, readers_only=True)
        )
        result["members"] = portable.write_pack(args.pack, items)
        with portable.Weights(args.pack, readers_only=True) as subset:
            for arm, seed in portable.catalogue("reach", "confirm"):
                if arm in ("upward6", "upward10"):
                    subset.model("reach", "confirm", arm, seed)
    if args.operation in ("models", "data", "generate"):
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
