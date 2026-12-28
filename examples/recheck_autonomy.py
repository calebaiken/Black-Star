"""Recompute the independent reference checks and post-fit diagnoses on a full local replay."""

import argparse
import hashlib
import time
from pathlib import Path

from blackstar.autonomy.design import ARCHIVE
from blackstar.autonomy.run import stage_directory
from blackstar.geometry.records import publish, read

from .repeat_autonomy import unpacked_hash
from .replay_autonomy import run
from .review_autonomy import require

CHECKS = {
    "groups": ("audit_autonomy_groups", "groups.json"),
    "height": ("audit_autonomy_height", "height/groups.json"),
    "decisions": ("review_autonomy_height", "height/checks.json"),
    "localization": ("localize_autonomy_errors", "programs/localization.json.gz"),
    "pool": ("bound_autonomy_pool", "programs/pooled.json"),
    "plans": ("diagnose_autonomy_plans", "reach/consequences.json.gz"),
    "twins": ("contrast_autonomy_twins", "twins"),
    "response_sets": ("check_autonomy_law_sets", "confidence"),
    "attenuation": ("contrast_autonomy_amplitude", "amplitude"),
    "ballistic": ("contrast_autonomy_projection", "projection"),
    "cost": ("contrast_autonomy_depth", "depth"),
    "intervals": ("check_autonomy_enclosures", "reach/enclosures.json.gz"),
    "regions": ("review_autonomy_regions", "reach/regions.json.gz"),
}


def digest(path):
    if path.suffix == ".gz":
        return unpacked_hash(path)
    return hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest()


def compare(folder, reference):
    def files(base):
        if base.is_file():
            return {base.name: digest(base)}
        return {
            item.relative_to(base).as_posix(): digest(item)
            for item in base.rglob("*")
            if item.is_file() and item.name != "cost.json"
        }

    expected = files(reference)
    require(expected and expected == files(folder), f"changed evidence in {reference}")
    return expected


def procedure(work, root, key, resume):
    script, expected = CHECKS[key]
    target = root / key
    directory = target / "output"
    path = directory / Path(expected).name
    block = path / "results" if key == "cost" else path
    if resume and target.exists():
        receipt = read(target / "receipt.json")
        require(receipt["digests"] == compare(block, ARCHIVE / expected), "record changed")
        return receipt
    with stage_directory(target) as temporary:
        output = temporary / path.relative_to(target)
        output.parent.mkdir(parents=True)
        cmd = ["examples." + script]
        if key == "decisions":
            cmd += ["--work"]
        cmd += [work]
        if key in ("groups", "height", "decisions"):
            cmd += ["--output"]
        cmd += [output]
        start = time.monotonic()
        run(cmd)
        duration = time.monotonic() - start
        digests = compare(temporary / block.relative_to(target), ARCHIVE / expected)
        record = {"script": script, "seconds": duration, "digests": digests}
        publish(temporary / "receipt.json", record)
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--only", choices=list(CHECKS))
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    results = {}
    for name in [args.only] if args.only else CHECKS:
        print("Checking", name, flush=True)
        results[name] = procedure(args.work, args.output, name, args.resume)
    if not args.only:
        target = args.output / "recheck.json"
        if args.resume and target.exists():
            require(results == read(target), "checklist changed")
        else:
            publish(target, results)
    print(
        sum(len(v["digests"]) for v in results.values()),
        "matching records excluding job timings",
    )


if __name__ == "__main__":
    main()
