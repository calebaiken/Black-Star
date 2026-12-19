"""Repeat the seed-11 block, compare inference, or audit an entire fresh sweep."""

import argparse
from pathlib import Path

import torch

from ...generalization.partition import sha, write
from ..config import read
from ..data import development
from ..report import unpack
from ..reproduce import _compare
from ..sweep import run_grid
from .design import ROOT, grid, settings
from .evidence import inspect
from .lock import check_fit, load_lock


def compare(reference, replay):
    def differences(func):
        return _compare(
            {k: func(v) for k, v in reference.items()}, {k: func(v) for k, v in replay.items()}
        )

    return {
        "initial_tensors": differences(lambda v: v["meta"]["task"]["initial_sha256"]),
        **{
            k: differences(lambda v, key=k: v[key])
            for k in ("history_sha256", "exposure_sha256", "lr_sha256", "supervised_tokens")
        },
        **{
            f"{part}_{kind}": differences(lambda v, k=kind, p=part: v["checkpoints"][p][k])
            for part in ("last", "best")
            for kind in ("weights_sha256", "file_sha256")
        },
    }


def repeat(directory, output, records=ROOT, resume=False):
    if output.exists():
        raise FileExistsError(output)
    cfg = settings()
    torch.set_num_threads(cfg["threads"])
    summary, fits = load_lock(records)
    seed = 11
    cells = [(m, s) for m, s in grid(cfg) if s == seed]
    run_grid(directory, resume, cfg, cells, "blackstar.academy_ii.followup.train")
    families = [r.family for r in development(cfg["development_seed"]) if r.split == "train"]
    replay = {
        f"{name}-{s}": check_fit(directory / f"{name}-{s}", name, s, cfg, families)
        for name, s in cells
    }
    reference = {k: fits[k] for k in replay}
    result = {
        "seed": seed,
        "study_sha256": sha(summary),
        "replay_fits_sha256": sha(replay),
        "sweep": read(directory / "finished.json"),
        "peak_process_bytes": max(v["peak_process_bytes"] for v in replay.values()),
        "comparison": compare(reference, replay),
    }
    write(output, result)
    return result


def diagnostic_content(directory, audit, panels):
    """Exclude the reference to the training lock only after checking its provenance."""
    diagnostic = unpack(directory / "diagnostics.json.gz")
    if diagnostic.pop("study_sha256") != sha(audit) or any(
        diagnostic["panels"][k]["scores_sha256"] != summary["scores_sha256"]
        for k, (summary, _) in panels.items()
    ):
        raise ValueError("diagnostics refer to another study or panel")
    return sha(diagnostic)


def compare_predictions(directory, output, records=ROOT, *, refit=False):
    """Compare fresh measurements from the original weights or a distinct training lock."""
    if output.exists():
        raise FileExistsError(output)
    if records.resolve() == directory.resolve():
        raise ValueError("use a separate measurement directory")
    audit, original_fits, original = inspect(records)
    replay_audit, new_fits, replay = inspect(directory)
    if not refit and audit != replay_audit:
        raise ValueError("different fitted models")
    result = {"study_sha256": sha(audit), "panels": {}}
    if refit:
        if audit["fits_sha256"] == replay_audit["fits_sha256"]:
            raise ValueError("same fit records, use --compare-logs for restored weights")
        first_diagnostics = diagnostic_content(records, audit, original)
        new_diagnostics = diagnostic_content(directory, replay_audit, replay)
        result.update(
            replay_study_sha256=sha(replay_audit),
            sweep=replay_audit["sweep"],
            updates=replay_audit["actual_updates"],
            training_seconds=replay_audit["training_seconds"],
            peak_process_bytes=replay_audit["peak_process_bytes"],
            comparison=compare(original_fits, new_fits),
            same_linear_control=audit["linear_control"] == replay_audit["linear_control"],
            same_diagnostics=first_diagnostics == new_diagnostics,
            diagnostics_content_sha256=new_diagnostics,
        )
    for panel, (first, _) in original.items():
        second, _ = replay[panel]
        result["panels"][panel] = {
            "logs": _compare(
                read(records / panel / "predictions.json")["files"],
                read(directory / panel / "predictions.json")["files"],
            ),
            "scores_sha256": second["scores_sha256"],
            "identical": {
                k: first[k] == second[k]
                for k in (
                    "inventory",
                    "commitment_sha256",
                    "scores_sha256",
                    "estimates",
                    "differences",
                    "primary",
                )
            },
        }
    write(output, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--records", type=Path, default=ROOT)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--compare-logs", action="store_true", help="same training lock")
    mode.add_argument("--compare-sweep", action="store_true", help="complete refit and scoring")
    args = p.parse_args()
    if args.compare_logs or args.compare_sweep:
        print(
            compare_predictions(
                args.directory, args.output, args.records, refit=args.compare_sweep
            )
        )
    else:
        print(repeat(args.directory, args.output, args.records, args.resume))
