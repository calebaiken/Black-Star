"""Extract ordinary Black Star weights from trusted fits and require exact prediction replay."""

import argparse
from importlib import import_module
from pathlib import Path

from blackstar.generalization.manifest import file_sha
from blackstar.generalization.partition import sha
from blackstar.generalization.train import digest_weights
from blackstar.geometry.records import publish, read, require_hash
from blackstar.jepa.design import STAGES, STUDIES, Study
from blackstar.jepa.score import Locked
from blackstar.jepa.training import Run, backbone
from blackstar.training import load, save


def export(archive, output, study, stage):
    """Read the original archive or a complete replay with its own checked ledger."""
    root = archive / study
    run = Run(Study(study), stage)
    ledger = root / "sealed" / stage
    if not ledger.exists():
        ledger = run.study.root / stage
    locked = Locked(run, root / stage, ledger)
    raw = root / f"predictions-{stage}"
    manifest = read(ledger / "evaluation/inference.json")
    inputs = locked.test_data()
    module = import_module(f"blackstar.jepa.{study}_score")
    output.mkdir(parents=True, exist_ok=False)
    summaries = {}
    for system, spec in run.plan["systems"].items():
        for seed in locked.seeds:
            tag = system + "-joint"
            name = f"{tag}-{seed}"
            record = locked.fits[tag, seed]
            target = output / f"{name}.pt"
            save(target, backbone(locked.model(tag, seed)).state_dict())
            # The ordinary model has no predictor or EMA keys. Strict loading is mandatory.
            net = run.model(system + "-base", None)
            net.load_state_dict(load(target), strict=True)
            net.eval()
            digest = digest_weights(net)
            if digest != record["backbone_final"]:
                raise ValueError("observable parameters changed")
            predictions = read(raw / f"{name}.json.gz")["outputs"]
            require_hash(predictions, manifest[name]["outputs_sha256"], name)
            step = str(record["snapshots"]["last"])
            expected = predictions[step]
            panels = inputs[spec["input"]]
            if set(expected) != set(panels):
                raise ValueError("incomplete deployment replay")
            for panel, rows in panels.items():
                actual = module.infer(run.plan, stage, system, rows, net, None)
                # Compare the observable prediction and current code. No target or forecast.
                original = expected[panel]
                if "predicted" in actual["codes"] or "predicted" not in original["codes"]:
                    raise ValueError("unexpected deployment architecture")
                del original["codes"]["predicted"]
                if actual != original:
                    raise ValueError(f"deployment mismatch {name}/{panel}")
            summaries[name] = {
                "model_sha256": digest,
                "deployment_file_sha256": file_sha(target),
                "predictions_without_head_sha256": sha(expected),
                "source_file_sha256": record["checkpoints"]["last"]["file_sha256"],
                "panels": len(panels),
                "parameters": sum(p.numel() for p in net.parameters()),
            }
    publish(output / "manifest.json", summaries)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=STAGES, default="confirm")
    parser.add_argument("--study", choices=STUDIES)
    args = parser.parse_args()
    for name in (args.study,) if args.study else STUDIES:
        result = export(args.archive, args.output / name, name, args.stage)
        print(name, len(result), "ordinary state dictionaries replayed exactly")
