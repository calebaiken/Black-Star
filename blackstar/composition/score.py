"""Validate an entire fit lock before test access, then write first outputs once per unit."""

import argparse
import time
from importlib import import_module
from pathlib import Path

from ..generalization.manifest import file_sha
from ..generalization.partition import sha
from ..generalization.train import digest_weights
from ..geometry.records import publish, read, require_hash
from ..geometry.tasks import memory_check
from .design import STAGES, STUDIES, Study
from .train import Run, restore


class Locked:
    def __init__(self, run: Run, training: Path, directory: Path):
        self.run, self.root = run, training
        self.plan, self.stage = run.plan, run.stage
        self.seeds = self.plan["stages"][self.stage]["seeds"]
        lock = read(directory / "lock.json")
        records = read(directory / "training.json.gz")
        self.controls = read(directory / "controls.json")
        require_hash(records, lock["training_sha256"], "training records")
        require_hash(self.controls, lock["controls_sha256"], "controls")
        if (
            lock["run_sha256"] != run.digest
            or [(r["name"], r["seed"]) for r in records] != run.cells
            or lock["fits"] != len(records)
            or lock["stage"] != self.stage
        ):
            raise ValueError("wrong study lock")
        self.fits = {}
        for row in records:
            name, seed = row["name"], row["seed"]
            for label, info in row["checkpoints"].items():
                file = training / f"{name}-{seed}" / f"{label}.pt"
                if file_sha(file) != info["file_sha256"]:
                    raise ValueError("checkpoint drift before test access")
            self.fits[name, seed] = row
        self.digest = sha(lock)

    def model(self, name, seed, snapshot="last"):
        record = self.fits[name, seed]
        step = record["snapshots"][snapshot]
        label = "last" if step == record["settings"]["steps"] else f"step_{step}"
        data = record["checkpoints"][label]
        model, log = restore(
            self.run,
            self.root / f"{name}-{seed}" / f"{label}.pt",
            data["file_sha256"],
            name,
            seed,
        )
        if log["step"] != step or digest_weights(model) != data["weights_sha256"]:
            raise ValueError("snapshot digest mismatch")
        return model

    def test_data(self):
        return self.run.study.data(self.stage, "test")


def score(locked, directory: Path, *, resume=False, module=None):
    """Only trusted local runs. Atomic per-unit records permit restart between units."""
    if module is None:
        module = import_module(f".{locked.run.study.name}_score", __package__)
    jobs = module.jobs(locked)
    data = locked.test_data()
    plan = {"lock_sha256": locked.digest, "test_sha256": sha(data), "jobs": jobs}
    if resume:
        if (directory / "complete.json").exists() or read(directory / "plan.json") != plan:
            raise ValueError("finished or different evaluation")
    else:
        directory.mkdir(parents=True, exist_ok=False)
        publish(directory / "plan.json", plan)
    summary = {}
    for name in jobs:
        path = directory / f"{name}.json.gz"
        if not (resume and path.is_file()):
            cpu = time.process_time()
            start = time.perf_counter()
            values = module.infer(locked, data, name)
            record = {
                "job": name,
                "plan_sha256": sha(plan),
                "outputs_sha256": sha(values),
                "cpu_s": time.process_time() - cpu,
                "elapsed_s": time.perf_counter() - start,
                "peak_bytes": memory_check(),
            }
            publish(path, {"record": record, "outputs": values})
            del values
        unit = read(path)
        record = unit["record"]
        if record["job"] != name or record["plan_sha256"] != sha(plan):
            raise ValueError("wrong inference output")
        require_hash(unit["outputs"], record["outputs_sha256"], "raw predictions")
        summary[name] = {**record, "file_sha256": file_sha(path)}
        print(name, round(record["cpu_s"], 3), "CPU s", memory_check(), flush=True)
        del unit
    publish(directory / "complete.json", summary)


def analyze(run, directory: Path, lock: Path, output: Path):
    """Read immutable records separately from inference. No training or model calls."""
    module = import_module(f".{run.study.name}_score", __package__)
    manifest = read(directory / "complete.json")
    data = run.study.data(run.stage, "test")
    spec = read(directory / "plan.json")
    sealed = read(lock / "lock.json")
    fits = read(lock / "training.json.gz")
    require_hash(fits, sealed["training_sha256"], "training")
    if (
        set(spec["jobs"]) != set(manifest)
        or sealed["run_sha256"] != run.digest
        or spec["lock_sha256"] != sha(sealed)
        or spec["test_sha256"] != sha(data)
    ):
        raise ValueError("inconsistent evaluation")
    seen = set()

    def fetch(name):
        path = directory / f"{name}.json.gz"
        if file_sha(path) != manifest[name]["file_sha256"]:
            raise ValueError("changed inference output")
        unit = read(path)
        require_hash(unit["outputs"], manifest[name]["outputs_sha256"], name)
        if unit["record"]["plan_sha256"] != sha(spec) or unit["record"]["job"] != name:
            raise ValueError("job mismatch")
        seen.add(name)
        return unit["outputs"]

    output.mkdir(parents=True, exist_ok=False)
    cpu = time.process_time()
    result = module.analyze(run, data, fits, fetch, output)
    if seen != set(manifest):
        raise ValueError("unreported inference job")
    publish(output / "inference.json", manifest)
    report = {
        "lock_sha256": sha(sealed),
        "test_sha256": sha(data),
        "inference_cpu_s": sum(r["cpu_s"] for r in manifest.values()),
        "peak_inference_bytes": max(r["peak_bytes"] for r in manifest.values()),
        "analysis_cpu_s": time.process_time() - cpu,
        "peak_analysis_bytes": memory_check(),
        "outputs_sha256": sha({k: v["outputs_sha256"] for k, v in manifest.items()}),
        **result,
    }
    publish(output / "analysis.json", report)
    print(report["outputs_sha256"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("directory", type=Path, help="raw predictions")
    parser.add_argument("lock", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--from-fits", type=Path)
    action.add_argument("--analyze", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run = Run(Study(args.study), args.stage)
    if args.analyze:
        if args.resume:
            parser.error("analysis requires a fresh destination")
        analyze(run, args.directory, args.lock, args.analyze)
    else:
        score(Locked(run, args.from_fits, args.lock), args.directory, resume=args.resume)


if __name__ == "__main__":
    main()
