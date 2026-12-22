"""Commit observable predictions before opening any future labels for scoring."""

import argparse
import time
from collections import defaultdict
from importlib import import_module
from pathlib import Path

from ..composition.score import Locked as Parent
from ..composition.score import score
from ..generalization.manifest import file_sha
from ..generalization.partition import sha
from ..geometry.records import publish, read, require_hash
from ..geometry.tasks import memory_check
from .analysis import Measurements, selection
from .design import STAGES, STUDIES, Study
from .training import Run


class Locked(Parent):
    def test_data(self):
        return self.run.study.data(self.stage, "inputs")


class Scoring:
    def __init__(self, locked):
        self.locked = locked
        self.module = import_module(f".{locked.run.study.name}_score", __package__)
        self.registered = {}
        for system in locked.plan["systems"]:
            for condition in self.module.controls(system):
                self.registered[f"{system}-reference-{condition}"] = (
                    system,
                    condition,
                    0,
                    None,
                )
        for name, seed in locked.run.cells:
            system, arm = name.split("-")
            self.registered[f"{name}-{seed}"] = (system, arm, seed, name)

    def jobs(self, locked):
        return list(self.registered)

    def load(self, job):
        _system, arm, seed, name = self.registered[job]
        if name is None:
            yield 0, ["control"], None, arm
        else:
            snapshots = defaultdict(list)
            for budget, step in self.locked.fits[name, seed]["snapshots"].items():
                snapshots[step].append(budget)
            for step, roles in sorted(snapshots.items()):
                yield step, roles, self.locked.model(name, seed, roles[0]), None

    def panels(self, job, inputs):
        system = self.registered[job][0]
        return inputs[self.locked.plan["systems"][system]["input"]]

    def infer(self, locked, data, job):
        system = self.registered[job][0]
        return {
            str(step): {
                split: self.module.infer(
                    locked.plan, locked.stage, system, rows, model, control
                )
                for split, rows in self.panels(job, data).items()
            }
            for step, _, model, control in self.load(job)
        }

    def analyze(self, directory, output):
        locked = self.locked
        run = locked.run
        inputs = locked.test_data()
        manifest = read(directory / "complete.json")
        plan = {
            "lock_sha256": locked.digest,
            "test_sha256": sha(inputs),
            "jobs": self.jobs(locked),
        }
        if set(manifest) != set(self.registered) or read(directory / "plan.json") != plan:
            raise ValueError("unsealed or inconsistent prediction grid")
        for job, record in manifest.items():
            if (
                file_sha(directory / f"{job}.json.gz") != record["file_sha256"]
                or record["plan_sha256"] != sha(plan)
                or record["job"] != job
            ):
                raise ValueError("prediction changed before scoring")
        references = run.study.data(run.stage, "reference")
        output.mkdir(parents=True, exist_ok=False)
        start = time.process_time()
        result = Measurements(run, self.module)
        for job, (system, arm, seed, _) in self.registered.items():
            unit = read(directory / f"{job}.json.gz")
            if {**unit["record"], "file_sha256": manifest[job]["file_sha256"]} != manifest[job]:
                raise ValueError("wrong prediction entry")
            raw = unit["outputs"]
            require_hash(raw, manifest[job]["outputs_sha256"], job)
            checked = set()
            for step, roles, model, control in self.load(job):
                checked.add(str(step))
                grader = self.module.Grader(run, system, model, control)
                panels = self.panels(job, inputs)
                outputs = raw[str(step)]
                if set(outputs) != set(panels):
                    raise ValueError("incomplete evaluation panels")
                for split, rows in panels.items():
                    reference = self.panels(job, references)[split]
                    metrics, info = grader.grade(rows, reference, outputs[split])
                    result.add(system, arm, seed, roles, step, split, rows, metrics, info)
                memory_check()
            if checked != set(raw):
                raise ValueError("unreported snapshots")
        effects, means = result.finish(output)
        publish(output / "inference.json", manifest)
        report = {
            "stage": run.stage,
            "study": run.study.name,
            "lock_sha256": locked.digest,
            "inputs_sha256": sha(inputs),
            "reference_sha256": sha(references),
            "outputs_sha256": sha({k: v["outputs_sha256"] for k, v in manifest.items()}),
            "observation_sha256": sha(result.cases),
            "inference_cpu_s": sum(r["cpu_s"] for r in manifest.values()),
            "peak_inference_bytes": max(r["peak_bytes"] for r in manifest.values()),
            "analysis_cpu_s": time.process_time() - start,
            "peak_analysis_bytes": memory_check(),
            "effects": effects,
        }
        if run.stage == "pilot":
            report["selection"] = selection(
                run.study.plan(), locked.fits.values(), means, self.module
            )
        publish(output / "analysis.json", report)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("fits", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--analyze", type=Path)
    args = parser.parse_args()
    stage = Locked(Run(Study(args.study), args.stage), args.fits, args.lock)
    evaluator = Scoring(stage)
    if args.analyze:
        if args.resume:
            parser.error("use a fresh analysis directory")
        print(evaluator.analyze(args.directory, args.analyze)["outputs_sha256"])
    else:
        score(stage, args.directory, module=evaluator, resume=args.resume)
