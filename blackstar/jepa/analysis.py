"""Prespecified crossed seed-by-orbit comparisons, accounting for paired views."""

from collections import defaultdict
from statistics import fmean, median

import numpy as np

from ..composition.analysis import paired, summarize, table
from ..composition.physics_infer import numbers
from ..generalization.partition import sha
from ..geometry.records import publish
from .design import ARMS


class Measurements:
    def __init__(self, run, module):
        self.run, self.module = run, module
        self.cases = []
        self.committed = {}
        self.summary = []
        self.structures = {}

    def add(self, system, name, seed, roles, step, split, rows, metrics, diagnostics):
        panel = self.module.sections(self.run.plan, system, rows)
        if split == self.run.plan["systems"][system]["primary"]:
            self.structures[system] = panel
        count = len(panel["strata"]) * panel["views"]
        if not metrics or any(x.ndim != 1 or x.numel() != count for x in metrics.values()):
            raise ValueError("one score per view required")
        scores = numbers(metrics)
        desc = {"system": system, "arm": name, "seed": seed, "panel": split}
        self.cases.append(
            {**desc, "steps": step, "budgets": roles, "metrics": scores, "latent": diagnostics}
        )
        item = {}
        for key, values in scores.items():
            valid = [x for x in values if x is not None]
            if valid:
                item[key] = fmean(valid)
            if len(valid) != len(values):
                item[key + "_missing"] = len(values) - len(valid)
        for frame, space in diagnostics.items():
            if frame in ("codes", "targets", "predictions"):
                for scale, d in space.items():
                    for key, v in d.items():
                        if isinstance(v, (float, int)):
                            item[f"{frame}_{scale}_{key}"] = float(v)
        for role in sorted(roles):
            index = (system, name, seed, role, split)
            if index in self.committed:
                raise ValueError("duplicate measurement")
            self.committed[index] = scores
            self.summary.append(
                {**desc, "budget": role, "updates": step, "samples": count, **item}
            )

    def contrast(self, system, key, other, budget, higher):
        plan = self.run.plan
        seeds = plan["stages"][self.run.stage]["seeds"]
        panel = plan["systems"][system]["primary"]
        spec = self.structures[system]

        def values(arm):
            rows = [self.committed[system, arm, s, budget, panel][key] for s in seeds]
            return np.asarray(rows, dtype=float).reshape(len(seeds), -1, spec["views"]).mean(2)

        a, b = values("joint"), values(other)
        info = {
            "system": system,
            "panel": panel,
            "endpoint": key,
            "budget": budget,
            "first": "joint",
            "second": other,
        }
        complete = np.isfinite(a) & np.isfinite(b)
        if not complete.all():
            return {
                **info,
                "status": "incomplete",
                "unavailable_pairs": int((~complete).sum()),
                "favorable_interval": False,
            }
        result = paired(a - b, seeds, plan["bootstrap"], higher=higher, strata=spec["strata"])
        del result["supported"]
        bounds = result["interval"]
        fav = bounds is not None and (bounds[0] > 0 if higher else bounds[1] < 0)
        return {
            **info,
            "status": "complete",
            "first_mean": float(a.mean()),
            "second_mean": float(b.mean()),
            **result,
            "favorable_interval": fav,
        }

    def finish(self, output):
        effects = {}
        for system, spec in self.run.plan["systems"].items():
            metric, higher, extra = self.module.questions(system)
            questions = [
                (metric, b, "last", higher)
                for b in ("base", "observable", "detached", "shuffled")
            ]
            if self.run.stage != "pilot":
                questions.append((metric, "base", "cpu", higher))
            questions.extend((k, "base", "last", higher) for k in extra)
            for key, other, budget, h in questions:
                label = f"{spec['code']}.{key}.{other}.{budget}"
                effects[label] = self.contrast(system, key, other, budget, h)
        publish(output / "observations.json.gz", self.cases)
        table(output / "per_seed.csv", self.summary)
        means = list(summarize(self.summary, ["system", "arm", "budget", "panel"]))
        table(output / "means.csv", means)
        return effects, means


def selection(plan, records, means, module):
    """Choose by pilot only. Freeze the measured prefixes used for confirmation."""
    result = {
        "config_sha256": sha(plan),
        "weights": {},
        "prefixes": {},
        "pilot_means": {},
        "pilot_cpu_s": {},
    }
    times = defaultdict(list)
    for record in records:
        times[record["name"]].append(record["snapshot_cpu_s"]["last"])
    for system, spec in plan["systems"].items():
        key, higher, _ = module.questions(system)
        panel = spec["primary"]
        grid = dict(zip(("light", "joint", "heavy"), plan["head"]["weights"], strict=True))
        scores = {
            r["arm"]: r[key]
            for r in means
            if r["system"] == system
            and r["panel"] == panel
            and r["arm"] in grid
            and r["budget"] == "last"
        }
        pick = min(grid, key=lambda a: ((-1 if higher else 1) * scores[a], grid[a]))
        result["weights"][system] = grid[pick]
        result["pilot_means"][system] = scores
        cpu = {}
        for arm in ARMS:
            samples = times[f"{system}-{pick if arm == 'joint' else arm}"]
            if len(samples) != len(plan["stages"]["pilot"]["seeds"]) or min(samples) <= 0:
                raise ValueError("incomplete pilot budget")
            cpu[arm] = median(samples)
        result["pilot_cpu_s"][system] = cpu
        steps = plan["training"]["steps"]
        for arm, cost in cpu.items():
            result["prefixes"][f"{system}-{arm}"] = max(
                1, min(steps, round(steps * min(cpu.values()) / cost))
            )
    return result
