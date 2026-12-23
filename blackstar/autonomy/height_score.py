"""Read-only transfer of the last reach weights under three syntax-only schedules."""

from itertools import chain
from pathlib import Path
from types import SimpleNamespace

from ..composition.score import score
from ..generalization.partition import sha
from ..geometry.records import locked, publish, read, require_hash
from . import height_data, traversal
from .calculus import propose, request, structural
from .evidence import analyze
from .frozen import restored
from .height_data import CONFIG, PUBLIC
from .reach_score import paired
from .run import stage_directory


def jobs(plan, stage):
    result = {}
    for seed in plan["stages"][stage]["seeds"]:
        for model in plan["models"]:
            for schedule in ("fixed", "extended", "sweep"):
                if schedule == "sweep" and not model.startswith("upward"):
                    continue
                name = model if schedule == "fixed" else f"{model}_{schedule}"
                result[f"{name}-{seed}"] = name, seed, schedule
    return result | {"exact": ("exact", 0, "fixed")}


def answer(model, inputs, batch, scheduled):
    if model is None:
        return [propose(**v, program=structural(request(**v).expression)) for v in inputs]
    responses = []
    for start in range(0, len(inputs), batch):
        cases = inputs[start : start + batch]
        plans = traversal.predict(model, cases, scheduled=scheduled)
        responses.extend(propose(**v, program=p) for v, p in zip(cases, plans, strict=True))
    return responses


class Height:
    """Provide the inherited two-phase inference and scoring engine with a new frozen scope."""

    def __init__(self, work: Path, stage: str):
        self.plan = read(CONFIG)
        self.stage = stage
        self.index = read(PUBLIC / "design/index.json")
        require_hash(self.plan, self.index["config_sha256"], "frozen height protocol")
        self.directory = work / "height" / "design"
        require_hash(read(self.directory / "index.json"), sha(self.index), "height groups")
        self.source = restored(work, self.plan["source"], stage)
        tensors = {
            f"{k}-{s}": r["checkpoints"]["last"]["weights_sha256"]
            for (k, s), r in self.source.fits.items()
        }
        if self.index["weights"][stage] != tensors:
            raise ValueError("changed frozen tensors")
        self.grid = jobs(self.plan, stage)
        self.digest = sha({"index": self.index, "grid": self.grid, "stage": stage})
        self.run = SimpleNamespace(plan=self.plan, study=self, stage=stage, development=None)

    def data(self, stage, role):
        if stage != self.stage or role not in ("test", "reference"):
            raise ValueError("invalid height split")
        return locked(f"{stage}_{role}", self.directory)

    def test_data(self):
        return self.data(self.stage, "test")

    def jobs(self, archive):
        return list(self.grid)

    def infer(self, archive, data, job):
        name, seed, schedule = self.grid[job]
        model = self.source.model(name.split("_")[0], seed) if seed else None
        if schedule == "extended":
            model.rounds = self.plan["synchronous"]
        return answer(
            model, list(chain.from_iterable(data)), self.plan["batch"], schedule == "sweep"
        )


def observe(plan, name, schedule, data, labels, outputs, dev):
    if len(outputs) != 2 * len(data):
        raise ValueError("incomplete responses")
    for i, (views, ref) in enumerate(zip(data, labels, strict=True)):
        stats = paired(views, ref["answers"], outputs[2 * i : 2 * i + 2])
        if (
            schedule == "fixed"
            and name != "exact"
            and (stats["root_flip"] or stats["root"] != 0.5)
        ):
            raise ValueError("apparent information outside message radius")
        stratum = f"{ref['depth']}/{ref['root']}/{ref['domain']}"
        for panel in ("pooled", str(ref["depth"]), ref["domain"], ref["root"]):
            yield {
                "panel": panel,
                "arm": name,
                "stratum": stratum,
                "group": ref["group"],
                "view": ref["view"],
                "metrics": stats,
            }


def contrasts(plan, stage):
    for rounds in (6, 10):
        name = "upward" + str(rounds)
        for base in (name, "pointer" + str(rounds) + "_extended", name + "_extended", "exact"):
            for metric in (
                "pair_root",
                "pair_verified",
                "pair_joint",
                "pair_binding",
                "equivalent",
            ):
                primary = (
                    rounds == 10
                    and metric in ("pair_root", "pair_verified")
                    and base in ("upward10", "pointer10_extended")
                )
                yield (
                    "pooled",
                    name + "_sweep",
                    base,
                    metric,
                    True,
                    "primary" if primary else "diagnostic",
                )


def diagnostics(rows, output):
    """Count per-expression schedule mismatches separately from accuracy."""
    return {
        "disagreements": round(
            2 * sum(r["metrics"]["disagreement"] for r in rows if r["panel"] == "pooled")
        )
    }


def schedules(archive, raw):
    counts = {}
    inputs = list(chain.from_iterable(archive.test_data()))
    size = archive.plan["batch"]
    n = [request(**v).expression.size for v in inputs]
    padded = sum(
        (max(n[i : i + size]) + 1) * len(n[i : i + size]) for i in range(0, len(n), size)
    )
    for job, (arm, seed, mode) in archive.grid.items():
        if mode != "sweep":
            continue
        base = arm.split("_")[0]
        other = f"{base}_extended-{seed}"
        rows = [read(raw / (key + ".json.gz"))["outputs"] for key in (job, other)]
        counts[job] = sum(a["program"] != b["program"] for a, b in zip(*rows, strict=True))
    return {
        "mismatched_programs": counts,
        "cases": len(n),
        "comparisons": len(n) * len(counts),
        "occurrences": sum(n),
        "operators": sum(k // 2 for k in n),
        "padded_per_round": padded,
        "synchronous_dependency_rows": (archive.plan["synchronous"] + 1) * padded,
    }


def register(work, *, initial=False):
    plan = read(CONFIG)
    index, records = height_data.design(work, plan)
    if not initial:
        require_hash(index, sha(read(PUBLIC / "design/index.json")), "height regeneration")
    with stage_directory(work / "height/design") as folder:
        for name, rows in records.items():
            publish(folder / (name + ".json.gz"), rows)
        publish(folder / "index.json", index)
    return index


def decision():
    plan = read(CONFIG)
    pilot = read(PUBLIC / "pilot/analysis.json")
    return {
        "pilot_sha256": sha(pilot),
        "index_sha256": sha(read(PUBLIC / "design/index.json")),
        "jobs": {k: list(v) for k, v in jobs(plan, "confirm").items()},
        "decision": "retain all schedules and seeds",
    }


def evaluate(work, stage, *, resume=False, strict=False):
    """Use fresh inputs only after each model and fit check, and labels only after all forecasts."""
    if stage == "confirm" and read(PUBLIC / "decision.json") != decision():
        raise ValueError("height pilot commitment")
    if not (work / "height/design/index.json").is_file():
        register(work)
    archive = Height(work, stage)
    raw = work / "height" / stage / "predictions"
    target = raw.parent / "review"
    if not (resume and (raw / "complete.json").exists()):
        score(archive, raw, resume=resume and raw.exists(), module=archive)
    if not (resume and target.exists()):
        with stage_directory(target) as output:
            output.mkdir()
            module = SimpleNamespace(
                observe=observe, diagnostics=diagnostics, contrasts=contrasts
            )
            analyze(archive, raw, output, module, archive.grid)
            publish(output / "schedules.json", schedules(archive, raw))
    info = read(target / "analysis.json")
    if info["lock_sha256"] != archive.digest:
        raise ValueError("wrong prediction lock")
    if strict:
        original = read(PUBLIC / stage / "analysis.json")
        for key in (
            "lock_sha256",
            "test_sha256",
            "observations_sha256",
            "outputs_sha256",
            "effects_sha256",
            "diagnostics",
        ):
            if info[key] != original[key]:
                raise ValueError("changed height " + key)
        if read(target / "schedules.json") != read(PUBLIC / stage / "schedules.json"):
            raise ValueError("schedule agreement changed")
    return info
