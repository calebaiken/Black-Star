"""Score a sealed geometry grid and write independent restartable records per system."""

import argparse
import math
import time
from pathlib import Path

import torch

from ..generalization.manifest import file_sha
from ..generalization.partition import sha
from ..guidance.mechanics import classical
from ..guidance.reference import rollout, tensor_hash
from ..training import save
from .data import by_size, starts
from .graphs import predict
from .lock import sealed
from .measure import clock_metrics, particle_map, particle_metrics, symmetry
from .particles import spring_force
from .records import configuration, locked, publish, read, require_hash
from .reference import (
    clock_path,
    clocks,
    development_controls,
    particle_path,
    springs,
)
from .tasks import conditions, memory_check
from .train import restore


def collect(groups):
    """Concatenate independent chunks without averaging away a failure."""
    groups = list(groups)
    if not groups or any(g.keys() != groups[0].keys() for g in groups):
        raise ValueError("inconsistent metric keys")
    out = {}
    for key in groups[0]:
        values = torch.cat([g[key] for g in groups])
        if values.ndim != 1 or torch.isinf(values).any():
            raise ValueError("invalid metric shape or range")
        if (
            key not in ("circular_mse", "phase_drift", "absolute_drift", "frequency_error")
            and values.isnan().any()
        ):
            raise FloatingPointError(f"nonfinite metric: {key}")
        out[key] = [v if math.isfinite(v) else None for v in values.tolist()]
    return out


def consistency(groups, model, h):
    by_chunk = [symmetry(batch, model, h) for _, batch in groups.values()]
    return {key: collect(g[key] for g in by_chunk) for key in by_chunk[0]}


class ParticlePanel:
    def __init__(self, plan, data, split):
        self.h = plan["graph"]["dt"]
        self.steps = plan["graph"]["horizon"]
        self.groups = by_size(data[split]["graph"])
        self.info = {"views": 1, "strata": [len(x["q"]) for x in data[split]["graph"]]}
        self.refs = {n: springs(plan, batch) for n, (_, batch) in self.groups.items()}

    def controls(self):
        metrics = {}
        for name, substeps in [("reference", None), ("verlet", 1), ("verlet_half", 2)]:
            chunks = []
            for n, (_, batch) in self.groups.items():
                ref = self.refs[n]
                path = ref.path if substeps is None else ref.controls[name]
                step = (
                    None
                    if substeps is None
                    else particle_map(batch, spring_force, self.h, substeps)
                )
                chunks.append(particle_metrics(batch, path, ref.path, step=step))
            metrics[name] = collect(chunks)
        return metrics, {str(n): ref.checks for n, ref in self.refs.items()}

    def evaluate(self, model):
        def force(q):
            return predict(model, q)

        chunks = []
        paths = {}
        for n, (_, batch) in self.groups.items():
            path = particle_path(batch, force, self.h, self.steps)
            chunks.append(
                particle_metrics(
                    batch,
                    path,
                    self.refs[n].path,
                    model=model,
                    step=particle_map(batch, force, self.h),
                )
            )
            paths[str(n)] = path.contiguous()
        return collect(chunks), paths


class ClockPanel:
    def __init__(self, plan, data, split, system):
        opts = plan["oscillator"]
        self.h = opts["dt"]
        self.steps = opts["horizon"]
        self.system = system
        rows = data[split]["oscillator"]
        self.info = {"views": opts["phases"], "strata": [0] * len(rows)}
        self.t, self.z = starts(system, rows, opts["phases"])
        self.reference = clocks(plan, system, self.t, self.z)

    def controls(self):
        ref = self.reference
        results = {
            "reference": collect(
                [clock_metrics(self.system, self.t, ref.path, ref.path, self.h)]
            )
        }
        for label, path in ref.controls.items():

            def step(state, label=label):
                if label == "rk4_half":
                    return clock_path(self.system, self.t, state, self.h, 1, "rk4", 2)[:, 1]
                return classical(self.system, label, self.t, state, self.h)

            results[label] = collect(
                [clock_metrics(self.system, self.t, path, ref.path, self.h, step=step)]
            )
        return results, ref.checks

    def evaluate(self, model):
        path = rollout(model, self.t, self.z, self.h, self.steps)
        stats = clock_metrics(
            self.system,
            self.t,
            path,
            self.reference.path,
            self.h,
            model=model,
            step=lambda z: model(self.t, z, self.h),
        )
        return collect([stats]), {"path": path.contiguous()}


def model_at(root, key, cell, snapshot):
    slots = cell["meta"]["task"]["snapshots"]
    k = slots[snapshot]
    label = "last" if k == cell["step"] else f"step_{k}"
    record = cell["checkpoints"][label]
    model, log = restore(root / key / f"{label}.pt", expected=record["file_sha256"])
    if log["step"] != k or log["meta"] != cell["meta"]:
        raise ValueError("checkpoint cell mismatch")
    return model


@torch.no_grad()
def evaluate_system(plan, stage, system, data, root, training, destination):
    graph = system == "graph"
    start = time.perf_counter()
    cpu = time.process_time()
    splits = ("id", "ood", "size") if graph else ("id", "ood")
    panels = {
        s: (ParticlePanel(plan, data, s) if graph else ClockPanel(plan, data, s, system))
        for s in splits
    }
    controls, checks = {}, {}
    for split, panel in panels.items():
        controls[split], checks[split] = panel.controls()
    info = {
        "groups": {s: p.info for s, p in panels.items()},
        "controls": controls,
        "checks": checks,
        "models": {},
        "trajectory_sha256": {},
    }
    if graph:
        symmetry_panel = by_size(data["symmetry"]["graph"])
        info.update(
            symmetry={},
            symmetry_reference=consistency(symmetry_panel, None, plan["graph"]["dt"]),
            symmetry_sizes=[len(x["q"]) for x in data["symmetry"]["graph"]],
        )
    prep = time.perf_counter() - start
    prediction = {}
    for method in conditions(plan)[system]:
        info["models"][method] = {}
        if graph:
            info["symmetry"][method] = {}
        for seed in plan["study"][stage]["seeds"]:
            key = f"{system}_{method}-{seed}"
            fit = training[key]
            by_step = {}
            history = {}
            raw = {}
            for tag, k in fit["meta"]["task"]["snapshots"].items():
                model = model_at(root, key, fit, tag)
                # The CPU match can pick the final step or coincide with an exposure prefix.
                for split in splits if tag == "last" else ("ood",):
                    table = by_step.setdefault(k, {})
                    if split not in table:
                        scores, paths = panels[split].evaluate(model)
                        table[split] = scores
                        raw[f"{k}_{split}"] = paths
                history[tag] = {s: v for s, v in table.items() if tag == "last" or s == "ood"}
                if graph and tag == "last":
                    info["symmetry"][method][str(seed)] = consistency(
                        symmetry_panel, model, plan["graph"]["dt"]
                    )
            info["models"][method][str(seed)] = history
            info["trajectory_sha256"][key] = {
                s: tensor_hash(*values.values()) for s, values in raw.items()
            }
            prediction[key] = raw
            memory_check()
    output = destination / f"{system}.pt"
    save(output, prediction)
    timing = {
        "elapsed_s": time.perf_counter() - start,
        "reference_elapsed_s": prep,
        "cpu_s": time.process_time() - cpu,
        "peak_process_bytes": memory_check(),
        "trajectory_file_sha256": file_sha(output),
    }
    return info, timing


def score(root: Path, lock: Path, destination: Path, *, resume=False):
    """Resolve all fitting commitments before accessing the test file."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan = configuration()
    stage, training = sealed(lock, root)
    spec = {
        "stage": stage,
        "lock_sha256": sha(read(lock / "lock.json")),
        "config_sha256": sha(plan),
    }
    if resume:
        if (destination / "summary.json").exists() or read(destination / "start.json") != spec:
            raise ValueError("finished or incompatible scoring run")
    else:
        destination.mkdir(exist_ok=False, parents=True)
        publish(destination / "start.json", spec)
    controls = development_controls(plan, locked(f"{stage}_development"))
    data = locked(f"{stage}_test")
    manifest = {**spec, "development": controls, "test_sha256": sha(data), "systems": {}}
    for system in conditions(plan):
        output = destination / f"{system}.json.gz"
        if output.is_file():
            item = read(output)
            if item["spec"] != spec or item["system"] != system:
                raise ValueError("mismatched partial score")
            require_hash(item["scores"], item["sha256"], system)
            if (
                file_sha(destination / f"{system}.pt")
                != item["runtime"]["trajectory_file_sha256"]
            ):
                raise ValueError("trajectory corruption")
        else:
            scores, runtime = evaluate_system(
                plan, stage, system, data, root, training, destination
            )
            item = {
                "spec": spec,
                "system": system,
                "scores": scores,
                "runtime": runtime,
                "sha256": sha(scores),
            }
            publish(output, item)
        manifest["systems"][system] = {"sha256": item["sha256"], **item["runtime"]}
        print(stage, system, item["sha256"], round(item["runtime"]["elapsed_s"], 2), flush=True)
    publish(destination / "summary.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    score(a.root, a.lock, a.destination, resume=a.resume)
