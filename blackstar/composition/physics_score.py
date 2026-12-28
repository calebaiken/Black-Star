"""First mechanical trajectories and paired scores with three distinct effort budgets."""

import math
import statistics
from collections import defaultdict

import numpy as np

from ..geometry.records import publish
from .analysis import paired, summarize, table
from .physics_data import CLOCKS, blocks, clock_input, decode_array, encode_array, graph_input
from .physics_infer import (
    clock_metrics,
    clock_rollout,
    graph_metrics,
    graph_rollout,
    numbers,
    symmetry,
)
from .witness import escape_witness

PRIMARY = {
    "B1": ("force_tail", "force_bounded", "scale", "state_nrmse"),
    "B2": ("force_hybrid", "force_augmented", "scale", "state_nrmse"),
    "B3": ("force_polynomial", "force_hybrid", "scale", "state_nrmse"),
    "B4": ("rollout_hybrid", "force_hybrid", "scale", "state_nrmse"),
    "B5": ("unit_derivative", "unit_energy", "scale", "rate_error"),
    "B6": ("unit_multi", "unit_short", "scale", "circular_mse"),
    "B7": ("variable_frequency", "variable_derivative", "frequency", "rate_error"),
    "B8": ("variable_context", "variable_frequency", "joint", "rate_error"),
    "B9": ("graph_potential", "graph_message", "law", "state_nrmse"),
    "B10": ("graph_symmetric", "graph_directed", "scale", "state_nrmse"),
    "B11": ("graph_potential", "graph_symmetric", "star", "state_nrmse"),
}


def _jobs(cells):
    return [f"{s}-controls" for s in (*CLOCKS, "graph")] + [f"{k}-{i}" for k, i in cells]


def jobs(locked):
    return _jobs(locked.run.cells)


def _clock(system, section, options, length, method, witness):
    start, k = clock_input(section["inputs"], system)
    h = options["dt"]
    path, metrics, calls = clock_rollout(system, start, k, h, length, **method)
    metrics.update(
        clock_metrics(
            system,
            path,
            decode_array(section["targets"]["states"]),
            k,
            h,
            options["excursion"],
            **method,
        )
    )
    return {
        "paths": [encode_array(path)],
        "metrics": numbers(metrics),
        "evaluations": calls,
        **({"witness": escape_witness(method["net"], path, h)} if witness else {}),
    }


def _graph(section, options, length, net, control, symmetry_only):
    h = options["dt"]
    views = defaultdict(lambda: defaultdict(list))
    scores = defaultdict(list)
    paths = []
    evaluations = 0
    for n, _, rows in blocks(section["inputs"]):
        batch, alpha = graph_input(rows)
        if symmetry_only:
            for label, metrics in symmetry(batch, alpha, h, net).items():
                for key, values in metrics.items():
                    views[label][key].extend(values)
            continue
        law = rows[0]["law"]
        path, metrics, calls = graph_rollout(
            batch,
            alpha,
            h,
            length,
            net=net,
            law=law if net is None else None,
            subdivisions=2 if control == "half" else 1,
        )
        evaluations += calls
        labels = section["targets"][str(n)]
        metrics.update(
            graph_metrics(
                batch,
                alpha,
                path,
                decode_array(labels["states"]),
                law,
                net=net,
                paired=decode_array(labels["paired"]) if "paired" in labels else None,
            )
        )
        paths.append(encode_array(path))
        for key, values in numbers(metrics).items():
            scores[key].extend(values)
    if symmetry_only:
        return {"symmetry": views}
    return {"paths": paths, "metrics": scores, "evaluations": evaluations}


def infer(locked, data, name):
    method, label = name.split("-")
    controls = label == "controls"
    if controls:
        system = method
        variants = {"verlet": [], "half": []}
        if system in ("unit", "variable"):
            variants.update(rotation=[], slope=[], stationary=[])
    else:
        seed = int(label)
        record = locked.fits[method, seed]
        system = record["extra"]["system"]
        variants = defaultdict(list)
        # Evaluate identical snapshots only once, then assign every registered role.
        for role, step in record["snapshots"].items():
            variants[str(step)].append(role)
    plan = locked.plan
    options = plan["network" if system == "graph" else "clock"]
    length = plan["stages"][locked.stage].get("horizon", options["horizon"])
    output = {}
    for variant, roles in variants.items():
        net = None if controls else locked.model(method, seed, roles[0])
        panels = {}
        for split, section in data[system].items():
            if system == "graph":
                panels[split] = _graph(
                    section, options, length, net, variant, split == "symmetry"
                )
            else:
                params = {"net": net} if net is not None else {"control": variant}
                if variant == "slope":
                    params["slope"] = locked.controls[system]["slope"]
                witness = (
                    method in ("force_bounded", "rollout_bounded")
                    and "last" in roles
                    and split == "scale"
                )
                panels[split] = _clock(system, section, options, length, params, witness)
        extra = {}
        if net is not None and system == "duffing" and net.envelope() is not None:
            b, c = net.envelope()
            extra = {"quartic": float(b.detach()), "correction_bound": float(c.detach())}
            if net.kind in ("hybrid", "polynomial"):
                poly = net.potential if net.kind == "polynomial" else net.potential.polynomial
                extra["quadratic"] = float(poly.coefficients[0].detach())
        output[variant] = {"panels": panels, "roles": roles, "parameters": extra}
    return {"system": system, "variants": output}


def _means(metrics, count):
    output = {}
    for k, arr in metrics.items():
        if len(arr) != count:
            raise ValueError("incorrect number of test views")
        valid = [v for v in arr if v is not None]
        if len(valid) != count and k not in (
            "phase_drift",
            "absolute_drift",
            "frequency_error",
        ):
            raise ArithmeticError("unresolved trajectory diagnostic")
        output[k] = statistics.fmean(valid) if valid else None
        if k in ("true_energy_drift", "peak_q", "symplectic_defect", "reversibility_rmse"):
            output[k + "_max"] = max(valid)
        if k == "true_energy_drift":
            output[k + "_p95"] = float(np.quantile(valid, 0.95))
    return output


def _contrast(question, data, series, run, role):
    a, b, split, metric = PRIMARY[question]
    system = a.split("_")[0]
    if system in ("force", "rollout"):
        system = "duffing"
    inputs = data[system][split]["inputs"]
    if system == "graph":
        strata = [(len(r["q"]), r["topology"], r["alpha2"]) for r in inputs]
    else:
        strata = [r["k"] for r in inputs]
    seeds = run.plan["stages"][run.stage]["seeds"]

    def arm(method):
        samples = [series[method, i, role, split][metric] for i in seeds]
        x = np.asarray(samples, dtype=float)
        width = 1 if system == "graph" else 4
        if x.shape != (len(seeds), len(inputs) * width):
            raise ValueError("trial count mismatch")
        return x.reshape(len(seeds), len(inputs), width).mean(-1)

    f, s = arm(a), arm(b)
    return {
        "first": a,
        "second": b,
        "population": split,
        "endpoint": metric,
        "budget": role,
        "first_mean": float(f.mean()),
        "second_mean": float(s.mean()),
        **paired(f - s, seeds, run.plan["bootstrap"], higher=False, strata=strata),
    }


def _costs(fits):
    for fit in fits:
        for role, steps in fit["snapshots"].items():
            n = steps * fit["settings"]["batch"]
            yield {
                "seed": fit["seed"],
                "system": fit["extra"]["system"],
                "method": fit["name"],
                "budget": role,
                "parameters": fit["parameters"],
                "updates": steps,
                "presentations": n,
                "force_evaluations": n * fit["extra"]["force_calls_per_start"],
                "rate_network_calls": n * fit["extra"]["rate_net_calls_per_start"],
                "update_cpu_s": fit["snapshot_cpu_s"][role],
                "peak_bytes_full_fit": fit["peak_bytes"],
            }


def analyze(run, data, fits, fetch, output):
    costs = list(_costs(fits))
    table(output / "budgets.csv", costs)
    table(output / "budget_means.csv", summarize(costs, ("system", "method", "budget")))
    rows, symmetry_rows = [], []
    witnesses, samples, series = {}, {}, {}
    gates = defaultdict(float)
    count = calls = 0
    for job in _jobs(run.cells):
        raw = fetch(job)
        system = raw["system"]
        name, seed = job.split("-")
        classical = seed == "controls"
        if not classical:
            seed = int(seed)
        for key, variant in raw["variants"].items():
            method = key if classical else name
            roles = variant["roles"] or ["control"]
            header = {"system": system, "method": method, "seed": seed}
            saved = {"roles": roles, "parameters": variant["parameters"], "panels": {}}
            samples[job + "/" + key] = saved
            for split, panel in variant["panels"].items():
                saved["panels"][split] = {
                    k: v for k, v in panel.items() if k not in ("paths", "witness")
                }
                n = len(data[system][split]["inputs"]) * (1 if system == "graph" else 4)
                if split == "symmetry":
                    for transform, values in panel["symmetry"].items():
                        if any(len(v) != n or None in v for v in values.values()):
                            raise ValueError("wrong symmetry denominator")
                        maxima = {k: max(v) for k, v in values.items()}
                        if method != "graph_message":
                            for k, v in maxima.items():
                                gates[k] = max(gates[k], v)
                        for role in roles:
                            symmetry_rows.append(
                                {
                                    **header,
                                    "budget": role,
                                    "transform": transform,
                                    "n": n,
                                    **maxima,
                                }
                            )
                    continue
                if "witness" in panel:
                    witnesses[job] = panel["witness"]
                metrics = panel["metrics"]
                values = _means(metrics, n)
                if "two_law_mean_rmse" in metrics and any(
                    x + 1e-12 < bound
                    for x, bound in zip(
                        metrics["two_law_mean_rmse"], metrics["ambiguity_bound"], strict=True
                    )
                ):
                    raise ArithmeticError("identical-input lower bound violated")
                count += n
                calls += panel["evaluations"]
                for k in ("symplectic_defect", "reversibility_rmse"):
                    if k == "symplectic_defect" and method in (
                        "graph_message",
                        "graph_directed",
                        "graph_symmetric",
                    ):
                        continue
                    gates[k] = max(gates[k], max(metrics[k]))
                for role in roles:
                    rows.append(
                        {
                            **header,
                            "budget": role,
                            "split": split,
                            "n": n,
                            "rollout_calls": panel["evaluations"],
                            **values,
                        }
                    )
                    if not classical:
                        series[method, seed, role, split] = metrics
    seeds = run.plan["stages"][run.stage]["seeds"]
    if len(witnesses) != len(seeds) * 2:
        raise ValueError("missing escape attempts")
    publish(output / "witnesses.json", witnesses)
    publish(output / "trajectories.json.gz", samples)
    table(output / "symmetry.csv", symmetry_rows)
    table(output / "per_seed.csv", rows)
    table(output / "means.csv", summarize(rows, ("system", "method", "budget", "split")))
    primary, sensitivity = {}, {}
    for q in PRIMARY:
        primary[q] = _contrast(q, data, series, run, "equal_forces" if q == "B4" else "last")
        if run.stage == "confirm":
            sensitivity[q] = _contrast(q, data, series, run, "cpu")
    sensitivity["B4_equal_updates"] = _contrast("B4", data, series, run, "last")
    return {
        "primary": primary,
        "sensitivity": sensitivity,
        "seeds": seeds,
        "trajectories_excluding_aliases": count,
        "rollout_evaluations": calls,
        "applicable_maxima": dict(gates),
        "all_numerical_screens_pass": all(
            math.isfinite(x) and x <= 1e-10 for x in gates.values()
        ),
    }
