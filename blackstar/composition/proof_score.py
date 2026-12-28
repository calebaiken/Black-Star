"""Fixed-budget proof search and separate endpoint grading."""

from collections import Counter
from dataclasses import asdict

import numpy as np

from ..generalization.partition import sha
from ..geometry.records import publish
from .analysis import paired, summarize, table
from .derivations import Limits, context, moves, normal, search
from .expressions import parse
from .proof_data import canonical

PRIMARY = {"D1": "outer", "D2": "inner", "D3": "compact"}


def jobs(locked):
    return [*locked.plan["controls"], *map(str, locked.seeds)]


def predict(sources, method, limits, rank=None):
    """Search receives no test keys, family labels, target expressions or reference scores."""
    return [search(text, method, limits, rank=rank).record() for text in sources]


def infer(locked, data, name):
    deterministic = name in locked.plan["controls"]
    policy = None if deterministic else locked.model("policy", int(name))
    return predict(
        [r["source"] for r in data],
        name if deterministic else "learned",
        Limits(**locked.plan["limits"]),
        None if policy is None else policy.rank,
    )


def inspect_trace(trial, row, method, limits):
    """Check path connectivity and every local provenance record. No new verifier calls."""
    initial = parse(row["source"])
    domain = context(initial)
    events = trial["attempts"]
    if (
        trial["source"] != initial.render()
        or trial["method"] != method
        or trial["limits"] != limits
        or trial["calls"] != len(events)
        or not 0 < len(events) <= limits["calls"]
        or not 0 < trial["nodes"] <= limits["nodes"]
        or sha(trial["context"]) != sha(asdict(domain))
    ):
        raise ValueError("wrong search record")
    failures = Counter()
    opened = {initial.render()}
    admitted = set()
    for i, event in enumerate(events):
        step = event["step"]
        report = event["report"]
        previous = step["previous"]
        after = step["result"]
        if previous not in opened or step["transformation"] != "identity":
            raise ValueError("disconnected move")
        options = moves(parse(previous))
        legal = any(
            m.rule == event["rule"]
            and list(m.address) == list(event["address"])
            and m.result.render() == after
            for m in options
        )
        expected = f"axiom-poly-1 {event['rule']} at {tuple(event['address'])}"
        if (
            not legal
            or not event["legal"]
            or step["justification"] != expected
            or step["claim"] != "equivalent"
            or report["version"] != "sentinel-3"
            or any(type(j) is not int for j in event["address"])
        ):
            raise ValueError("illegal move")
        if report["outcome"] == "VERIFIED" and not report["obligations"]:
            opened.add(after)
            admitted.add(i)
        else:
            failures[report["outcome"]] += 1
    if failures != trial["failures"]:
        raise ValueError("failure count mismatch")
    final = initial.render()
    for i in trial["path"]:
        if type(i) is not int or i not in admitted or events[i]["step"]["previous"] != final:
            raise ValueError("unverified proof path")
        final = events[i]["step"]["result"]
    success = trial["outcome"] == "VERIFIED"
    if success:
        # Separate reference comparison after all searches have finished.
        if (
            not trial["path"]
            or final != trial["result"]
            or trial["obligations"]
            or not normal(parse(final))
            or canonical(final, row["symbol"]) != tuple(map(tuple, row["reference"]))
        ):
            raise ValueError("invalid solved claim")
    elif (
        trial["outcome"] != "INCONCLUSIVE"
        or trial["result"] is not None
        or trial["path"]
        or not trial["obligations"]
    ):
        raise ValueError("unexpected problem status")
    return {
        "success": int(success),
        **{f"within_{k}": int(success and len(events) <= k) for k in (4, 6, 8)},
        "nodes": trial["nodes"],
        "calls": len(events),
        "candidates": trial["candidates"],
        "failed_calls": sum(failures.values()),
        "length": len(trial["path"]) if success else None,
        "node_stop": int(trial["reason"] == "node budget exhausted"),
        "call_stop": int(trial["reason"] == "verification budget exhausted"),
    }


def analyze(run, data, fits, fetch, output):
    if run.plan["controls"] != list(PRIMARY.values()):
        raise ValueError("unexpected controls")
    seeds = run.plan["stages"][run.stage]["seeds"]
    goals = [row["family"] for row in data]
    samples = {}
    cases = []
    all_traces = {}
    for name in [*run.plan["controls"], *map(str, seeds)]:
        traces = fetch(name)
        method, seed = ("learned", int(name)) if name.isdigit() else (name, "control")
        all_traces[name] = traces
        samples[name] = []
        for trial, row in zip(traces, data, strict=True):
            values = inspect_trace(trial, row, method, run.plan["limits"])
            cases.append(
                {
                    "method": method,
                    "seed": seed,
                    "group": row["id"],
                    "family": row["family"],
                    **values,
                }
            )
            samples[name].append(values["success"])
    publish(output / "traces.json.gz", all_traces)
    table(output / "attempts.csv", cases)
    for keys, filename in (
        (("method", "seed", "family"), "per_family"),
        (("method", "seed"), "per_seed"),
        (("method",), "means"),
    ):
        table(output / (filename + ".csv"), summarize(cases, keys))

    learned = np.array([samples[str(i)] for i in seeds])
    primary = {}
    for q, control in PRIMARY.items():
        baseline = np.array(samples[control])
        primary[q] = {
            "first": "learned",
            "second": control,
            "population": "all",
            "endpoint": "success",
            "first_mean": float(learned.mean()),
            "second_mean": float(baseline.mean()),
            **paired(
                learned - baseline, seeds, run.plan["bootstrap"], higher=True, strata=goals
            ),
        }
    return {
        "primary": primary,
        "seeds": seeds,
        "groups": len(data),
        "limits": run.plan["limits"],
        "searches": len(cases),
        "verified": sum(r["success"] for r in cases),
        "sentinel_calls": sum(r["calls"] for r in cases),
        "failed_calls": sum(r["failed_calls"] for r in cases),
        "node_exhausted": sum(r["node_stop"] for r in cases),
        "call_exhausted": sum(r["call_stop"] for r in cases),
    }
