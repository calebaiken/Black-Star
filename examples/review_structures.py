"""Numerical checks on the atlas comparison and exact independent checks on proof logs."""

import ast
import itertools
from pathlib import Path

import numpy as np

from .composition_checks import close, identical, recount, table
from .regrade_algebra import correct
from .regrade_physics import decode
from .repeat_composition import RESULTS, digest, read, require


def _normal(text):
    """Independent check of the expansion goal for the integer-only evaluation subset."""
    tree = ast.parse(text, mode="eval")

    def visit(node, product=False):
        if isinstance(node, (ast.Constant, ast.Name, ast.UnaryOp)):
            return True
        a, b = node.left, node.right
        if isinstance(node.op, ast.Pow):
            return isinstance(a, ast.Name) and ast.dump(b) == ast.dump(ast.Constant(value=2))

        def literal(term):
            if isinstance(term, ast.Constant):
                return term.value
            if isinstance(term, ast.UnaryOp) and isinstance(term.op, ast.USub):
                return -literal(term.operand)
            return None

        m, n = literal(a), literal(b)
        if m is not None and n is not None:
            return False
        mult = isinstance(node.op, ast.Mult)
        if mult:
            if m in (0, 1) or n in (0, 1):
                return False
        elif (
            product
            or n == 0
            or (m == 0 and isinstance(node.op, ast.Add))
            or (isinstance(node.op, ast.Sub) and ast.dump(a) == ast.dump(b))
        ):
            return False
        return visit(a, mult) and visit(b, mult)

    return visit(tree.body)


def proof_checks(root, analysis, test, plan, seeds):
    traces = read(root / "traces.json.gz")
    manifest = read(root / "inference.json")
    samples = {}
    total = checked = accepted = 0
    for key, paths in traces.items():
        identical(digest(paths), manifest[key]["outputs_sha256"], "trace commitment")
        samples[key] = []
        for proof, case in zip(paths, test, strict=True):
            ref = tuple((int(k), c) for k, c in case["reference"])
            initial = proof["source"]
            var = case["symbol"]
            require(
                initial == case["source"] and correct(initial, var, ref), "different proof task"
            )
            identical(proof["context"]["symbols"], {var: "1"}, "symbol")
            identical(proof["limits"], analysis["limits"], "budget")
            require(0 < proof["nodes"] <= proof["limits"]["nodes"], "node budget")
            events = proof["attempts"]
            require(len(events) == proof["calls"] <= proof["limits"]["calls"], "call budget")
            reached = {initial}
            for event in events:
                step = event["step"]
                report = event["report"]
                require(step["previous"] in reached and step["claim"] == "equivalent", "chain")
                if report["outcome"] == "VERIFIED":
                    require(event["legal"] and not report["obligations"], "unjustified move")
                    require(
                        report["assumptions"] == ["real", "principal branch"], "domain drift"
                    )
                    require(
                        correct(step["result"], var, ref), "step differs from source polynomial"
                    )
                    reached.add(step["result"])
                    checked += 1
            ok = proof["outcome"] == "VERIFIED"
            if ok:
                endpoint = initial
                for index in proof["path"]:
                    entry = events[index]
                    identical(entry["step"]["previous"], endpoint, "parent")
                    identical(entry["report"]["outcome"], "VERIFIED", "edge outcome")
                    endpoint = entry["step"]["result"]
                identical(endpoint, proof["result"], "terminal")
                require(proof["path"] and _normal(endpoint), "failed to attain target form")
            else:
                require(proof["result"] is None and proof["obligations"], "missing abstention")
            samples[key].append(int(ok))
            total += len(events)
            accepted += ok
    identical(total, analysis["sentinel_calls"], "SENTINEL calls")
    identical(accepted, analysis["verified"], "solved")
    identical(checked, total - analysis["failed_calls"], "accepted moves")
    for q, summary in analysis["primary"].items():
        baseline = samples[summary["second"]]
        arms = {
            "learned": [samples[str(i)] for i in seeds],
            summary["second"]: [baseline] * len(seeds),
        }
        recount(q, summary, seeds, plan, arms, [case["family"] for case in test])


def raw_proof(data, jobs, root, analysis, config):
    traces = read(root / "traces.json.gz")
    for name, items in jobs:
        identical(items, traces.pop(name), "private and public attempts")
    require(not traces, "missing output jobs")
    return f"All {analysis['sentinel_calls']} proof checks accounted for"


def manifold_checks(stage, archive=None):
    base = RESULTS / "manifold"
    config = read(Path("configs/composition_manifold.json"))
    spec = config["stages"][stage]
    index = read(base / "design/index.json")
    data = read(base / "design" / f"{stage}.json.gz")
    identical(digest(config), index["config_sha256"], "manifold plan")
    identical(digest(data), index["records"][stage], "manifold cases")
    analysis = read(base / stage / "analysis.json")
    identical(analysis["design_sha256"], digest(index), "manifest")
    rows = table(base / stage / "paths.csv")
    scores = {}
    columns = {"dimension", "seed", "steps", "chart_switches"}
    for row in rows:
        key = f"{row['key']}/{row['steps']}/{row['method']}"
        values = {}
        for field, text in row.items():
            if field == "cpu_s":
                continue
            if field in ("key", "method"):
                values[field] = text
            elif field in columns:
                values[field] = int(text)
            else:
                values[field] = float(text) if text else None
        require(key not in scores, "duplicate trajectory")
        scores[key] = values
    identical(digest(list(scores.values())), analysis["score_sha256"], "trajectory summaries")
    identical(len(rows), analysis["paths"], "path count")
    identical(len(data["inputs"]), analysis["inputs"], "independent inputs")
    collection = {
        (item["key"], s, m)
        for item in data["inputs"]
        for s in config["steps"]
        for m in config["methods"]
    }
    identical(set(scores), {f"{k}/{s}/{m}" for k, s, m in collection}, "grid")
    for key, record in analysis["primary"].items():
        means = []
        for i in spec["seeds"]:
            means.append(
                [
                    np.mean(
                        [
                            r["nrmse"]
                            for r in scores.values()
                            if r["seed"] == i
                            and r["method"] == name
                            and r["steps"] == config["primary_steps"]
                        ]
                    )
                    for name in (record["first"], record["second"])
                ]
            )
        a, b = np.asarray(means).T
        delta = a - b
        close(
            [a.mean(), b.mean(), delta.mean()],
            [record["first_mean"], record["second_mean"], record["mean"]],
            key,
        )
        close(delta, [record["seed_differences"][str(i)] for i in spec["seeds"]], key)
        dist = [sum(vals) / len(vals) for vals in itertools.product(delta, repeat=len(delta))]
        close(np.percentile(dist, [2.5, 97.5]), record["interval"], key)
    if archive:
        paths = read(archive / "manifold" / f"{stage}.json.gz")
        identical(digest(paths), analysis["paths_sha256"], "raw geodesics")
        for case, label in zip(data["inputs"], data["labels"], strict=True):
            source = case["source"]
            r = source["radius"]
            omega = np.linalg.norm(source["v"]) / r
            for count in config["steps"]:
                truth = decode(label["states"])[:: max(config["steps"]) // count]
                for method in config["methods"]:
                    key = f"{case['key']}/{count}/{method}"
                    series = decode(paths.pop(key))
                    x, v = np.hsplit(series, 2)
                    close(series[0], truth[0], "base point")
                    rel = np.sqrt(
                        np.mean((series[1:] - truth[1:]) ** 2) / np.mean(truth[1:] ** 2)
                    )
                    close(rel, scores[key]["nrmse"], "path error")
                    close(
                        np.max(abs(np.linalg.norm(x, axis=1) / r - 1)),
                        scores[key]["radial_max"],
                    )
                    close(np.max(np.abs((x * v).sum(1))) / r**2, scores[key]["tangency_max"])
                    speed = np.linalg.norm(v, axis=1)
                    close(
                        np.mean(abs(speed[1:] ** 2 - speed[0] ** 2)) / 2,
                        scores[key]["energy_drift"],
                    )
                    if method == "project":
                        t = np.arange(count + 1) * (config["duration"] * omega / count) ** 2
                        close(speed / speed[0], 1 / np.sqrt(1 + t), "projection speed loss")
        require(not paths, "untracked raw path")
    print(f"manifold {stage} · {len(rows)} paths across {analysis['inputs']} orbits")


def locality_checks(root, analysis, test, plan, seeds):
    rows = read(root / "trials.json.gz")
    groups = sum(map(len, test.values()))
    identical(len(rows), analysis["attempts"], "reading count")
    identical(groups, analysis["groups"], "reading groups")
    results = {(r["method"], r["seed"], r["group"]): r for r in rows}
    identical(len(results), len(rows), "unique readings")
    for q, stat in analysis["primary"].items():
        panel = test[stat["population"]]
        arms = {
            k: [
                [results[k, seed, r["group"]][stat["endpoint"]] for r in panel]
                for seed in seeds
            ]
            for k in (stat["first"], stat["second"])
        }
        recount(q, stat, seeds, plan, arms, [tuple(r["template"]) for r in panel])


def raw_locality(data, jobs, root, analysis, config):
    rows = read(root / "trials.json.gz")
    remaining = {(r["method"], r["seed"], r["group"]): r for r in rows}
    for job, values in jobs:
        name, seed = job.split("-")
        for split, items in data.items():
            for label, prediction in zip(items, values[split], strict=True):
                row = remaining.pop((name, int(seed), label["group"]))
                parsed = ast.parse(label["prompt"][5:], mode="eval").body
                (power,) = (
                    x
                    for x in ast.walk(parsed)
                    if isinstance(x, ast.BinOp) and isinstance(x.op, ast.Pow)
                )
                # In this grammar only the shift introduces a numeric leaf inside the base.
                s = int(any(isinstance(x, ast.Constant) for x in ast.walk(power.left)))
                identical(s, label["shift"], "inner offset")
                ops = prediction["fields"] == label["fields"]
                route = prediction["shift"] == s and prediction["product"] == label["product"]
                identical(row["operands"], int(ops), "fields")
                identical(row["route"], int(route), "route")
                identical(row["joint"], int(ops and route), "joint")
                identical(row["shift"], int(prediction["shift"] == s), "shift recognition")
    require(not remaining, "missing raw readings")
    return f"Checked {len(rows)} readings against supplied sources"
