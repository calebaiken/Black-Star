"""First algebra inference and paired analysis. Variants remain nested in source groups."""

import ast
import math
import statistics
from collections import Counter, defaultdict

import numpy as np

from ..generalization.grading import coefficients
from ..geometry.records import publish
from . import algebra_infer as predict
from .algebra_data import BITS, SPLITS, VIEWS
from .analysis import paired, summarize, table
from .arithmetic import HEAD, margins

PRIMARY = {
    "A1": ("masked_shuffle", "raw_shuffle", "layout", "joint"),
    "A2": ("grammar_shuffle", "masked_shuffle", "layout", "joint"),
    "A3": ("tree_shuffle", "grammar_shuffle", "compose", "joint"),
    "A4": ("tree_shuffle", "grammar_shuffle", "layout", "joint"),
    "A5": ("masked_strict", "masked_shuffle", "layout", "joint"),
    "A6": ("small_strict", "small_shuffle", "layout", "equivalent"),
    "A7": ("multiply_crossed", "multiply_aligned", "scale", "absolute"),
    "A8": ("decrement_crossed", "decrement_aligned", "scale", "absolute"),
    "A9": ("decrement_degree", "decrement_crossed", "scale", "absolute"),
}


def jobs(locked):
    return ["tools", *map(str, locked.seeds)]


def _cases(test):
    return [
        (split, row, view)
        for split in SPLITS
        for row in test["algebra"][split]
        for view in row["views"]
    ]


def infer(locked, data, name):
    prompts = [v["prompt"] for _, _, v in _cases(data)] + list(predict.PROBES)
    if name == "tools":
        return predict.fixed(prompts)
    seed = int(name)
    units = {
        k: locked.model(k, seed)
        for k, j in locked.fits
        if j == seed and k.split("_")[0] in HEAD
    }
    records = {"before": {}, "last": {}}
    for snapshot, rows in records.items():
        for method, j in locked.fits:
            kind, order = method.split("_")
            if j != seed or kind in HEAD:
                continue
            model = locked.model(method, seed, snapshot)
            if kind == "small":
                rows[method] = predict.decode(prompts, model, locked.plan["decode_limit"])
            elif kind == "masked":
                baseline, grammar = predict.tag(prompts, model, kind, grammar=True)
                rows[method] = baseline
                rows["grammar_" + order] = grammar
            else:
                (rows[method],) = predict.tag(prompts, model, kind)
    # Parsing and formula control. Do not use the held-out label even for the true operands.
    records["last"]["exact_inputs"] = predict.parsed(prompts)
    for key, rows in records["last"].items():
        if key in (
            "raw_shuffle",
            "masked_shuffle",
            "tree_shuffle",
            "grammar_shuffle",
            "exact_inputs",
        ):
            predict.compose(rows, units)
    return {
        "readers": records,
        "arithmetic": {
            split: predict.primitives([r["x"] for r in rows], units, locked.controls)
            for split, rows in data["units"].items()
        },
    }


def _grade(row, view, response):
    text = response["text"]
    if text is None:
        return response["status"], None
    found = coefficients(text, view["name"], "real")
    if found is None:
        try:
            ast.parse(text, mode="eval")
        except (SyntaxError, ValueError, RecursionError):
            return "malformed", None
        return "unsupported_answer", None
    key = [[int(k), str(c)] for k, c in found if k.denominator == 1]
    if len(key) != len(found):
        return "unsupported_answer", None
    return ("equivalent" if key == row["derivative"] else "wrong"), found


def _fields(row, view, response):
    if "fields" not in response:
        return {}
    f = response["fields"]
    bits = BITS[row["family"]]
    roles = {
        "coefficient": f["coefficient"] == row["a"],
        "degree": f["degree"] == str(row["n"]),
        "offset": f["offset"] == str(row["b"]),
        "variable": f["variable"] == view["name"],
    }
    route = (response["shift"], response["product"]) == bits
    complete = all(roles.values())
    return {
        **roles,
        "operands": complete,
        "shift": response["shift"] == bits[0],
        "product": response["product"] == bits[1],
        "route": route,
        "joint": complete and route,
        **({"tags": response["tags"] == view["tags"]} if response["tags"] else {}),
    }


def _responses(records, name):
    if len(records) == 0:
        raise ValueError("missing predictions")
    if name != "exact_inputs":
        yield name, records
    for which in records[0].get("neural", {}):
        yield f"{name}_{which}", [r["neural"][which] for r in records]


def _score_cases(cases, name, answers, snapshot, seed, primary):
    result, diagnostics, scope = [], [], []
    probes = answers[len(cases) :]
    if len(probes) != len(predict.PROBES):
        raise ValueError("off-task sample changed")
    for text, prediction in zip(predict.PROBES, probes, strict=True):
        scope.append([seed, snapshot, name, text, prediction["status"], prediction["text"]])
    hits, failures, pairs = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    anchors = {}
    for (split, row, view), response in zip(cases, answers[: len(cases)], strict=True):
        status, poly = _grade(row, view, response)
        ok = status == "equivalent"
        metrics = {
            "exact": response["text"] == view["answer"],
            "equivalent": ok,
            "answered": response["text"] is not None,
            **_fields(row, view, response),
        }
        key = (split, view["kind"])
        hits[key].update(metrics)
        failures[key][status] += 1
        if view["kind"] == "anchor":
            anchors[row["group"]] = (ok, poly)
            if snapshot == "last":
                for q, (a, b, population, endpoint) in PRIMARY.items():
                    if split == population and name in (a, b):
                        primary[q][name, seed].append(int(metrics[endpoint]))
        else:
            earlier, original = anchors[row["group"]]
            pairs[key].update(
                {
                    "both": earlier and ok,
                    "gain": ok and not earlier,
                    "lost": earlier and not ok,
                    "same_graded_polynomial": poly is not None and poly == original,
                }
            )
    for (split, kind), counts in hits.items():
        status = failures[split, kind]
        n = sum(status.values())
        result.append(
            {
                "seed": seed,
                "snapshot": snapshot,
                "method": name,
                "split": split,
                "view": kind,
                "n": n,
                **{k: v / n for k, v in counts.items()},
                **{k: v / n for k, v in pairs[split, kind].items()},
            }
        )
        diagnostics.append([seed, snapshot, name, split, kind, dict(status)])
    return result, diagnostics, scope


def _unit_rows(test, raw, seed, primary):
    for split in ("transfer", "scale"):
        rows = test["units"][split]
        for name, values in raw[split].items():
            operation, method = name.split("_")
            if method in ("affine", "supplied", "integer") and seed != "first":
                continue
            if method not in ("affine", "supplied", "integer") and seed == "first":
                continue
            matches = []
            cells = defaultdict(list)
            for case, v in zip(rows, values["raw"], strict=True):
                target = case["y"][HEAD[operation]]
                score = margins(v, target)
                matches.append(score)
                a, n, _, _ = case["x"]
                cells[abs(a), abs(n)].append(score["absolute"])
            for q, (a, b, population, _) in PRIMARY.items():
                if split == population and name in (a, b):
                    # The two offsets and all eight sign combinations remain in each cell.
                    if not all(len(r) == 16 for r in cells.values()):
                        raise ValueError("incomplete signed group")
                    primary[q][name, seed] = [
                        [statistics.fmean(cells[u, v]) for v in sorted({n for _, n in cells})]
                        for u in sorted({c for c, _ in cells})
                    ]
            yield {
                "seed": seed,
                "split": split,
                "method": name,
                "n": len(matches),
                "mae": statistics.fmean(r["absolute"] for r in matches),
                "rmse": math.sqrt(statistics.fmean(r["squared"] for r in matches)),
                "bias": statistics.fmean(r["error"] for r in matches),
                "max_abs": max(r["absolute"] for r in matches),
                "mean_margin": statistics.fmean(r["margin"] for r in matches),
                "worst_margin": min(r["margin"] for r in matches),
                "nearest_boundary": min(r["half_distance"] for r in matches),
                "ties": sum(r["tie"] for r in matches),
                "rounded": statistics.fmean(r["rounded"] for r in matches),
                **(
                    {
                        "max_roundoff": max(map(abs, values["roundoff"])),
                        "integer_flips": sum(values["integer_flip"]),
                    }
                    if "roundoff" in values
                    else {}
                ),
            }


def _retention(fits, plan):
    for fit in fits:
        if "before" not in fit["snapshots"]:
            continue
        for family in plan["families"]:
            values = {i: row[family] for i, row in fit["curve"]}
            before, last = (fit["snapshots"][k] for k in ("before", "last"))
            peak = max(v for i, v in values.items() if i <= before)
            yield {
                "method": fit["name"],
                "seed": fit["seed"],
                "family": family,
                "peak": peak,
                "before": values[before],
                "after": values[last],
                "drop_before": peak - values[before],
                "drop_after": peak - values[last],
                "change": values[last] - values[before],
            }


def analyze(run, data, fits, fetch, output):
    cases = _cases(data)
    primary = {q: defaultdict(list) for q in PRIMARY}
    seeds = run.plan["stages"][run.stage]["seeds"]
    math_rows, failures, probes, units, weights = [], [], [], [], []
    for seed in ["tools", *seeds]:
        records = fetch(str(seed))
        if seed == "tools":
            methods = {"last": records}
        else:
            methods = records["readers"]
            primitives = records["arithmetic"]
            if seed == seeds[0]:
                units.extend(_unit_rows(data, primitives, "first", primary))
            units.extend(_unit_rows(data, primitives, seed, primary))
            weights.extend(
                {"seed": seed, "method": k, "values": v["coefficients"]}
                for k, v in primitives["scale"].items()
                if "coefficients" in v
            )
        for snapshot, items in methods.items():
            for name, answers in items.items():
                for method, rows in _responses(answers, name):
                    measured, failed, checks = _score_cases(
                        cases, method, rows, snapshot, seed, primary
                    )
                    math_rows.extend(measured)
                    failures.extend(failed)
                    probes.extend(checks)
    retention = list(_retention(fits, run.plan))
    publish(output / "readers.json.gz", math_rows)
    publish(output / "outcomes.json.gz", failures)
    publish(output / "scope.json.gz", probes)
    publish(output / "weights.json", weights)
    table(
        output / "reader_means.csv",
        summarize(math_rows, ("snapshot", "method", "split", "view")),
    )
    table(output / "arithmetic.csv", units)
    table(output / "arithmetic_means.csv", summarize(units, ("method", "split")))
    table(output / "retention.csv", retention)
    table(output / "retention_means.csv", summarize(retention, ("method", "family")))
    arms, contrasts = {}, {}
    for q, (a, b, population, endpoint) in PRIMARY.items():
        arms[q] = {k: [primary[q][k, i] for i in seeds] for k in (a, b)}
        diff = np.subtract(arms[q][a], arms[q][b])
        strata = None
        if population != "scale":
            strata = [row["family"] for row in data["algebra"][population]]
            if diff.shape != (len(seeds), len(strata)):
                raise ValueError("missing primary reader predictions")
        elif diff.shape != (len(seeds), 12, 4):
            raise ValueError("wrong primitive count")
        contrasts[q] = {
            "first": a,
            "second": b,
            "population": population,
            "endpoint": endpoint,
            "first_mean": float(np.mean(arms[q][a])),
            "second_mean": float(np.mean(arms[q][b])),
            **paired(
                diff, seeds, run.plan["bootstrap"], higher=population != "scale", strata=strata
            ),
        }
    publish(output / "primary.json.gz", arms)
    return {
        "primary": contrasts,
        "seeds": seeds,
        "groups": len(cases) // len(VIEWS),
        "views": len(cases),
        "derivative_outputs": sum(r["n"] for r in math_rows),
        "off_task_outputs": len(probes),
        "primitive_outputs": sum(r["n"] for r in units),
    }
