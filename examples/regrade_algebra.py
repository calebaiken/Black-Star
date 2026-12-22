"""Second calculation of derivative validity with forward duals at unisolvent points.

No solver, grader or expression library is imported. Only finite, real polynomials at a
bounded degree are eligible. A refusal by this narrower audit makes no truth claim.
"""

import ast
import math
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache

import numpy as np

from .repeat_composition import read, require
from .review_composition import close, identical, table


def _dual(node, name, x, depth=0):
    """Return f(x), f'(x), upper degree bound, all exact. No function calls or names."""
    if depth > 16:
        raise ValueError
    if isinstance(node, ast.Name) and node.id == name:
        return F(x), F(1), 1
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10**9:
        return F(node.value), F(0), 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        u, du, a = _dual(node.operand, name, x, depth + 1)
        return (-u, -du, a) if isinstance(node.op, ast.USub) else (u, du, a)
    if not isinstance(node, ast.BinOp):
        raise TypeError
    u, du, a = _dual(node.left, name, x, depth + 1)
    v, dv, b = _dual(node.right, name, x, depth + 1)
    if isinstance(node.op, ast.Add):
        result = u + v, du + dv, max(a, b)
    elif isinstance(node.op, ast.Sub):
        result = u - v, du - dv, max(a, b)
    elif isinstance(node.op, ast.Mult):
        result = u * v, u * dv + v * du, a + b
    elif isinstance(node.op, ast.Div) and b == 0 and v:
        result = u / v, du / v, a
    elif isinstance(node.op, ast.Pow) and not b and v.denominator == 1 and 1 <= v <= 24:
        result = u ** int(v), v * u ** (int(v) - 1) * du, a * int(v)
    else:
        raise ValueError
    if result[2] > 64 or any(
        max(c.numerator.bit_length(), c.denominator.bit_length()) > 1024 for c in result[:2]
    ):
        raise ValueError
    return result


def _parse(text):
    if not text or len(text) > 256 or not text.isascii() or any(i in text for i in "#\\\r\n"):
        raise ValueError
    root = ast.parse(text.strip(), mode="eval").body
    if sum(1 for _ in ast.walk(root)) > 96:
        raise ValueError
    return root


def _value(poly, x):
    return sum(F(c) * x**n for n, c in poly)


def label(row, view):
    expr = _parse(view["prompt"][5:])
    grade = _parse(view["answer"])
    var = view["name"]
    degree = max(_dual(expr, var, 0)[2], _dual(grade, var, 0)[2], row["polynomial"][0][0])
    for x in range(degree + 1):
        y, dy, _ = _dual(expr, var, x)
        identical(y, _value(row["polynomial"], x), "source")
        identical(dy, _value(row["derivative"], x), "derivative")
        identical(dy, _dual(grade, var, x)[0], "answer")


@lru_cache(maxsize=32768)
def correct(text, var, reference):
    try:
        node = _parse(text)
        degree = max(reference[0][0], _dual(node, var, 0)[2])
        return all(_dual(node, var, x)[0] == _value(reference, x) for x in range(degree + 1))
    except (TypeError, SyntaxError, ValueError, ArithmeticError, RecursionError):
        return False


def primitives(test, seed, records, supplied, grid, offset):
    checked = 0
    for split, examples in test.items():
        x = np.asarray([r["x"] for r in examples])
        for method, record in records[split].items():
            learned = "coefficients" in record
            if not learned and offset:
                continue
            row = supplied[seed if learned else "first", split, method]
            op, mode = method.split("_")
            a, n = x.T[:2]
            target = a * n if op == "multiply" else n - 1
            raw = np.asarray(record["raw"])
            close(
                target, [r["y"][int(op == "decrement")] for r in examples], "primitive labels"
            )
            err = raw - target
            mag = np.abs(err)
            rounded = np.rint(raw)
            half = np.abs(raw - rounded)
            fields = {
                "mae": mag.mean(),
                "rmse": np.linalg.norm(err) / math.sqrt(len(err)),
                "bias": err.mean(),
                "max_abs": mag.max(),
                "mean_margin": 0.5 - mag.mean(),
                "worst_margin": 0.5 - mag.max(),
                "nearest_boundary": 0.5 - half.max(),
                "ties": np.sum(half == 0.5),
                "rounded": np.mean(rounded == target),
            }
            if learned:
                w = list(map(F, record["coefficients"]))
                idx = {"degree": (1, 3), "factors": (0, 1)}.get(mode, range(4))
                # Evaluate the affine or gated product from its actual binary coefficients.
                result = []
                for case in examples:
                    values = case["x"]
                    if op == "multiply":
                        y = math.prod(w[j] * values[j] + (1 - w[j]) for j in idx)
                    else:
                        y = sum(w[j] * values[j] for j in idx)
                    result.append(y)
                roundoff = [float(F(v) - r) for v, r in zip(raw, result, strict=True)]
                equal = [int(round(r) != v) for r, v in zip(result, rounded, strict=True)]
                identical(roundoff, record["roundoff"], "arithmetic roundoff")
                identical(equal, record["integer_flip"], "integer flips")
                fields.update(max_roundoff=max(map(abs, roundoff)), integer_flips=sum(equal))
            for name, value in fields.items():
                close(value, float(row[name]), f"{seed}/{method}/{name}", tol=1e-8)
            if split == "scale":
                for arms in grid.values():
                    if method not in arms:
                        continue
                    cells = []
                    for u in np.unique(abs(a)):
                        cells.append(
                            [
                                mag[(abs(a) == u) & (abs(n) == v)].mean()
                                for v in np.unique(abs(n))
                            ]
                        )
                    close(cells, arms[method][offset], method)
            checked += len(examples)
    return checked


def responses(answers):
    for method, trials in answers.items():
        if method != "exact_inputs":
            yield method, trials
        for suffix in trials[0].get("neural", {}):
            yield method + "_" + suffix, [t["neural"][suffix] for t in trials]


def regrade(data, jobs, root, analysis, config):
    reports = analysis["primary"]
    grid = read(root / "primary.json.gz")
    rows = {
        (r["seed"], r["snapshot"], r["method"], r["split"], r["view"]): r
        for r in read(root / "readers.json.gz")
    }
    supplied = {(r["seed"], r["split"], r["method"]): r for r in table(root / "arithmetic.csv")}
    cases = []
    for split in ("layout", "negative", "magnitude", "degree", "rational", "compose"):
        for row in data["algebra"][split]:
            for view in row["views"]:
                label(row, view)
                cases.append((split, row, view))
    count = accepted = units = 0
    for job, outputs in jobs:
        if job == "tools":
            seed, values, offset = job, {"last": outputs}, None
        else:
            seed, values = int(job), outputs["readers"]
            offset = analysis["seeds"].index(seed)
            units += primitives(
                data["units"], job, outputs["arithmetic"], supplied, grid, offset
            )
        for when, predictions in values.items():
            for method, trials in responses(predictions):
                hits, attempts, joint = Counter(), Counter(), Counter()
                scores = defaultdict(list)
                for (split, row, view), trial in zip(cases, trials[: len(cases)], strict=True):
                    name = view["name"]
                    reference = tuple(map(tuple, row["derivative"]))
                    ok = correct(trial["text"], name, reference)
                    key = seed, when, method, split, view["kind"]
                    hits[key] += int(ok)
                    attempts[key] += 1
                    accepted += ok
                    count += 1
                    full = False
                    if "fields" in trial:
                        family = row["family"]
                        full = (
                            trial["fields"]
                            == {
                                "coefficient": row["a"],
                                "degree": str(row["n"]),
                                "offset": str(row["b"]),
                                "variable": name,
                            }
                            and trial["shift"] == (family in ("shift", "composition"))
                            and trial["product"] == (family in ("product", "composition"))
                        )
                        joint[key] += int(full)
                    if when == "last" and view["kind"] == "anchor":
                        for q, contrast in reports.items():
                            if contrast["population"] == split and method in grid[q]:
                                scores[q].append(
                                    int(ok if contrast["endpoint"] == "equivalent" else full)
                                )
                for key, n in attempts.items():
                    table_row = rows.pop(key)
                    identical(n, table_row["n"], key)
                    close(hits[key], n * table_row["equivalent"], str(key))
                    if "joint" in table_row:
                        close(joint[key], n * table_row["joint"], str(key))
                for q, values_q in scores.items():
                    identical(values_q, grid[q][method][offset], q)
    require(not rows, "missing reader predictions")
    identical(count, analysis["derivative_outputs"], "response count")
    identical(units, analysis["primitive_outputs"], "arithmetic count")
    return (
        f"Dual checks on {len(cases)} sources, {accepted}/{count} derivatives verified, "
        f"{units} arithmetic predictions recounted"
    )
