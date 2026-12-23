"""Independent post-fit audit of autonomy splits. Imports no Black Star package code.

Read local design files only through their public commitments. The exact checks
are specific to the registered integer trees, not a parser for arbitrary requests.
"""

import argparse
import ast
import base64
import itertools
import json
import math
import re
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

import numpy as np

from .audit_jepa_groups import STAGES, block, structure
from .regrade_algebra import _dual, _parse
from .repeat_composition import digest, read, require

PUBLIC = Path("results/autonomy")
GRID = tuple(range(1, 28))


def locked(work, study, stage, part):
    key = f"{stage}_{part}"
    index = read(PUBLIC / study / "design/index.json")
    value = read(work / study / "design" / (key + ".json.gz"))
    require(index["records"][key] == digest(value), key)
    return value


@lru_cache(maxsize=32768)
def fingerprint(text):
    """Dual evaluations on 27 distinct nonzero integers. Multiplying by x² clears holes."""
    node = _parse(text)
    (v,) = {a.id for a in ast.walk(node) if isinstance(a, ast.Name)}
    quotient = (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Div)
        and isinstance(node.right, ast.Name)
    )
    arg = node.left if quotient else node
    rows = [_dual(arg, v, i) for i in GRID]
    if rows[0][2] > 24:
        # Historical expressions can have a looser structural bound than actual degree.
        require(rows[0][2] <= 64, "polynomial bound")
        vals = [_dual(arg, v, i)[0] for i in range(1, 66)]
        for _ in range(25):
            vals = [v - u for u, v in itertools.pairwise(vals)]
        require(not any(vals), "degree too high for the finite witness grid")
    source, derivative, _ = zip(*rows, strict=True)
    if quotient:
        return (
            tuple(y / i for y, i in zip(source, GRID, strict=True)),
            tuple((i * dy - y) / (i * i) for i, (y, dy, _) in enumerate(rows, 1)),
            source,
        )
    return source, derivative, None


def values(pairs):
    terms = [(F(k), F(c)) for k, c in pairs if F(c)]
    if any(k.denominator != 1 or k < -2 or k > 24 for k, _ in terms):
        return None
    return tuple(sum(c * F(x) ** int(k) for k, c in terms) for x in GRID)


def mask(expr):
    return re.sub("[a-z]", "v", re.sub(r"[0-9]+", "#", expr)).replace(" ", "")


def prior_math():
    catalogue = read(Path("results/composition/algebra/prior.json.gz"))
    old = {values(t) for t in catalogue["polynomials"]}
    layouts = set(catalogue["layouts"])
    trees = set()
    prompts = {"x**3*(x+2)**4+5*(x-1)**2"}
    for stage in STAGES:
        for role in ("development", "test"):
            for rows in block("composition/algebra", stage, role)["algebra"].values():
                for r in rows:
                    old.update(values(r[key]) for key in ("polynomial", "derivative"))
                    layouts.update(mask(v["prompt"][5:]) for v in r["views"])
            proof = block("composition/proof", stage, role)
            for rows in proof.values() if role == "development" else [proof]:
                for r in rows:
                    old.add(values(r["reference"]))
                    layouts.add(mask(r["source"]))
            for rows in block("composition/locality", stage, role).values():
                prompts.update(r["prompt"][5:] for r in rows)
            for source in block(
                "jepa/trees", stage, "development" if role == "development" else "inputs"
            ).values():
                for rows in source.values():
                    for row in rows:
                        text = row["prompt"][5:]
                        prompts.add(text)
                        p = fingerprint(text)[0]
                        old.add(tuple(i * y for i, y in zip(GRID, p, strict=True)))
            for source in block(
                "jepa/trees", stage, "development" if role == "development" else "reference"
            ).values():
                for rows in source.values():
                    for row in rows:
                        for nxt in row["future"]:
                            layouts.add(mask(nxt[5:]))
                            trees.add(structure(_parse(nxt[5:])))
    for prompt in prompts:
        # The user-provided example is blocked by values and structure.
        old.update(fingerprint(prompt)[:2])
        trees.add(structure(_parse(prompt)))
        layouts.add(mask(prompt))
    old.discard(None)
    excluded = []
    for text in layouts:
        try:
            trees.add(structure(_parse(text.replace("#", "1"))))
        except (ValueError, SyntaxError):
            excluded.append(text)
    return old, layouts, trees, sorted(excluded)


def _unwrapped(text):
    t = _parse(text)
    return t.left if isinstance(t, ast.BinOp) and isinstance(t.op, ast.Div) else t


def depends(node):
    return any(isinstance(v, ast.Name) for v in ast.walk(node))


def plan_labels(root):
    """Independently reconstruct decisions using the Python AST of a trusted generated case."""
    rules = {ast.Add: 1, ast.Sub: 2, ast.Mult: 3, ast.Pow: 4}
    if not isinstance(root, ast.BinOp):
        return
    active = list(map(depends, (root.left, root.right)))
    both = all(active)
    chain = isinstance(root.op, ast.Pow) and active[0] and isinstance(root.left, ast.BinOp)
    yield [int(both or chain), rules[type(root.op)] if any(active) else 0, *map(int, active)]
    yield from plan_labels(root.left)
    yield from plan_labels(root.right)


def motif(node):
    def factors(x):
        if isinstance(x, ast.BinOp) and isinstance(x.op, ast.Mult):
            yield from factors(x.left)
            yield from factors(x.right)
        elif depends(x):
            yield x

    for sub in ast.walk(node):
        terms = list(factors(sub))
        if len(terms) > 1 and any(
            isinstance(t, ast.BinOp)
            and isinstance(t.op, ast.Pow)
            and isinstance(t.left, ast.BinOp)
            for t in terms
        ):
            return True
    return False


def calculus(work, used, layouts, shapes):
    """Allow reuse within a shape group. Different anchors may never share a function or target."""
    seen_shapes = {}
    seen_layouts = {}
    counts = Counter()
    keys = len(used)
    for stage in STAGES:

        def load(part, stage=stage):
            return locked(work, "programs", stage, part)

        train = load("development")
        rows = []
        for part in ("train", "validation", "replacements"):
            part_data = train[part] if part != "replacements" else train[part].values()
            rows.extend(
                (
                    r["views"][0],
                    r["annotations"][0]
                    | {"target": r["target"], "panel": part, "shape": r["shape"], "view": 0},
                )
                for r in part_data
            )
        rows.extend(zip(load("test"), load("reference"), strict=True))
        source = None
        for view, ref in rows:
            require(set(view) == {"text", "domain"}, "program inference schema")
            t = view["text"]
            root = _unwrapped(t)
            panel = ref["panel"]
            require(
                motif(root) == (panel in ("combo", "nested", "rational", "replacements")),
                "composition split",
            )
            require(list(plan_labels(root)) == ref["program"], "incorrect local annotation")
            key = stage, panel, ref["shape"]
            tree = structure(root)
            syntax = mask(t)
            require(
                tree not in shapes and seen_shapes.setdefault(tree, key) == key, "AC key reused"
            )
            require(
                syntax not in layouts and seen_layouts.setdefault(syntax, key) == key,
                "layout reused",
            )
            p, dy, num = fingerprint(t)
            require(dy == values(ref["target"]), "unisolvent derivative disagreement")
            require(
                (num is not None) == (panel == "rational") == (view["domain"] == "nonzero"),
                "domain lost",
            )
            counts["annotations"] += 1
            if ref["view"] == 0:
                source = p
                for value in (p, dy, num):
                    if value is not None:
                        require(value not in used, "function, numerator or derivative reused")
                        used.add(value)
                counts["distinct_sources"] += 1
                counts["quotients"] += int(num is not None)
            else:
                require(p == source, "non-alias view")
                counts["dependent_views"] += 1
        for bank in load("banks").values():
            mixed = bank["mixed"]
            last = len(mixed) // 5 if stage != "smoke" else 3
            for data in bank.values():
                require(
                    sorted(data) == sorted(mixed) and data[-last:] == mixed[-last:],
                    "unmatched curriculum",
                )
                count = Counter(i for batch in data for i in batch)
                require(
                    len(set(count.values())) == 1
                    and set(count) == set(range(len(train["train"]))),
                    "incomplete practice",
                )
            counts["matched_banks"] += 1
    checks = read(PUBLIC / "programs/design/index.json")["audit"]
    require(
        len(seen_shapes) == checks["new_shapes"]
        and len(set(seen_shapes.values())) == len(seen_shapes),
        "masked group map",
    )
    require(len(used) - keys == checks["new_keys_including_numerators"], "canonical counts")
    shapes.update(seen_shapes)
    layouts.update(seen_layouts)
    return {
        **counts,
        "new_shapes": len(seen_shapes),
        "new_layouts": len(seen_layouts),
        "new_signatures": len(used) - keys,
    }


def proofs(work, used, shapes, layouts):
    signatures = len(used)
    before = len(shapes)
    checked = 0
    for stage in STAGES:
        dev = locked(work, "search", stage, "development")
        questions = locked(work, "search", stage, "test")
        labels = locked(work, "search", stage, "reference")
        records = [(r, r) for rows in dev.values() for r in rows]
        for panel, items in questions.items():
            require(
                all(set(q) == {"source", "target", "assumption"} for q in items),
                "proof supervision in inference",
            )
            records.extend(zip(items, labels[panel], strict=True))
        for q, r in records:
            p, _, den = fingerprint(q["source"])
            require(
                p == fingerprint(q["target"])[0] == values(r["coefficient"]), "invalid proof"
            )
            require(den is None or q["assumption"] == "nonzero", "dropped hole")
            require(p not in used, "prior theorem")
            used.add(p)
            ends = {structure(_unwrapped(q[k])) for k in ("source", "target")}
            require(shapes.isdisjoint(ends), "masked proof endpoint reuse")
            shapes.update(ends)
            layouts.update(mask(q[k]) for k in ("source", "target"))
            for _, _, text in r["witness"]:
                require(p == fingerprint(text)[0], "invalid planted identity")
                checked += 1
    return {
        "identities": len(used) - signatures,
        "witness_steps": checked,
        "endpoint_shapes": len(shapes) - before,
    }


def swapped(a, b, depth=0):
    """Compare two uncanonicalized parse trees, including literal values."""
    if isinstance(a, ast.BinOp):
        require(isinstance(b, ast.BinOp) and type(a.op) is type(b.op), "different operation")
        return swapped(a.left, b.left, depth + 1) + swapped(a.right, b.right, depth + 1)
    if ast.dump(a) == ast.dump(b):
        return []
    require({type(a), type(b)} == {ast.Name, ast.Constant}, "exchange must preserve types")
    return [(depth, ast.dump(a), ast.dump(b))]


def reach(work, used, layouts, shapes):
    keys, shape_count, mask_count = len(used), len(shapes), len(layouts)
    counts = Counter()
    paired = {}
    for stage in STAGES:
        source = locked(work, "programs", stage, "development")
        data = locked(work, "reach", stage, "development")
        require(
            data == source | {"replacements": {}},
            "reach training outside original strict source",
        )
        require(
            all(not motif(_unwrapped(r["views"][0]["text"])) for r in data["train"]),
            "seen motif",
        )
        n = len(data["train"])
        for bank in locked(work, "reach", stage, "banks").values():
            cnt = Counter(i for b in bank["mixed"] for i in b)
            require(
                set(cnt) == set(range(n)) and len(set(cnt.values())) == 1, "incomplete exposure"
            )
            counts["matched_banks"] += 1
        prev = {}
        panels = locked(work, "reach", stage, "test")
        refs = locked(work, "reach", stage, "reference")
        for items, record in zip(panels, refs, strict=True):
            group = record["group"]
            alias = record["view"]
            require({r["partner"] for r in record["answers"]} == {0, 1}, "partner order")
            trees = []
            for item, ref in zip(items, record["answers"], strict=True):
                require(
                    set(item) == {"text", "domain"} and item["domain"] == "real",
                    "nonblind case",
                )
                text = item["text"]
                tree = _unwrapped(text)
                trees.append(tree)
                require(motif(tree), "expected held-out combination")
                program = list(plan_labels(tree))
                require(
                    program == ref["program"] and program[0][0] == ref["partner"],
                    "bad root annotation",
                )
                p, dy, den = fingerprint(text)
                require(den is None and dy == values(ref["target"]), "derivative")
                key = group, ref["partner"]
                shape, layout = structure(tree), mask(text)
                if alias == 0:
                    require(
                        key not in prev and p != dy and {p, dy}.isdisjoint(used),
                        "reused polynomial",
                    )
                    require(shape not in shapes, "reused shape")
                    used.update((p, dy))
                    shapes.add(shape)
                    prev[key] = (p, shape)
                    counts["anchors"] += 1
                require(prev[key] == (p, shape), "alias changed expression")
                require(
                    layout not in layouts and paired.setdefault(layout, group) == group,
                    "reused layout",
                )
                counts["annotations"] += 1
            changes = swapped(*trees)
            require(len(changes) == 2 and changes[0][1:] == changes[1][:0:-1], "leaf multiset")
            depths = sorted(d for d, _, _ in changes)
            require(depths == sorted(record["depths"]), "leaf distances")
            if record["panel"] == "distant":
                require(depths == [7, 7], "radius")
            if alias == 0:
                counts[record["panel"] + "_pairs"] += 1
        counts["paired_groups"] += len(prev) // 2
    layouts.update(paired)
    info = read(PUBLIC / "reach/design/index.json")["audit"]
    require(len(shapes) - shape_count == info["new_shapes"] == counts["anchors"], "shape count")
    require(
        len(used) - keys == info["new_polynomials"] == 2 * counts["anchors"], "function count"
    )
    return {
        **counts,
        "new_signatures": len(used) - keys,
        "new_layouts": len(layouts) - mask_count,
    }


def routes(work, used, layouts, shapes):
    counts = Counter()
    for stage in STAGES:
        dev = locked(work, "routes", stage, "development")
        require(dev == locked(work, "search", stage, "development"), "changed search teacher")
        source = locked(work, "routes", stage, "test")
        labels = locked(work, "routes", stage, "reference")
        for panel, questions in source.items():
            by_motif = Counter()
            for x, y in zip(questions, labels[panel], strict=True):
                require(set(x) == {"source", "target", "assumption"}, "privileged proof inputs")
                p, _, _ = fingerprint(x["source"])
                require(
                    p == fingerprint(x["target"])[0] == values(y["coefficient"]),
                    "false identity",
                )
                ends = {x["source"], x["target"]}
                patterns = {mask(t) for t in ends}
                trees = {structure(_unwrapped(t)) for t in ends}
                require(
                    p not in used and layouts.isdisjoint(patterns) and shapes.isdisjoint(trees),
                    "routes overlap",
                )
                used.add(p)
                layouts.update(patterns)
                shapes.update(trees)
                by_motif[y["motif"]] += 1
                require(6 <= len(y["witness"]) <= 11, "unexpected witness length")
                for _, _, text in y["witness"]:
                    require(fingerprint(text)[0] == p, "nonidentity in long proof")
                    counts["steps"] += 1
            require(
                len(by_motif) == (3 if panel == "recurring" else 8)
                and len(set(by_motif.values())) == 1,
                "unbalanced motif exposure",
            )
            counts[panel] += len(questions)
    return dict(counts)


def mathematics(work):
    old, layouts, shapes, excluded = prior_math()
    return {
        "unisolvent_points": len(GRID),
        "prior_comparable_signatures": len(old),
        "prior_layouts": len(layouts),
        "excluded_masks": excluded,
        "prior_shapes": len(shapes),
        "programs": calculus(work, old, layouts, shapes),
        "search": proofs(work, old, shapes, layouts),
        "reach": reach(work, old, layouts, shapes),
        "routes": routes(work, old, layouts, shapes),
    }


def tensor(record):
    raw = base64.b64decode(record["f64"], validate=True)
    x = np.frombuffer(raw, dtype="<f8").reshape(record["shape"])
    require(np.isfinite(x).all(), "nonfinite array")
    return x


def normalized_shape(q):
    z = np.array(q, dtype=float)
    i, j = np.triu_indices(len(q), 1)
    distances = ((z[i] - z[j]) ** 2).sum(-1)
    require(distances.min() > 0, "collision")
    return tuple(sorted(round(float(d), 9) for d in distances / distances.max()))


def past_trajectories():
    radii, graphs = set(), set()

    def collect(name, rows):
        if name == "graph":
            graphs.update(normalized_shape(r["q"]) for r in rows)
        else:
            radii.update(r["radius"] / 10000 for r in rows)

    for stage in STAGES:
        for role in ("development", "test"):
            for panels in block("geometry", stage, role).values():
                for field, rows in panels.items():
                    if field in ("oscillator", "graph"):
                        collect(field, rows)
            for name in ("physics", "restoring"):
                for system, panels in block("composition/" + name, stage, role).items():
                    for rows in panels.values():
                        collect(system, rows["inputs"])
            for name in ("harmonic", "transfer"):
                for system, panels in block(
                    "jepa/" + name, stage, "inputs" if role == "test" else role
                ).items():
                    for rows in panels.values():
                        collect(system, rows["inputs"] if role == "development" else rows)
    return radii, graphs


def complex_step(row, ref):
    """Check no force signs or factors were lost, using potential derivatives."""
    eps = 1e-18
    theta = tensor(ref["coefficients"])
    x = tensor(row["probes"])
    truth = tensor(ref["forces"])
    if "edges" not in row:
        k, b, g, d, c, s = theta.T[:, :, None]
        q, v, t = x.transpose(2, 0, 1)
        z = q + eps * 1j
        potential = k * z**2 / 2 + b * z**4 / 4 + c * z**6 / 6 - s * np.exp(-(z**2) / 2)
        answer = -potential.imag / eps - g * v + d * np.cos(1.75 * t)
    else:
        a, b, c, d, beta = theta.T[:, :, None, None]
        edges = tensor(row["edges"])
        i, j = np.triu_indices(x.shape[-2], 1)
        weight = edges[:, None, i, j]
        beta = np.where(beta == 0, 1, beta)
        answer = np.empty_like(truth)
        for m in range(x.shape[2]):
            for axis in (0, 1):
                q = x.astype(complex)
                q[:, :, m, axis] += 1j * eps
                s = ((q[:, :, i] - q[:, :, j]) ** 2).sum(-1)
                V = (
                    a * s / 2
                    + b * s**2 / 4
                    + c * np.log(1 + s) / 2
                    - d * np.exp(-beta * s) / (2 * beta)
                )
                answer[:, :, m, axis] = -(V * weight).sum(-1).imag / eps
    require(answer.shape == truth.shape, "different query counts")
    gap = float(np.abs(answer - truth).max())
    require(gap < 1e-10, "independent potential gradient")
    return gap


def fields(work, radii, graphs, study="laws"):
    seen = set()
    audit = Counter()
    for stage in STAGES:
        dev = locked(work, study, stage, "development")
        data = locked(work, study, stage, "test")
        labels = locked(work, study, stage, "reference")
        for system in ("clock", "graph") if study == "laws" else ("graph",):
            graph = system == "graph"
            panels = data[system] | {p: r["inputs"] for p, r in dev[system].items()}
            for panel, row in panels.items():
                expected = (
                    {"history", "probes", "mass", "edges"} if graph else {"history", "probes"}
                )
                require(set(row) == expected, "privileged field")
                x = tensor(row["history"])
                probes = tensor(row["probes"])
                require(x.shape[1] == 9 and len(x) == len(probes), "context length")
                width = 4 if graph else 2 if panel == "novel" else 5
                twins = 2 if graph else width
                for arr in (x[:, 0], probes):
                    require(
                        np.array_equal(arr, np.repeat(arr[::twins], twins, axis=0)),
                        "first-frame clues",
                    )
                if graph:
                    for field in ("mass", "edges"):
                        a = tensor(row[field])
                        require(
                            np.array_equal(a, np.repeat(a[::width], width, axis=0)),
                            "graph clues",
                        )
                for start in x[::width, 0]:
                    group = (
                        normalized_shape(start[:, :2])
                        if graph
                        else round(math.hypot(*start[:2]), 9)
                    )
                    keys = graphs if graph else radii
                    require(group not in keys, "reused physical group")
                    keys.add(group)
                audit[system + "_episodes"] += len(x)
                audit[system + "_groups"] += len(x) // width
                audit["twins"] += len(x) // twins
                if panel in dev[system]:
                    continue
                ref = labels[system][panel]
                groups = ref["groups"]
                require(
                    len(set(groups)) == len(x) // width
                    and groups == [g for g in groups[::width] for _ in range(width)],
                    "incomplete twin group",
                )
                require(seen.isdisjoint(groups), "duplicate orbit")
                seen.update(groups)
                labels0 = tensor(ref["states"])[:, 0]
                end = (
                    np.concatenate(
                        [
                            x[:, -1, :, :2].reshape(len(x), -1),
                            x[:, -1, :, 2:4].reshape(len(x), -1),
                        ],
                        1,
                    )
                    if graph
                    else x[:, -1, :2]
                )
                require(np.array_equal(labels0, end), "noncausal rollout boundary")
                gap = complex_step(row, ref)
                audit[system + "_gradient_max"] = max(audit[system + "_gradient_max"], gap)
                audit["probe_vectors"] += probes.shape[0] * probes.shape[1]
    return dict(audit)


def signals(work, earlier):
    """Off-resonance Duhamel integral, separately from the particular-solution construction."""
    radii = set()
    largest = 0.0
    paths = 0
    for stage in STAGES:
        dev = locked(work, "signals", stage, "development")
        data = locked(work, "signals", stage, "test")
        ref = locked(work, "signals", stage, "reference")
        for panel, row in (data | {p: r["inputs"] for p, r in dev.items()}).items():
            require(set(row) == {"start", "k", "drive", "steps"}, "unexpected latent context")
            labels = dev[panel] if panel in dev else ref[panel]
            truth = tensor(labels["states"])
            z = tensor(row["start"])
            k = tensor(row["k"])
            a, b = tensor(row["drive"]).T
            t = np.arange(row["steps"] + 1) * 0.1
            nu = 2.3
            omega = np.sqrt(k)
            free = np.exp(-1j * omega * t)
            weights = (a + 1j * b)[:, None]
            initial = (z[:, 0] + 1j * z[:, 1])[:, None]
            sol = initial * free
            homogeneous = initial.copy()
            for sign, w in ((1, weights), (-1, weights.conj())):
                factor = w / (2 * (omega + sign * nu))
                sol += factor * (np.exp(sign * 1j * nu * t) - free)
                homogeneous -= factor
            gap = float(np.abs(sol - (truth[..., 0] + 1j * truth[..., 1])).max())
            require(gap < 1e-9, "complex trajectory mismatch")
            largest = max(gap, largest)
            paths += len(initial)
            ids = np.rint(np.abs(homogeneous) * 10000).astype(int).reshape(-1, 4)
            require((ids == ids[:, :1]).all(), "phase group")
            require(
                np.max(np.abs(np.abs(homogeneous) * 10000 - ids.reshape(-1, 1))) < 1e-7,
                "radius scale",
            )
            for r in ids[:, 0]:
                key = int(r) / 10000
                require(key not in radii and key not in earlier, "repeated action")
                radii.add(key)
            if panel not in dev:
                require(
                    list(map(int, labels["groups"])) == list(ids[:, 0]), "wrong orbit groups"
                )
        for bank in locked(work, "signals", stage, "banks").values():
            for batch, order in zip(bank["order"], bank["shuffle"], strict=True):
                require(sorted(order) == list(range(len(batch))), "invalid permutation")
                require(
                    all(batch[i] // 4 != batch[j] // 4 for i, j in enumerate(order)),
                    "shuffled same orbit",
                )
    return {"paths": paths, "radii": len(radii), "duhamel_max": largest}


def metrics(work):
    speed = set()
    largest = 0.0
    for stage in STAGES:
        dev = locked(work, "metrics", stage, "development")
        data = locked(work, "metrics", stage, "test")
        ref = locked(work, "metrics", stage, "reference")
        for panel, row in (data | {p: r["inputs"] for p, r in dev.items()}).items():
            require(set(row) == {"initial", "length"}, "metric input")
            y = tensor(row["initial"])
            x, v = np.split(y, 2, axis=1)
            require(
                np.allclose(np.linalg.norm(x, axis=1), 2.5, atol=1e-12, rtol=0),
                "overlap radius",
            )
            require(max(abs((x * v).sum(-1))) < 1e-12, "tangent")
            rate = np.linalg.norm(v, axis=1, keepdims=True) / 2.5
            for r in rate[:, 0]:
                key = round(float(r), 10)
                require(key not in speed, "shared sphere orbit")
                speed.add(key)
            if panel in dev:
                gap = abs(-(rate**2) * x - tensor(dev[panel]["acceleration"]))
            else:
                angle = rate * np.linspace(0, 0.8, row["length"] + 1)
                generator = np.concatenate([v / rate, -x * rate], axis=-1)
                sol = (
                    np.cos(angle)[:, :, None] * y[:, None]
                    + np.sin(angle)[:, :, None] * generator[:, None]
                )
                gap = abs(sol - tensor(ref[panel]["states"]))
            largest = max(largest, float(gap.max()))
            require(gap.max() < 1e-9, "sphere reference")
    return {"groups": len(speed), "reference_max": largest}


def audit(work):
    results = {"mathematics": mathematics(work)}
    radii, shapes = past_trajectories()
    results["historical"] = {"radii": len(radii), "shapes": len(shapes)}
    results["laws"] = fields(work, radii, shapes)
    results["signals"] = signals(work, radii)
    results["metrics"] = metrics(work)
    results["response"] = fields(work, radii, shapes, "response")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path, help="one reconstructed design per study")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = json.dumps(audit(args.runs), sort_keys=True, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            f.write(result + "\n")
    print(result)
