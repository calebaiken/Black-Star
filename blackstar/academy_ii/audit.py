"""Fail-closed audits of the registered catalogue and its diagnostic views."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..generalization.partition import sha
from ..training import fingerprint
from . import VERSION
from .config import CONFIG
from .data import DEGREES, FAMILIAR, development
from .holdout import PUBLIC, VIEWS, held_out
from .problems import FAMILIES, capacity, row, validate

ROOT = Path("results/academy_ii")
BLIND_VIEWS = ("blind_syntax", "blind_rename")
DIAGNOSTICS = VIEWS + BLIND_VIEWS
COUNTS = {
    "train": dict.fromkeys(FAMILIES, 160),
    "validation": {"add": 32, "linear": 32, "power": 20},
    "parameter": {"add": 64, "linear": 96, "power": 40},
    "target": {"add": 35, "linear": 35, "power": 80},
    "degree": {"power": 36},
    "magnitude": {"add": 32, "linear": 32, "power": 30},
    "composition": {"composition": 32},
    "family": {"multiply": 32, "integral": 32},
    "syntax": {"add": 64, "linear": 96, "power": 40},
    "rename": {"linear": 96, "power": 40},
    "offset": {"power": 40},
    "expanded": {"power": 40},
    "blind": dict.fromkeys(FAMILIES, 36),
    "blind_syntax": dict.fromkeys(FAMILIES, 36),
    "blind_rename": {"linear": 36, "power": 36},
}


def inside_checkout(resolved: Path) -> bool:
    """Reject private data under package sources, Git trees and unpacked studies."""
    if resolved.is_relative_to(Path(__file__).resolve().parents[2]):
        return True
    # A wheel may live elsewhere and a source ZIP has no .git directory.
    return any(
        (root / ".git" / "HEAD").is_file()
        or (root / ".git").is_file()
        or ((root / "pyproject.toml").is_file() and (root / CONFIG).is_file())
        for root in (resolved, *resolved.parents)
    )


def blind_rows(directory, commitment):
    """This entry point is for the independent evaluation process alone."""
    directory = Path(directory).resolve()
    if inside_checkout(directory):
        raise ValueError("use an external blind archive")
    raw = (directory / "blind.jsonl").read_bytes()
    key = (directory / "blind.seed").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != commitment["sha256"]
        or hashlib.sha256(key).hexdigest() != commitment["seed_sha256"]
    ):
        raise ValueError("wrong blind sample or key")
    raw_rows = [json.loads(line) for line in raw.splitlines()]
    if len(raw_rows) != commitment["rows"]:
        raise ValueError("wrong sample size")
    result = []
    for r in raw_rows:
        if r["split"] not in ("blind", *BLIND_VIEWS):
            raise ValueError("unexpected blind stratum")
        if r["anchor"]:
            r["anchor"] = sha([VERSION, r["anchor"]])[:24]
        result.append(row(**r))
    return result


def _check_view(view, parent):
    expected = "blind" if view.split in BLIND_VIEWS else "parameter"
    if parent is None or parent.split != expected or view.group != parent.group:
        raise ValueError("view has no matching held-out anchor")
    p, v = parent.problem, view.problem
    if p.target != v.target or p.family != v.family:
        raise ValueError("paired answer mismatch")
    if view.split.endswith("rename"):
        variable = "z" if expected == "blind" else "y"
        if view.prompt != parent.prompt.replace("x", variable):
            raise ValueError("variable-only pairing violated")
    elif view.split == "offset":
        if p.params[:2] != v.params[:2] or v.params[2] != 0 or v.variable != p.variable:
            raise ValueError("unexpected constant intervention")
    elif p.source != v.source or p.variable != v.variable:
        raise ValueError("syntax changed the mathematical problem")


def _check_shift(r, seen):
    p = r.problem
    if r.split == "parameter":
        if r.family == "linear" and (
            p.params[:2] in seen["pairs"]
            or any(v not in seen[k] for v, k in zip(p.params[:2], ("a", "b")))
        ):
            raise ValueError("linear parameter holdout violated")
        if r.family == "add" and not set(p.params) <= seen["operands"]:
            raise ValueError("unfamiliar addend in interpolation")
        if r.family != "power" and p.target not in seen["targets"]:
            raise ValueError("interpolation requires a familiar scalar target")
        if r.family == "power" and p.params[0] not in seen["coefficients"]:
            raise ValueError("unfamiliar coefficient in interpolation")
    if r.family == "power":
        a, n, _ = p.params
        if r.split in ("degree", "blind"):
            if n in seen["powers"] or n not in (7, 8, 9) or a not in seen["coefficients"]:
                raise ValueError("unseen-degree condition violated")
        elif n not in DEGREES:
            raise ValueError("reserved degree outside holdout")
        if r.split == "target" and a in seen["coefficients"]:
            raise ValueError("reserved target coefficient leaked")
    if r.split == "magnitude":
        if r.family == "power" and p.params[0] < 1000:
            raise ValueError("expected a large coefficient")
        if (
            r.family == "add"
            and min(p.params) < 100
            or r.family == "linear"
            and int(r.answer) < 1000
        ):
            raise ValueError("expected larger numbers")


def audit(rows, *, final=False):
    """Reject semantic duplicates even if IDs, answers, splits or syntax are forged."""
    allowed = set(COUNTS) if final else set(COUNTS) - {"blind", *BLIND_VIEWS}
    prompts, sources, families = set(), set(), defaultdict(Counter)
    primary, owners, targets = {}, {}, defaultdict(set)
    seen = defaultdict(set)
    views = set()
    for r in rows:
        validate(r)
        if r.split not in allowed or r.family not in COUNTS[r.split]:
            raise ValueError("unknown split or family")
        if r.id in prompts:
            raise ValueError("duplicate prompt")
        prompts.add(r.id)
        families[r.split][r.family] += 1
        if r.split in DIAGNOSTICS:
            continue
        if r.anchor:
            raise ValueError("primary example cannot be a view")
        p = r.problem
        key = (p.family, p.source)
        if key in sources:
            raise ValueError("duplicate mathematical input")
        sources.add(key)
        if owners.setdefault(r.group, r.split) != r.split:
            raise ValueError("mathematical group leaked across splits")
        targets[p.target].add(r.split)
        primary[r.id] = r
        if r.split == "train":
            seen["targets"].add(p.target)
            if r.family == "power":
                if p.params[1] not in DEGREES:
                    raise ValueError("reserved degree in training")
                seen["coefficients"].add(p.params[0])
                seen["powers"].add(p.params[1])
            elif r.family == "linear":
                seen["pairs"].add(p.params[:2])
                seen["a"].add(p.params[0])
                seen["b"].add(p.params[1])
            else:
                seen["operands"].update(p.params)
    for splits in targets.values():
        if len(splits) > 1 and not splits <= {"train", "validation", "parameter"}:
            raise ValueError("canonical target leakage")
    for r in primary.values():
        _check_shift(r, seen)
    for r in rows:
        if r.split not in DIAGNOSTICS:
            continue
        if (r.split, r.anchor) in views:
            raise ValueError("duplicate paired intervention")
        views.add((r.split, r.anchor))
        _check_view(r, primary.get(r.anchor))
    if seen["powers"] != set(DEGREES) or seen["coefficients"] != set(FAMILIAR):
        raise ValueError("incomplete training coverage")
    if families != {k: COUNTS[k] for k in allowed}:
        raise ValueError("stratum missing, relabeled or incomplete")
    return capacity(rows)


def cluster(r):
    """Unit for within-family resampling. Never resample equivalent prompts separately."""
    p = r.problem
    if r.family == "linear" and r.split in (
        "train",
        "validation",
        "parameter",
        "syntax",
        "rename",
    ):
        return sha(["pair", p.params[:2]])[:24]
    if r.family in ("add", "linear", "multiply"):
        return sha(["scalar", p.target])[:24]
    return r.group


def inventory(rows):
    train = [r for r in rows if r.split == "train"]
    seen = {r.problem.target for r in train}

    def stats(items):
        targets = {r.problem.target for r in items}
        return {
            "prompts": len(items),
            "groups": len({r.group for r in items}),
            "clusters": len({cluster(r) for r in items}),
            "canonical_targets": len(targets),
            "printed_targets": len({r.answer for r in items}),
            "targets_seen_in_training": len(targets & seen),
            "prompts_with_seen_target": sum(r.problem.target in seen for r in items),
        }

    data = {}
    for split in sorted({r.split for r in rows}):
        group = [r for r in rows if r.split == split]
        data[split] = {
            **stats(group),
            "families": {f: stats([r for r in group if r.family == f]) for f in COUNTS[split]},
        }
    return {
        "splits": data,
        "public_holdout": stats([r for r in rows if r.split in PUBLIC]),
        "primary": stats([r for r in rows if r.split not in DIAGNOSTICS]),
    }


def public_manifest():
    public = development() + held_out()
    return {
        "generator": VERSION,
        "capacity": audit(public),
        "sha256": fingerprint(public),
        "development_sha256": fingerprint(development()),
        "by_split": {
            s: fingerprint([r for r in public if r.split == s])
            for s in sorted({r.split for r in public})
        },
        **inventory(public),
    }
