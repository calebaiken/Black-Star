"""Locked scoring for the width study. No parameter selection or optimization."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import torch

from ..nano import prompt_ids
from ..training import fingerprint
from . import followup, partition, probes, train, width_data, width_train
from .arithmetic import compute
from .dataset import paired_views
from .grading import coefficients
from .interfaces import Fields, Query, exact_arithmetic, read_fields, symbolic
from .metrics import paired, stats
from .partition import sha
from .report import compact

PRIMARY = "x/reorder/22"


def audit(rows):
    earlier = partition.release(Path("results/v05/final.seed"))
    prior = (
        partition.public_rows()
        + earlier
        + paired_views(earlier)
        + probes.probes(probes.configuration())
    )
    old_text = {r.prompt for r in prior}
    old_functions = {coefficients(r.answer, r.variable, r.domain) for r in prior}
    for row in rows:
        query = Query(row.prompt, "real")
        parsed = coefficients(row.answer, row.variable, "real")
        if row.prompt in old_text or parsed in old_functions:
            raise ValueError("overlap with historical items")
        if parsed != ((row.n - 1, row.a * row.n),) or symbolic(query) != row.answer:
            raise ValueError(f"oracle disagreement for {row.prompt}")
    return {
        "count": len(rows),
        "sha256": fingerprint(rows),
        "earlier_rows": len(prior),
        "prompt_overlap": 0,
        "canonical_derivative_overlap": 0,
        "symbolic_agreement": len(rows),
    }


@torch.no_grad()
def infer(reader, arithmetic, method, prompts):
    """Only model inputs and raw prompt IDs reach the tagger and span readout."""
    parsed = []
    source = iter(prompts)
    while batch := list(islice(source, 128)):
        ids = [torch.tensor(prompt_ids(p)) for p in batch]
        x = width_train.encode(followup.pad(ids), method)
        roles = reader(x).argmax(-1).tolist()
        parsed.extend(read_fields(s.tolist(), t[: len(s)]) for s, t in zip(ids, roles))
    return [
        (f, exact_arithmetic(f), learned)
        for f, (_, learned) in zip(parsed, compute(arithmetic, parsed), strict=True)
    ]


def scores(rows, predictions):
    groups = defaultdict(Counter)
    for r, (f, exact, learned) in zip(rows, predictions, strict=True):
        expected = coefficients(r.answer, r.variable, "real")
        if not expected:
            raise ValueError("ungradable width label")
        counts = Counter(
            count=1,
            coefficient=int(f.coefficient == r.a),
            exponent=int(f.degree == r.n),
            offset=int(f.offset == r.b),
            variable=int(f.variable == r.variable),
            readable=int(f.complete),
            parse=int(f == Fields(r.a, r.n, r.b, r.variable)),
            exact_arithmetic=int(coefficients(exact, r.variable, "real") == expected),
            nmu=int(coefficients(learned, r.variable, "real") == expected),
        )
        for group in (
            "all",
            r.variable,
            r.order,
            r.widths,
            f"{r.variable}/{r.order}/{r.widths}",
        ):
            groups[group].update(counts)
    return {k: dict(v) for k, v in groups.items()}


def summarize(runs):
    """Full seed counts for every cell, means and matched changes on named contrasts."""
    reference = runs[0][width_train.BASE]["groups"]
    result = {}
    for group in reference:
        count = reference[group]["count"]
        cells = {}
        for name in runs[0]:
            values = [r[name]["groups"][group] for r in runs]
            if any(r["count"] != count for r in values):
                raise ValueError("unpaired measurements")
            cells[name] = {
                metric: stats([r[metric] / count for r in values])
                for metric in values[0]
                if metric != "count"
            }
        effects = {}
        if group == PRIMARY or "/" not in group:
            for method, scores in cells.items():
                exposure, encoding = method.split("_")
                bases = []
                if exposure != "fixed":
                    other = "fixed" if exposure == "exchange" else "exchange"
                    bases.append(f"{other}_{encoding}")
                if encoding == "masked":
                    bases.append(f"{exposure}_digits")
                for base in bases:
                    effects[f"{method}-{base}"] = {
                        metric: paired(score["values"], cells[base][metric]["values"])
                        for metric, score in scores.items()
                    }
        result[group] = {"count": count, "rates": cells, "changes": effects}
    return result


def evaluate(primary, readers, directory, lock_file, seed_file):
    cfg = width_data.configuration()
    manifest = json.loads(lock_file.read_text())
    if manifest != width_train.inventory(directory, cfg):
        raise ValueError("the width lock differs from the completed fits")
    published = json.loads(Path("results/v05/training.json").read_text())
    rows = width_data.release(seed_file)
    integrity = audit(rows)
    runs = []
    for seed in cfg["seeds"]:
        arithmetic, _ = train.restore(primary / f"nmu-{seed}" / "last.pt")
        if (
            train.digest_weights(arithmetic)
            != published["runs"][f"nmu-{seed}"]["checkpoints"]["last"]["weights_sha256"]
        ):
            raise ValueError("arithmetic weights differ from primary")
        results = {}
        for name, record in manifest["training"][str(seed)].items():
            if name == width_train.BASE:
                reader, _ = followup.restore(
                    readers / f"{width_train.ARCHIVED}-{seed}" / "last.pt"
                )
            else:
                reader, _ = width_train.restore(directory / f"{name}-{seed}" / "last.pt")
            if train.digest_weights(reader) != record["checkpoints"]["last"]["weights_sha256"]:
                raise ValueError("unlocked reader")
            estimates = infer(reader, arithmetic, name, [r.prompt for r in rows])
            results[name] = {
                "groups": scores(rows, estimates),
                "prediction_sha256": sha([[str(f), e, n] for f, e, n in estimates]),
            }
        runs.append(results)
    return {
        "config_sha256": sha(cfg),
        "primary": PRIMARY,
        "seeds": cfg["seeds"],
        "integrity": integrity,
        "runs": runs,
        "summaries": summarize(runs),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("primary", "readers", "directory", "lock", "key", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    compact(
        args.output, evaluate(args.primary, args.readers, args.directory, args.lock, args.key)
    )
