"""Grade immutable logs and produce aggregate records without exporting test items."""

import argparse
import math
import time
from collections import defaultdict
from pathlib import Path

import torch

from ...generalization.manifest import file_sha
from ...generalization.partition import sha, write
from ..config import read
from ..evaluate import external, recover
from ..report import compress
from ..train import peak_bytes
from . import VERSION, factorial, numerics, roles
from .analysis import central_ids, curriculum, decoder_scores, estimates
from .design import ROOT, decoders, settings
from .inference import cohorts, files, operands, panels
from .lock import load_lock


def read_logs(directory, manifest, seed, powers, variants):
    reads = {}
    for name in variants:
        key = f"reader_{name}-{seed}.jsonl"
        logs = recover(directory / key, manifest[key], powers)
        if any(p.fields is None or set(p.record()) != {"fields"} for p in logs):
            raise ValueError("expected copied fields only")
        reads[name] = [p.fields for p in logs]
    return reads


def analyze(cases, cfg, summary, fits, directory, manifest):
    """Score each seed in declared order. No averaging across representations in primary n."""
    direct, powers = cohorts(cases)
    subset = [c for c in cases if c.item.family == "power"]
    layout = factorial.index(subset)
    positions = [roles.reference(c) for c in subset]
    groups = numerics.numeric_groups(subset)
    inputs = {r.problem.params for r in powers}
    collected = {
        k: defaultdict(list) for k in ("parameter", "fields", "decrement", "decrement_wide")
    }
    scores = {"decoders": {}, "readers": {}, "arithmetic": {}}
    for seed in cfg["followup"]["seeds"]:
        for name in decoders(cfg):
            label = f"{name}-{seed}"
            key = label + ".jsonl"
            predictions = recover(directory / key, manifest[key], direct)
            if any(p.fields is not None or p.raw is not None for p in predictions):
                raise ValueError("unexpected decoder metadata")
            scores["decoders"][label], bits = decoder_scores(direct, predictions)
            collected["parameter"][name].append(bits)

        reads = read_logs(directory, manifest, seed, powers, cfg["followup"]["readers"])
        tags = roles.recover(directory, manifest, seed, reads)
        triples = {
            k for fields in reads.values() for f in fields if (k := operands(f)) is not None
        }
        rules = numerics.formulas(summary, fits, seed)
        copied = numerics.check_table(directory, manifest, seed, "copied", triples, rules)
        supplied = numerics.check_table(directory, manifest, seed, "supplied", inputs, rules)
        for name in numerics.SYSTEMS:
            label = f"{name}-{seed}"
            scores["arithmetic"][label], outcomes = numerics.audit(
                subset, groups, supplied, rules[name], name
            )
            for level, metric in (("base", "decrement"), ("wide", "decrement_wide")):
                bits = outcomes[level]
                collected[metric][name].append([bits[i] for i in central_ids(subset, bits)])
        for name, fields in reads.items():
            label = f"{name}-{seed}"
            scores["readers"][label], bits = factorial.summarize(
                subset, layout, fields, copied, supplied
            )
            tokens = roles.confusion(positions, tags[name], fields, layout[0])
            scores["readers"][label]["tokens"] = tokens
            collected["fields"][name].append([bits[i] for i in central_ids(subset, bits)])
        print(f"Scored all conditions for seed {seed}", flush=True)
    scores["curriculum"] = curriculum(fits, scores["decoders"], cfg)
    result = estimates(direct, collected, cfg)
    crosscheck(scores, result)
    return scores, result


def crosscheck(scores, result):
    """Reconcile clustered means with separately reduced integer counts."""
    for endpoint, methods in result["estimates"].items():
        for method, estimate in methods.items():
            for seed, rate in zip(result["seeds"], estimate["values"], strict=True):
                key = f"{method}-{seed}"
                if endpoint == "parameter":
                    expected = scores["decoders"][key]["parameter"]["family_macro"]
                elif endpoint == "fields":
                    row = scores["readers"][key]["cells"]["central_base"]
                    expected = row["correct_fields"] / row["n"]
                else:
                    band = "central_wide" if endpoint == "decrement_wide" else "central_base"
                    row = scores["arithmetic"][key][band]
                    expected = row["decrement"]["correct"] / row["n"]
                if not math.isclose(expected, rate, rel_tol=0, abs_tol=1e-12):
                    raise ValueError("endpoint aggregation changed")
    for table in scores["readers"].values():
        for counts in table["cells"].values():
            for system in numerics.SYSTEMS:
                bins = [counts[f"{system}_{j:03b}"] for j in range(8)]
                if sum(bins) != counts["n"] or any(
                    counts[k] != sum(v for j, v in enumerate(bins) if j & mask)
                    for k, mask in (("E", 4), (system + "_N", 2), (system + "_J", 1))
                ):
                    raise ValueError("inconsistent E/N/J contingency table")


def score(lock, root, panel, predictions, output, *, commitments=ROOT, first=None):
    if output.exists():
        raise FileExistsError(output)
    cfg = settings()
    torch.set_num_threads(cfg["threads"])
    summary, fits = load_lock(lock)
    predictions = external(predictions)
    saved = read(predictions / "predictions.json")
    if (
        saved["version"] != VERSION
        or saved["study_sha256"] != sha(summary)
        or saved["panel"] != panel
        or set(saved["files"]) != set(files(cfg))
    ):
        raise ValueError("prediction manifest mismatch")
    cases, ident = panels(external(root), panel, commitments, sha(summary), first)
    if any(saved[k] != v for k, v in ident.items()):
        raise ValueError("panel inventory mismatch")
    start = time.perf_counter()
    data, result = analyze(cases, cfg, summary, fits, predictions, saved["files"])
    output.mkdir(parents=True, exist_ok=False)
    compress(output / "scores.json.gz", data)
    write(output / "predictions.json", saved)
    report = {
        **ident,
        "version": VERSION,
        "study_sha256": sha(summary),
        "prediction_sha256": sha(saved),
        "scores_sha256": sha(data),
        "scores_file_sha256": file_sha(output / "scores.json.gz"),
        "analysis_seconds": time.perf_counter() - start,
        "peak_process_bytes": peak_bytes(),
        **result,
    }
    write(output / "summary.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lock", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("panel", choices=("A", "B"))
    p.add_argument("predictions", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--commitments", type=Path, default=ROOT)
    p.add_argument("--first", type=Path)
    print(score(**vars(p.parse_args()))["primary"])
