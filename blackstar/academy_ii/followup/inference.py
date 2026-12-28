"""Freeze direct answers, copied operands and raw numerical outputs outside Git."""

import argparse
import math
import time
from pathlib import Path

import torch

from ...generalization.followup import pad
from ...generalization.inference import chunks
from ...generalization.interfaces import read_fields
from ...generalization.manifest import file_sha
from ...generalization.partition import sha, write
from ...nano import prompt_ids
from ..config import read
from ..evaluate import external, record
from ..predictions import Answer, generate
from ..report import compress
from ..train import peak_bytes
from . import VERSION
from .design import ROOT, decoders, settings
from .lock import load_lock, locked_model, preflight
from .panels import disjoint, load_panel
from .train import mask


def cohorts(cases):
    """Keep the original shuffled order in every prediction file."""
    direct = [c.item for c in cases if c.item.split != "factorial" or c.base]
    powers = [c.item for c in cases if c.item.family == "power"]
    return direct, powers


@torch.inference_mode()
def read_operands(model, name, prompts, *, trace=None):
    """Tag masked tokens. Copy each field from the unmodified request."""
    result = []
    for group in chunks(prompts):
        source = [torch.tensor(prompt_ids(p)) for p in group]
        logits = model(mask(pad(source), name))
        roles = logits.argmax(-1).tolist()
        for tokens, tags in zip(source, roles, strict=True):
            selected = tags[: len(tokens)]
            if trace is not None:
                trace.append(selected)
            fields = read_fields(tokens.tolist(), selected)
            result.append(Answer(None, fields=fields))
    return result


def operands(fields):
    if not fields.complete:
        return None
    numbers = fields.coefficient, fields.degree, fields.offset
    if any(x.denominator != 1 or abs(x) > 999999 for x in numbers):
        raise ValueError("unexpected non-integer or oversized span")
    return tuple(map(int, numbers))


@torch.inference_mode()
def raw_table(inputs, models, weights):
    """Same [1,4] shape for every unique triple. No labels or derivative features."""
    w = torch.tensor(weights, dtype=torch.float64)
    table = []
    for key in sorted(set(inputs)):
        x = torch.tensor([[*key, 1]], dtype=torch.float32)
        out = {k: model(x)[0].tolist() for k, model in models.items()}
        out["linear"] = [out["original"][0], (x.double() @ w).item()]
        if not all(math.isfinite(v) for pair in out.values() for v in pair):
            raise FloatingPointError("nonfinite operator prediction")
        table.append({"input": list(key), **out})
    return table


def files(cfg):
    """One log per decoder and tagger. Separate learned and oracle operand tables."""
    f = cfg["followup"]
    for seed in f["seeds"]:
        for name in decoders(cfg) + ["reader_" + r for r in f["readers"]]:
            yield f"{name}-{seed}.jsonl"
        for k in ("copied", "supplied", "tags"):
            yield f"{k}-{seed}.json.gz"


def panels(root, panel, commitments, study_sha, first):
    """Require preserved primary results for the same study before opening B."""
    overlap = None
    if panel == "B":
        if first is None:
            raise ValueError("supply the preserved primary results before B")
        a = read(first / "summary.json")
        prior = read(commitments / "panel_A.json")
        if (
            a["panel"] != "A"
            or a["study_sha256"] != study_sha
            or a["commitment_sha256"] != sha(prior)
            or file_sha(first / "scores.json.gz") != a["scores_file_sha256"]
        ):
            raise ValueError("primary study changed")
        previous, _ = load_panel(root / "A", "A", prior)
    elif panel != "A" or first is not None:
        raise ValueError("unexpected panel or primary results")
    commitment = read(commitments / f"panel_{panel}.json")
    cases, inventory = load_panel(root / panel, panel, commitment)
    if panel == "B":
        overlap = disjoint(previous, cases)
    return cases, {
        "panel": panel,
        "commitment_sha256": sha(commitment),
        "inventory": inventory,
        "overlap": overlap,
    }


def predict(study, lock, root, panel, output, *, commitments=ROOT, first=None):
    cfg = settings()
    torch.set_num_threads(cfg["threads"])
    summary, fits = load_lock(lock)
    output = external(output)
    if output.exists():
        raise FileExistsError(output)
    preflight(study, fits)
    cases, ident = panels(external(root), panel, commitments, sha(summary), first)
    direct, powers = cohorts(cases)
    prompts = [r.prompt for r in direct]
    strings = [r.prompt for r in powers]
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    digests = {}
    begin = time.perf_counter()
    for seed in cfg["followup"]["seeds"]:

        def model(name, seed=seed):
            return locked_model(study, fits, name, seed)

        for name in decoders(cfg):
            key = f"{name}-{seed}.jsonl"
            digests[key] = record(output / key, direct, generate(model(name), prompts))
        copied = set()
        tags = {}
        for reader in cfg["followup"]["readers"]:
            name = "reader_" + reader
            tags[reader] = []
            predictions = read_operands(model(name), name, strings, trace=tags[reader])
            key = f"{name}-{seed}.jsonl"
            digests[key] = record(output / key, powers, predictions)
            copied.update(k for p in predictions if (k := operands(p.fields)) is not None)
        key = f"tags-{seed}.json.gz"
        compress(output / key, tags)
        digests[key] = file_sha(output / key)
        operators = {k: model("units_" + k) for k in cfg["followup"]["arithmetic"]}
        # Finish and seal the learned path before the separate supplied-operand control.
        for mode in ("copied", "supplied"):
            triples = copied if mode == "copied" else {r.problem.params for r in powers}
            key = f"{mode}-{seed}.json.gz"
            compress(
                output / key,
                raw_table(triples, operators, summary["linear_control"]["weights"]),
            )
            digests[key] = file_sha(output / key)
        print(f"Panel {panel} seed {seed} predictions saved", flush=True)
    if set(digests) != set(files(cfg)):
        raise ValueError("incomplete prediction grid")
    manifest = {
        **ident,
        "version": VERSION,
        "study_sha256": sha(summary),
        "files": digests,
        "direct_prompts": len(direct),
        "reader_prompts": len(powers),
        "elapsed_with_reload": time.perf_counter() - begin,
        "peak_process_bytes": peak_bytes(),
    }
    write(output / "predictions.json", manifest)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("root", type=Path, help="external folder containing A and B")
    p.add_argument("panel", choices=("A", "B"))
    p.add_argument("output", type=Path)
    p.add_argument("--commitments", type=Path, default=ROOT)
    p.add_argument("--first", type=Path, help="preserved A score directory, required for B")
    print("Prediction lock", sha(predict(**vars(p.parse_args()))))
