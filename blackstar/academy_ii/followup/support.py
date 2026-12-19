"""Distinguish input novelty before and after the learned reader's input transform."""

from collections import defaultdict

import torch

from ...generalization.followup import pad
from ...generalization.interfaces import read_fields
from . import roles
from .factorial import index
from .train import make_task, mask


def catalogue(cfg, reader):
    """All six layouts are visited five times in the varied arms for every seed."""
    task, _ = make_task(cfg, "reader_" + reader, cfg["followup"]["seeds"][0])
    indices = {i for step in task.selection for i in step}
    if indices != set(range(len(task.x))):
        raise ValueError("reader did not see all scheduled variants")
    support = defaultdict(set)
    for i in indices:
        keep = task.y[i] != -100
        support[tuple(task.x[i, keep].tolist())].add(tuple(task.y[i, keep].tolist()))
    return dict(support)


def patterns(reference, reader):
    tokens = [torch.tensor(ids) for ids, _ in reference]
    x = mask(pad(tokens), "reader_" + reader)
    return [tuple(t[: len(v)].tolist()) for t, v in zip(x, tokens, strict=True)]


def analyze(cases, directory, manifest, cfg):
    subset = [c for c in cases if c.item.family == "power"]
    cells, _, _ = index(subset)
    reference = [roles.reference(c) for c in subset]
    fields = [read_fields(ids, labels) for ids, labels in reference]
    f = cfg["followup"]
    logs = {s: roles.recover(directory, manifest, s, f["readers"]) for s in f["seeds"]}
    results = {}
    for reader in f["readers"]:
        support = catalogue(cfg, reader)
        keys = patterns(reference, reader)
        seen = [k in support for k in keys]
        same = [
            tuple(tags) in support.get(key, ())
            for key, (_, tags) in zip(keys, reference, strict=True)
        ]
        metrics = {}
        for seed in f["seeds"]:
            exact, correct = [], []
            for (ids, y), pred, truth in zip(
                reference, logs[seed][reader], fields, strict=True
            ):
                exact.append(pred == y)
                correct.append(read_fields(ids, pred) == truth)
            metrics[str(seed)] = exact, correct
        strata = {}
        for k, indices in cells.items():
            if k.startswith("cell/"):
                continue
            summary = {
                "n": len(indices),
                "unique_inputs": len({keys[i] for i in indices}),
                "training_layout_and_tags": sum(same[i] for i in indices),
            }
            for status in ("seen", "new"):
                chosen = [i for i in indices if seen[i] == (status == "seen")]
                summary[status] = {
                    "n": len(chosen),
                    "counts": {
                        seed: {
                            "exact_tags": sum(exact[i] for i in chosen),
                            "correct_fields": sum(correct[i] for i in chosen),
                        }
                        for seed, (exact, correct) in metrics.items()
                    },
                }
            strata[k] = summary
        results[reader] = {
            "different_training_inputs": len(support),
            "conflicting_inputs": sum(len(y) > 1 for y in support.values()),
            "strata": strata,
        }
    return results
