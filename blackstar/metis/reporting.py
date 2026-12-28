"""Recount stored decisions, bootstrap paired cases and optionally rerun the scientific checks."""

from dataclasses import asdict

import numpy as np

from ..autonomy.search_score import recheck
from ..generalization.partition import sha
from ..geometry.records import publish, read
from .analysis import holm, metrics
from .experiment import TASKS, measure, prepare


def recount(root, split):
    results = {}
    for d in TASKS:
        data = read(root / f"{d}-development.json.gz")["data"]
        rows = (
            read(root / f"{d}-confirmation.json.gz") if split == "confirmation" else data[split]
        )
        runs = read(root / f"{d}-{split}-predictions.json.gz")
        results[d] = metrics(d, data, rows, runs)
    adjusted = holm([v["primary"]["p"] for v in results.values()])
    for d, p in zip(results, adjusted, strict=True):
        results[d]["primary"]["holm"] = p
    return results


def report(root):
    from .figures import draw

    for split in ("development", "confirmation"):
        if not (root / f"proof-{split}-predictions.json.gz").exists():
            if split == "development":
                raise ValueError("evaluate first")
            continue
        result = recount(root, split)
        path = root / f"{split}.json.gz"
        if not path.exists():
            publish(path, result)
        elif result != read(path):
            raise ValueError("summary differs from first result")
        draw(root, split, result)
        for d, v in result.items():
            print(split, d, v["primary"]["interval"], "Holm", v["primary"]["holm"])


def replay(root):
    """Recompute numerical decisions and recheck every accepted trace, without a router."""
    profile = read(root / "fit.json")["profile"]
    confirm = (root / "confirmation.json.gz").exists()
    for split in ("development", "confirmation") if confirm else ("development",):
        if recount(root, split) != read(root / f"{split}.json.gz"):
            raise ValueError("recount failed")
    for domain in TASKS:
        bank, models, _ = prepare(domain, profile, confirm)
        records = read(root / f"{domain}-development.json.gz")["data"]
        if confirm:
            records["confirmation"] = read(root / f"{domain}-confirmation.json.gz")
        n = checks = 0
        for split, cases in bank.items():
            for case, row in zip(cases, records[split], strict=True):
                if sha(asdict(case[0])) != row["key"] or row["meta"] != case[-1]:
                    raise ValueError("changed request or block")
                for action, stored in row["outcomes"].items():
                    new = measure(domain, case, action, models)
                    for key in new.keys() - {"cpu", "rss", "metrics", "proof", "cost"}:
                        if stored[key] != new[key]:
                            raise ValueError(f"{domain} {action} {key} mismatch")
                    if domain == "proof":
                        if stored["success"]:
                            checks += recheck(stored["proof"])
                        if sha(new["proof"]) != sha(stored["proof"]):
                            raise ValueError("proof mismatch")
                    else:
                        for k, v in new["metrics"].items():
                            np.testing.assert_allclose(
                                stored["metrics"][k], v, rtol=1e-8, atol=1e-11
                            )
                    n += 1
        print(f"{domain} replayed {n} outcomes, {checks} stored steps", flush=True)
