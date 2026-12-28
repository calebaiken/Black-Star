"""Optional regression. Use the released A/B panel and its exact unchanged grader."""

from collections import Counter
from time import process_time

import torch

from ..conjecture.ir import Candidate
from ..conjecture.panel_models import Search, fit
from ..conjecture.panel_run import CHALLENGE_SEED, training_data
from ..conjecture.panel_trials import EVENT, trial
from ..conjecture.panels import affine_key, panel, program_terms
from ..discovery.transfer import features
from ..geometry.records import publish
from .experiment import PROFILES

METHODS = ("A0", "A8", "A4", "uniform", "shortest")


def evaluate(case, search, seed):
    record = trial(case, search, seed, 16, None)
    events = [dict(zip(EVENT, row, strict=True)) for row in record["events"]]
    good = [e for e in events if e["status"] == "verified"]
    distinct = set()
    for e in good:
        poly = program_terms(Candidate(case.domain, e["terms"]))
        distinct.add(affine_key(poly) if case.domain == "B" else poly)
    return {
        "success": bool(good),
        "verified": len(good),
        "planted": any(e["planted"] for e in good),
        "distinct": len(distinct),
        "independent": sum(e["independent"] for e in good),
        "independent_of_plant": sum(e["independent_of_plant"] for e in good),
        "calls": sum(e["status"] in ("refuted", "verified") for e in events),
        "generated": len(events),
        "scored": record["pool_scored"],
        "generation_cpu": record["inference_cpu_s"],
        "cpu": record["total_cpu_s"],
        "events": [[e["terms"], e["status"]] for e in events],
    }


def study(root, profile):
    static = panel()
    rows = static + panel(("S6",), CHALLENGE_SEED, static)
    results = []
    for domain in ("A", "B"):
        pairs = training_data(rows, domain)
        validation = [e for e in rows if e.domain == domain and e.split == "validation"]
        test = [e for e in rows if e.domain == domain and e.split.startswith("S")]
        for seed in PROFILES[profile].seeds:
            searches = {}
            for name in METHODS:
                model = fit(domain, name, seed, pairs)[0] if name in ("A4", "A8") else None
                searches[name] = Search(domain, name, model, [set(c.terms) for _, c in pairs])

            def outcomes(items, searches=searches, seed=seed):
                return [{a: evaluate(e, s, seed) for a, s in searches.items()} for e in items]

            dev = outcomes(validation)
            targets = torch.tensor(
                [[row[a]["success"] for a in METHODS] for row in dev], dtype=torch.float32
            )
            best = int(targets.sum(0).argmax())
            x = torch.stack([features(e.observation) for e in validation])
            # Only four validation parents. A nearest-neighbor routing diagnostic avoids
            # fitting another network on these public cases. First tie favors exact.
            choices = []
            for e in test:
                start = process_time()
                nearest = (x - features(e.observation)).square().sum(1).argmin()
                a = METHODS[int(targets[nearest].argmax())]
                cost = process_time() - start
                choices.append(
                    {"action": a, "routing": cost, "grade": evaluate(e, searches[a], seed)}
                )
            grades = outcomes(test)
            for choice, row in zip(choices, grades, strict=True):
                if choice["grade"]["events"] != row[choice["action"]]["events"]:
                    raise ValueError("conjecture replay mismatch")
            counts = Counter(a for row in grades for a in METHODS if row[a]["success"])
            print(domain, seed, dict(counts), flush=True)
            results.append(
                {
                    "domain": domain,
                    "seed": seed,
                    "fixed": METHODS[best],
                    "validation": dev,
                    "keys": [e.uid for e in test],
                    "splits": [e.split for e in test],
                    "selections": choices,
                    "outcomes": grades,
                }
            )
    publish(root / "conjecture.json.gz", results)
