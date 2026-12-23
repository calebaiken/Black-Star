"""Count the local mistakes hidden by exact execution on the paired leaf-exchange study."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from blackstar.autonomy.calculus import RULES, STOP, operators, propose, request
from blackstar.autonomy.design import Study
from blackstar.autonomy.programs_score import adjudicate
from blackstar.geometry.records import publish, read, require_hash
from examples.repeat_composition import require


def classify(item, ref, actual):
    scores, _ = adjudicate(item, ref, actual)
    tree = request(**item).expression
    canonical = ref["program"]
    simplified = []
    sites = Counter()
    opportunities = 0
    for i, ((_, _, _, node), p, t) in enumerate(
        zip(operators(tree), actual["program"], canonical, strict=True)
    ):
        opportunities += 1
        simplified.append(p)
        if p == t:
            continue
        sites["inner" if i else "root"] += 1
        if t[1] == STOP and p == [0, RULES[node.op], 0, 0]:
            sites["inactive_nonstop"] += 1
            simplified[-1] = t
        elif any(x > y for x, y in zip(p[2:], t[2:], strict=True)):
            sites["extra_edge"] += 1
        elif any(x < y for x, y in zip(p[2:], t[2:], strict=True)):
            sites["lost_edge"] += 1
        elif p[0] != t[0]:
            sites["expansion_only"] += 1
        else:
            sites["other_rule"] += 1
    # A well-typed rule with all derivative inputs zero computes zero at this site.
    # This also holds for an unbound power. Compare the complete resulting answer
    # and refusal status without changing either the label or the original score.
    result = propose(**item, program=simplified)
    require(
        (actual["status"], actual["answer"]) == (result["status"], result["answer"]),
        "changed response",
    )
    require(bool(sites) == (not scores["joint"]), "wrong structural judgment")
    return {
        "expressions": 1,
        "sites": opportunities,
        "wrong_program": int(bool(sites)),
        "verified": int(scores["verified"]),
        "masked": int(scores["masked_error"]),
        "propagated": int(scores["propagated_error"]),
        "inactive_only": int(bool(sites) and simplified == canonical),
        **sites,
    }


def study_result(first, stage):
    study = Study("reach", first / "reach")
    inputs = study.data(stage, "test")
    refs = study.data(stage, "reference")
    path = study.archive / stage / "review"
    ledger = read(path / "inference.json.gz")
    analysis = read(path / "analysis.json")
    require_hash(
        {k: v["outputs_sha256"] for k, v in ledger.items()},
        analysis["outputs_sha256"],
        "inference",
    )
    totals = defaultdict(Counter)
    for job, meta in ledger.items():
        name, seed = job.split("-")[:2] if "-" in job else (job, "0")
        outputs = read(study.root / stage / "predictions" / (job + ".json.gz"))["outputs"]
        require_hash(outputs, meta["outputs_sha256"], job)
        require(len(outputs) == 2 * len(refs) == 2 * len(inputs), "count mismatch")
        for i, (views, ref) in enumerate(zip(inputs, refs, strict=True)):
            for j, (view, answer) in enumerate(zip(views, ref["answers"], strict=True)):
                out = outputs[2 * i + j]
                counts = classify(view, answer, out)
                totals[name, int(seed), ref["panel"], answer["partner"]].update(counts)
    return [
        {"arm": a, "seed": s, "panel": p, "partner": k, **r}
        for (a, s, p, k), r in sorted(totals.items())
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("first", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    publish(args.output, {s: study_result(args.first, s) for s in ("pilot", "confirm")})
