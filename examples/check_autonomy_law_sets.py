"""Exploratory confidence sets, on released graph panels only. No trained classifiers."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from blackstar.autonomy.compatibility import observe
from blackstar.autonomy.design import Study
from blackstar.autonomy.fields import Episode
from blackstar.composition.analysis import summarize, table
from blackstar.generalization.partition import sha
from blackstar.geometry.records import publish
from examples.repeat_composition import require


def infer(study, stage):
    plan = study.configuration()
    results = {}
    for panel, inputs in study.data(stage, "test")["graph"].items():
        batch = Episode.decode(inputs, "graph")
        sigma = plan["noise"] if panel == "noise" else 0.0
        results[panel] = {
            str(count): [asdict(s) for s in observe(batch, count, sigma)]
            for count in (1, 2, 4, 9)
        }
    return results


def grade(study, stage, results):
    refs = study.data(stage, "reference")["graph"]
    for panel, forecasts in results.items():
        ref = refs[panel]
        for length, out in forecasts.items():
            for i, (episode, g, name) in enumerate(
                zip(out, ref["groups"], ref["names"], strict=True)
            ):
                families = episode["families"]
                known = panel != "novel"
                included = name in families
                if panel not in ("noise", "novel"):
                    require(included, "clean generating law dropped")
                    if length == "1":
                        require(len(families) > 1, "unexpected unique classification")
                if "push" in families:
                    require("core" in families, "lost a cone face")
                sign = "attractive" if i % 4 < 2 else "repulsive"
                yield {
                    "study": study.name,
                    "stage": stage,
                    "panel": panel,
                    "prefix": int(length),
                    "sign": sign,
                    "family": name,
                    "group": g,
                    "set": "+".join(families) or "outside",
                    "metrics": {
                        "size": len(families),
                        "rank": episode["rank"],
                        "empty": not families,
                        "multiple": len(families) > 1,
                        "singleton": len(families) == 1,
                        "included": included if known else None,
                        "wrong_singleton": len(families) == 1 and not included,
                    },
                }


def audit(work, destination):
    torch.set_num_threads(1)
    destination.mkdir(parents=True, exist_ok=False)
    panels = []
    counts = Counter()
    records = {}
    for name in ("laws", "response"):
        study = Study(name, work / name)
        for stage in ("pilot", "confirm"):
            data = infer(study, stage)
            records[name + "/" + stage] = sha(data)
            for r in grade(study, stage, data):
                label = [r[k] for k in ("study", "stage", "panel", "prefix")]
                counts[(*label, r["sign"], r["family"], r["set"])] += 1
                for sign in ("both", r["sign"]):
                    panels.append(
                        dict(
                            zip(
                                ("study", "stage", "panel", "prefix", "sign", "group"),
                                [*label, sign, r["group"]],
                                strict=True,
                            )
                        )
                        | r["metrics"]
                    )
    keys = ["study", "stage", "panel", "prefix", "sign"]
    groups = list(summarize(panels, [*keys, "group"]))
    for row in groups:
        require(row.pop("runs") == (4 if row["sign"] == "both" else 2), "group size")
    # Equal weight for each graph, independent of the number of reported signs.
    summary = list(summarize(groups, keys))
    for entry in summary:
        entry["groups"] = entry.pop("runs")
    table(destination / "sets.csv", summary)
    table(
        destination / "composition.csv",
        [
            dict(zip([*keys, "family", "retained", "episodes"], [*k, n], strict=True))
            for k, n in sorted(counts.items())
        ],
    )
    publish(
        destination / "checks.json",
        {
            "predictions_sha256": records,
            "group_means_sha256": sha(groups),
            "rows": sum(counts.values()),
            "source": "released graph histories only, supplied noise standard deviation",
            "prefixes": [1, 2, 4, 9],
            "nominal_marginal_coverage": 0.95,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("first", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    audit(args.first, args.output)
