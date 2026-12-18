"""Compact measurements for a fixed study. Read only the runs identified by config."""

import hashlib
import json
import statistics as stats
from pathlib import Path

from blackstar.structure import control
from blackstar.training import fingerprint
from blackstar.transfer import audit, partitions


def summary(root=Path("runs")):
    rows = partitions()
    sha = fingerprint(rows)
    report = {
        "sha256": sha,
        "partitions": audit(rows),
        "limit": 25,
        "runs": {},
        "comparisons": {},
        "affine": control(rows, False),
        "interaction": control(rows, True),
    }
    for config, folder in [
        ("transfer", "transfer"),
        ("nano", "nano-paired"),
        ("auxiliary", "auxiliary"),
    ]:
        plan = json.loads(Path(f"configs/{config}.json").read_text())
        for model in plan["models"]:
            for method in plan["methods"]:
                key = f"{model}-{method}"
                values = []
                for seed in plan["seeds"]:
                    out = root / folder / f"{key}-{seed}"
                    log = json.loads((out / "history.json").read_text())
                    meta = log["meta"]
                    if (
                        meta["task"]["sha256"] != sha
                        or log["step"] != plan["training"]["steps"]
                        or meta["settings"]["seed"] != seed
                    ):
                        raise ValueError(out)
                    scores = json.loads((out / "scores.json").read_text())
                    history = [
                        r["validation"]["train1"] for r in log["history"] if "validation" in r
                    ]
                    run = {
                        k: log[k]
                        for k in (
                            "tokens",
                            "best_step",
                            "seconds",
                            "tokens_per_second",
                            "exposure",
                        )
                    }
                    run.update(
                        parameters=meta["parameters"],
                        checkpoint=out.as_posix(),
                        last_sha256=hashlib.sha256((out / "last.pt").read_bytes()).hexdigest(),
                        forgetting=history[-1] - min(history),
                        scores={
                            k: [v["exact"], v["verified"], v["invalid"]]
                            for k, v in scores.items()
                        },
                    )
                    report["runs"][out.name] = run
                    values.append(run)
                table = {}
                for split in report["partitions"]:
                    verified = [v["scores"][split][1] for v in values]
                    table[split] = [stats.mean(verified), stats.stdev(verified)]
                table["forgetting"] = [
                    stats.mean(v["forgetting"] for v in values),
                    stats.stdev(v["forgetting"] for v in values),
                ]
                report["comparisons"][key] = table
    return report


if __name__ == "__main__":
    print(json.dumps(summary(), allow_nan=False))
