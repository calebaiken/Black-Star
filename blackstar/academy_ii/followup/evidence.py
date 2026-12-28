"""Check the portable evidence without external data. Export compact paired CSVs."""

import argparse
import csv
import math
from pathlib import Path

from ...generalization.manifest import file_sha
from ...generalization.metrics import stats
from ...generalization.partition import sha, write
from ..config import read
from ..metrics import OUTCOMES
from ..report import unpack
from . import VERSION
from .analysis import PRIMARY, curriculum
from .design import ROOT, decoders, settings
from .factorial import ROLES
from .inference import files
from .lock import compare_legacy, load_lock
from .numerics import SYSTEMS, TERMS
from .score import crosscheck

TABLES = ("curriculum", "contrasts", "readers", "arithmetic")
SLICES = ("parameter", "central_base", "central_swap", "central_wide", "base", "all")


def check_counts(data):
    for row in data["decoders"].values():
        for split, expected in (("parameter", 167), ("scalar_shift", 64), ("factorial", 288)):
            item = row[split]
            if (
                item["n"] != expected
                or sum(item[k] for k in OUTCOMES) != expected
                or item["groups"] != expected
                or item["exact"] > item["verified"]
                or sum(v["verified"] for v in item["families"].values()) != item["verified"]
            ):
                raise ValueError("decoder counts changed")
    for reader in data["readers"].values():
        for key, item in reader["cells"].items():
            tokens = reader["tokens"][key]
            if not (
                0
                <= tokens["all_tags"]
                <= item["correct_fields"]
                <= item["readable"]
                <= item["n"]
            ):
                raise ValueError("role counts changed")
        if reader["cells"]["central_base"]["n"] != 48 or reader["cells"]["all"]["n"] != 6912:
            raise ValueError("missing factorial probes")
    for op in data["arithmetic"].values():
        if op["central_base"]["n"] != 48 or op["all"]["n"] != 864:
            raise ValueError("arithmetic denominators changed")
        for row in op.values():
            for name in ("product", "decrement"):
                head = row[name]
                if (
                    head["correct"] != head["exact_integer"] + head["rounding_rescue"]
                    or head["correct"]
                    != head["rational_correct"]
                    + head["roundoff_gained"]
                    - head["roundoff_lost"]
                    or not 0 <= row["joint"] <= head["correct"] <= row["n"]
                ):
                    raise ValueError("inconsistent nearest-integer decisions")


def check_estimates(report):
    for group in ("estimates", "differences"):
        for estimates in report[group].values():
            for e in estimates.values():
                if len(e["values"]) != len(report["seeds"]) or e != {
                    **stats(e["values"]),
                    "group95": e["group95"],
                }:
                    raise ValueError("seed summary changed")
    for name, (k, a, b) in PRIMARY.items():
        effect = report["differences"][k][a + "-" + b]
        if report["primary"][name] != {"endpoint": k, "left": a, "right": b, **effect}:
            raise ValueError("primary contrast changed")
        left, right = (report["estimates"][k][m]["values"] for m in (a, b))
        if any(
            not math.isclose(x - y, z, abs_tol=1e-12, rel_tol=0)
            for x, y, z in zip(left, right, effect["values"], strict=True)
        ):
            raise ValueError("pairing changed")


def inspect(records=ROOT, commitments=ROOT):
    audit, fits = load_lock(records)
    cfg = settings()
    f = cfg["followup"]
    if audit["legacy"] != compare_legacy(fits, cfg):
        raise ValueError("legacy comparison changed")
    by_panel = {}
    for panel in f["panels"]:
        root = records / panel
        summary = read(root / "summary.json")
        saved = read(root / "predictions.json")
        data = unpack(root / "scores.json.gz")
        if (
            summary["panel"] != panel
            or summary["version"] != VERSION
            or summary["seeds"] != f["seeds"]
            or summary["resampling"] != f["bootstrap"]
            or sha(saved) != summary["prediction_sha256"]
            or summary["commitment_sha256"] != sha(read(commitments / f"panel_{panel}.json"))
            or summary["study_sha256"] != sha(audit)
            or any(
                saved[k] != summary[k]
                for k in (
                    "panel",
                    "commitment_sha256",
                    "version",
                    "study_sha256",
                    "inventory",
                    "overlap",
                )
            )
            or set(saved["files"]) != set(files(cfg))
            or summary["scores_file_sha256"] != file_sha(root / "scores.json.gz")
            or summary["scores_sha256"] != sha(data)
        ):
            raise ValueError("mismatched evidence")
        for key, arms in (
            ("decoders", decoders(cfg)),
            ("readers", f["readers"]),
            ("arithmetic", SYSTEMS),
        ):
            if set(data[key]) != {f"{name}-{seed}" for seed in f["seeds"] for name in arms}:
                raise ValueError("incomplete measurement set")
        crosscheck(data, summary)
        check_counts(data)
        check_estimates(summary)
        if data["curriculum"] != curriculum(fits, data["decoders"], cfg):
            raise ValueError("curriculum estimates changed")
        by_panel[panel] = summary, data
    return audit, fits, by_panel


def rows(panel, report, data, fits):
    for i, seed in enumerate(report["seeds"]):
        for name, metrics in data["curriculum"]["arms"].items():
            architecture, order, profile = name.split("_")
            key = f"{name}-{seed}"
            d = data["decoders"][key]
            yield (
                "curriculum",
                {
                    "panel": panel,
                    "seed": seed,
                    "architecture": architecture,
                    "order": order,
                    "rate": profile,
                    **{k: metrics[k]["values"][i] for k in sorted(metrics)},
                    **{
                        f"{split}_{k}": d[split][k]
                        for split in ("parameter", "scalar_shift", "factorial")
                        for k in ("n", "exact", *OUTCOMES)
                    },
                    "parameters": fits[key]["meta"]["parameters"],
                    "training_seconds": fits[key]["training_seconds"],
                    "peak_process_bytes": fits[key]["peak_process_bytes"],
                },
            )
        for name in report["estimates"]["fields"]:
            reader = data["readers"][f"{name}-{seed}"]
            for split in SLICES:
                m = reader["cells"][split]
                yield (
                    "readers",
                    {
                        "panel": panel,
                        "seed": seed,
                        "reader": name,
                        "slice": split,
                        "all_tags": reader["tokens"][split]["all_tags"],
                        **{k: m[k] for k in ("n", "readable", "correct_fields", *ROLES, "E")},
                        **{
                            k + "_" + r: m[k + "_" + r]
                            for r in ROLES
                            for k in ("missing", "repair", "rescue", "disrupt")
                        },
                        **{
                            s + "_" + k: m[s + "_" + k]
                            for s in SYSTEMS
                            for k in ("N", "J", "J_fields_and_answer")
                        },
                        **{
                            f"{s}_{j:03b}": m[f"{s}_{j:03b}"] for s in SYSTEMS for j in range(8)
                        },
                    },
                )
        for name in SYSTEMS:
            for split in SLICES:
                v = data["arithmetic"][f"{name}-{seed}"][split]
                yield (
                    "arithmetic",
                    {
                        "panel": panel,
                        "seed": seed,
                        "unit": name,
                        "slice": split,
                        "n": v["n"],
                        "joint": v["joint"],
                        "rational_joint": v["rational_joint"],
                        **{f"term_{k}": v["mean_decrement_terms"][k] for k in TERMS},
                        **{
                            f"{h}_{k}": v[h][k]
                            for h in ("product", "decrement")
                            for k in sorted(v[h])
                        },
                    },
                )
    for metric, tests in report["differences"].items():
        for name, e in tests.items():
            yield (
                "contrasts",
                {
                    "panel": panel,
                    "metric": metric,
                    "contrast": name,
                    "mean": e["mean"],
                    "seed_sd": e["sd"],
                    "conditional_low": e["group95"][0],
                    "conditional_high": e["group95"][1],
                    **{
                        f"seed_{s}": v
                        for s, v in zip(report["seeds"], e["values"], strict=True)
                    },
                },
            )


def export(output, records=ROOT, commitments=ROOT):
    audit, fits, panels = inspect(records, commitments)
    output.mkdir(parents=True, exist_ok=False)
    tables = {k: [] for k in TABLES}
    for k, (report, data) in panels.items():
        for name, line in rows(k, report, data, fits):
            tables[name].append(line)
    manifest = {}
    for name, lines in tables.items():
        path = output / (name + ".csv")
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(lines[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(lines)
        manifest[path.name] = {"rows": len(lines), "sha256": file_sha(path)}
    record = {
        "version": VERSION,
        "study_sha256": sha(audit),
        "reports": {k: sha(r) for k, (r, _) in panels.items()},
        "positive_in_both": {
            name: all(r["primary"][name]["mean"] > 0 for r, _ in panels.values())
            for name in PRIMARY
        },
        "tables": manifest,
    }
    write(output / "index.json", record)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=ROOT)
    p.add_argument("--commitments", type=Path, default=ROOT)
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    if args.export:
        print(export(args.export, args.records, args.commitments))
    else:
        audit, _, panels = inspect(args.records, args.commitments)
        print("Training lock", sha(audit))
        for k, (report, _) in panels.items():
            print(k, report["scores_sha256"])
