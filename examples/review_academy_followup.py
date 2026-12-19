"""Review the released study with Python alone. No imports from Black Star or site packages."""

import argparse
from pathlib import Path
from statistics import mean

from .audit_academy_answers import audit as answer_audit
from .audit_academy_answers import render
from .audit_academy_arithmetic import audit as arithmetic_audit
from .audit_academy_followup import audit as recount
from .audit_academy_followup import read
from .audit_academy_order import audit as order_audit
from .audit_academy_order import digest
from .audit_academy_patterns import audit as pattern_audit
from .check_artifacts import compare

RECORDS = Path("results/academy_ii_followup")


def review(records=RECORDS, external=None):
    orders = order_audit(records)
    if orders != read(records / "order_audit.json"):
        raise ValueError("schedule audit changed")
    index = read(records / "tables/index.json")
    checks = compare(records / "tables", ((k, v["sha256"]) for k, v in index["tables"].items()))
    if checks["matched"] != 4 or checks["errors"]:
        raise ValueError("CSV tables changed")
    diagnostics = read(records / "diagnostics.json.gz")
    if not orders["study_sha256"] == index["study_sha256"] == diagnostics["study_sha256"]:
        raise ValueError("inconsistent training references")
    for panel in ("A", "B"):
        report = read(records / panel / "summary.json")
        if (
            digest(report) != index["reports"][panel]
            or report["study_sha256"] != index["study_sha256"]
            or report["scores_sha256"] != digest(read(records / panel / "scores.json.gz"))
            or report["prediction_sha256"] != digest(read(records / panel / "predictions.json"))
            or report["commitment_sha256"] != digest(read(records / f"panel_{panel}.json"))
            or report["scores_sha256"] != diagnostics["panels"][panel]["scores_sha256"]
        ):
            raise ValueError("panel or score commitment changed")
    numeric = arithmetic_audit(records)
    if numeric != read(records / "arithmetic_audit.json"):
        raise ValueError("arithmetic invariance counts changed")
    counts = numeric["verdicts"]
    result = {
        "fits": orders["fits"],
        "tables": checks["matched"],
        "decrement": dict(counts),
        "coefficient_effect": {
            name: counts["coefficient"] for name, counts in numeric["contrasts"].items()
        },
    }
    if external is not None:
        primary = recount(external, records)
        if primary != read(records / "recount.json"):
            raise ValueError("raw recount differs")
        patterns = pattern_audit(external, records)
        if patterns != read(records / "pattern_audit.json"):
            raise ValueError("role or layout recount differs")
        answers = answer_audit(external, records)
        if render(answers) != (records / "answer_audit.csv").read_bytes():
            raise ValueError("literal answers or reassignment counts changed")
        result["responses"] = sum(row[4] for row in answers)
        result["external"] = primary["external"]["matched"]
        result["copies"] = sum(
            fit["copies_checked"]
            for p in patterns["panels"].values()
            for fit in p["fits"].values()
        )
        result["differences"] = {
            panel: {
                k: mean(seed["paired_differences"][k] for seed in data["by_seed"].values())
                for k in ("order", "extraction", "arithmetic")
            }
            for panel, data in primary["panels"].items()
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--external", type=Path, help="extracted external archive, outside Git")
    p.add_argument("--records", type=Path, default=RECORDS)
    report = review(**vars(p.parse_args()))
    print(
        f"{report['fits']} decoder records, {report['tables']} CSV files and both panel digests matched"
    )
    c = report["decrement"]
    print(
        f"Decrement bounds, {c['correct']} correct, {c['wrong']} wrong, {c['unresolved']} unresolved"
    )
    for name, row in report["coefficient_effect"].items():
        print(
            f"Adding 1800 to a changed {row['changed']} of {row['pairs']} rounded "
            f"exponents with {name} weights ({row['unresolved']} unresolved)"
        )
    if "external" not in report:
        print("Raw predictions skipped. Pass --external to recount both panels.")
    else:
        print(
            f"{report['external']} archived files matched, {report['copies']} field predictions "
            f"and {report['responses']} direct responses checked"
        )
        print("Mean paired differences in percentage points (literal decoder grade)")
        for panel, d in report["differences"].items():
            print(panel, "  ".join(f"{k} {100 * v:+.2f}" for k, v in d.items()))
