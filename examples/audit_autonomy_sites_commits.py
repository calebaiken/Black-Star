"""Check the new occurrence release independently of the earlier study catalog."""

import json
from pathlib import Path

from .audit_autonomy_commits import check_code, first_file
from .audit_composition_commits import first, git, ordered, require, tree, unchanged


def main():
    root = "results/autonomy/sites"
    info = json.loads(Path(root, "lineage.json").read_text(encoding="utf8"))
    sequence = [
        "protocol",
        "design",
        "audit",
        "pilot_lock",
        "pilot_scores",
        "decision",
        "confirm_lock",
        "confirm_scores",
        "tables",
        "explanation_spec",
        "explanation_method",
        "explanation",
        "abstentions",
        "replay",
    ]
    history = git("rev-list", "--first-parent", "--reverse", "HEAD").decode().splitlines()
    positions = {sha: i for i, sha in enumerate(history)}
    revisions = [info[k] for k in sequence]
    require(len(set(revisions)) == len(sequence), "distinct gates")
    ordered(revisions, positions)
    tip = tree("HEAD")
    for path in ("AUTONOMOUS_OCCURRENCE_PROTOCOL.md", "configs/autonomy_sites.json"):
        first_file(path, info["protocol"], tip)
    first(info["design"], root + "/design", tip)
    first_file(root + "/groups.json", info["design"], tip)
    src = ["examples/audit_autonomy_sites.py", "examples/run_autonomy_sites.py"]
    unchanged(src, tree(info["design"]), tip)
    unchanged(["examples/review_autonomy_sites.py"], tree(info["audit"]), tip)
    for revision in revisions[2:]:
        check_code(info["design"], revision)
    for stage in ("pilot", "confirm"):
        first(info[stage + "_lock"], f"{root}/{stage}/lock", tip)
        first(info[stage + "_scores"], f"{root}/{stage}/review", tip)
    first_file(root + "/decision.json", info["decision"], tip)
    first(info["tables"], root + "/overview", tip)
    first_file("AUTONOMOUS_OCCURRENCE_AUDIT.md", info["explanation_spec"], tip)
    explanation = "examples/explain_autonomy_sites.py"
    unchanged([explanation], tree(info["explanation_method"]), tree(info["explanation"]))
    unchanged([explanation], tree(info["abstentions"]), tip)
    for item in ("explanation", "abstentions", "replay"):
        first_file(f"{root}/{item}.json", info[item], tip)
    print("sites: registered controls, paired groups, first decisions, tables and replay")


if __name__ == "__main__":
    main()
