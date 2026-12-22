"""Check published chronology and historical blobs in a complete first-parent Git checkout.

This establishes commit order and content. It cannot demonstrate external blinding.
"""

import json
from pathlib import Path

from .audit_composition_commits import first, git, ordered, require, tree, unchanged


def audit(name, info, positions, tip):
    folder = "results/jepa/" + name
    c = info["commits"]
    phase_keys = ("pilot_lock", "pilot_scores", "selection", "confirm_lock", "confirm_scores")
    ordered([c[k] for k in ("protocol", "design", "scoring", *phase_keys)], positions)
    require(len({c[k] for k in phase_keys}) == len(phase_keys), "stage boundaries")
    require(positions[c["scoring"]] < positions[c["pilot_lock"]], "late scorer")
    protocol = info["protocol"]
    for key in ("protocol", "scoring"):
        at_registration = git("show", c[key] + ":" + protocol).rstrip()
        require(git("show", "HEAD:" + protocol).startswith(at_registration), "protocol altered")
    unchanged([info["config"]], tree(c["design"]), tip)
    count = first(c["design"], f"{folder}/design", tip)
    scorer = tree(c["scoring"])
    sources = [p for p in scorer if p.startswith("blackstar/") and p.endswith(".py")]
    extra = {
        "harmonic": [],
        "transfer": ["examples/transfer_jepa_probes.py"],
        "trees": ["examples/jepa_tree_effects.py"],
    }[name]
    sources.extend(extra)
    for stage in ("pilot", "confirm"):
        lock = c[stage + "_lock"]
        scores = c[stage + "_scores"]
        unchanged(sources, scorer, tree(lock))
        unchanged(sources, scorer, tree(scores))
        count += first(lock, f"{folder}/{stage}", tip)
        count += first(scores, f"{folder}/{stage}/evaluation", tip)
    chosen = f"{folder}/selection.json"
    require(chosen not in tree(c["pilot_scores"]), "preexisting selection")
    unchanged([chosen], tree(c["selection"]), tip)
    print(name, count + 1, "unchanged design, fit and evaluation files")


def main():
    info = json.loads(Path("PROJECT_STATE.json").read_bytes())["experiments"]["jepa-1"]
    sequence = git("rev-list", "--first-parent", "--reverse", "HEAD").decode().splitlines()
    positions = {commit: i for i, commit in enumerate(sequence)}
    require(info["base"] in positions, "base absent in this clone")
    parent = tree(info["base"])
    tip = tree("HEAD")
    previous = [p for p in parent if p.startswith(("results/", "configs/"))]
    print("Archived PR #6 files", unchanged(previous, parent, tip))
    for name, value in info["studies"].items():
        audit(name, value, positions, tip)


if __name__ == "__main__":
    main()
