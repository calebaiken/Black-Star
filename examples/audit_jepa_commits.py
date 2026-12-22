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
    count += 1
    if name == "transfer":
        ordered([c["confirm_scores"], c["frozen_probe_transfer"]], positions)
        count += unchanged(
            [info["frozen_probe_transfer"]], tree(c["frozen_probe_transfer"]), tip
        )
    if name == "trees":
        for phase in ("pilot", "confirm"):
            commit = c[phase + "_templates"]
            ordered([c[phase + "_scores"], commit], positions)
            count += unchanged([info[phase]["templates"]], tree(commit), tip)
    print(name, count, "unchanged design, fit and evaluation files")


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
    replay = info["repeat"]
    paths = [replay[k] for k in ("record", "wheel_replay", "decoded_state", "deployment")]
    print("Replay records", unchanged(paths, tree(replay["commit"]), tip))
    wheel = json.loads(git("show", "HEAD:" + replay["record"]))["source_commit"]
    h, t, x = [info["studies"][n]["commits"] for n in ("harmonic", "transfer", "trees")]
    ordered(
        [
            info["base"],
            h["protocol"],
            h["pilot_scores"],
            t["protocol"],
            h["confirm_scores"],
            x["protocol"],
            x["confirm_scores"],
            wheel,
            replay["commit"],
        ],
        positions,
    )
    # Bound the code identity check to the registered work so future research can evolve.
    scorer = tree(x["scoring"])
    package = [p for p in scorer if p.startswith("blackstar/") or p == "pyproject.toml"]
    print("Scoring and wheel source files", unchanged(package, scorer, tree(wheel)))
    followup = info["exploratory"]["frozen_encoders"]
    ordered([replay["commit"], *followup["commits"]], positions)
    for key, commit in zip(
        ("plan", "method", "observations"), followup["commits"], strict=True
    ):
        unchanged([followup[key]], tree(commit), tip)
    print("Exploratory phase plan, method and first record checked after scoring")
    kernels = info["exploratory"]["cpu_kernels"]
    method, record = kernels["commits"]
    ordered([replay["commit"], method, record], positions)
    unchanged(
        [kernels["method"], "examples/check_jepa_backbones.py"], tree(method), tree(record)
    )
    unchanged([kernels["observations"]], tree(record), tip)
    print("CPU comparison code preceded the deployment records")

    second = info["packaging"]
    checks = json.loads(git("show", "HEAD:" + second["record"]))
    corrected = checks["wheel"]["source_commit"]
    ordered([replay["commit"], corrected, second["commit"]], positions)
    archive = tree(second["commit"])
    paths = [second[k] for k in ("record", "wheel_replay", "backward_replay")]
    print("Packaging and backward replay records", unchanged(paths, archive, tip))

    # Only the inherited Academy II path guard changed between installed builds.
    before, after = tree(wheel), tree(corrected)
    combined = before.keys() | after.keys() | archive.keys()
    library = sorted(p for p in combined if p.startswith("blackstar/") or p == "pyproject.toml")
    changed = [p for p in library if before.get(p) != after.get(p)]
    require(changed == checks["fix"]["files"], "unexpected library change")
    unchanged(library, after, archive)


if __name__ == "__main__":
    main()
