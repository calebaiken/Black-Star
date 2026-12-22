"""Read-only chronology audit for the full, unshallowed research branch.

Git can establish publication order and blob identity. It cannot establish what
a researcher knew, when local computation happened or whether a holdout was blind.
"""

import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args])


def require(ok, label):
    if not ok:
        raise ValueError(f"research history mismatch: {label}")


@lru_cache(None)
def tree(commit):
    """Map project-relative names to Git modes and object identifiers."""
    entries = git("ls-tree", "-r", "-z", commit).rstrip(b"\0").split(b"\0")
    files = {}
    for entry in entries:
        key, path = entry.split(b"\t", 1)
        files[path.decode("utf-8")] = key
    return files


def ordered(commits, positions):
    indices = []
    for sha in commits:
        require(sha in positions, "missing commit on first-parent lineage")
        indices.append(positions[sha])
    require(indices == sorted(indices), "commit order")


def unchanged(files, source, later):
    require(files, "empty selection")
    for f in files:
        require(f in source and source[f] == later.get(f), f)
    return len(files)


def first(commit, folder, tip):
    """A publication appears in one commit, and its files survive in the current tip."""
    current = tree(commit)
    items = [p for p in current if p.startswith(folder + "/")]
    history = git("rev-list", "--first-parent", "--reverse", "HEAD", "--", folder)
    require(history.decode().splitlines()[:1] == [commit], "earlier publication of " + folder)
    return unchanged(items, current, tip)


def audit(name, info, positions, tip):
    data = f"results/composition/{name}"
    c = info["commits"]
    sequence = ["design", "protocol", "scoring"]
    if name != "manifold":
        sequence.extend(("pilot_lock", "confirm_lock"))
    sequence.extend(("pilot_first_scores", "confirm_first_scores", "repeat"))
    ordered([c[key] for key in sequence], positions)
    protocol = "COMPOSITION_PROTOCOL.md"
    old = git("show", c["protocol"] + ":" + protocol).rstrip()
    require(git("show", "HEAD:" + protocol).startswith(old), "registered protocol changed")
    design = tree(c["design"])
    unchanged([info["config"]], design, tip)
    files = first(c["design"], data + "/design", tip)
    if name == "algebra":
        unchanged([data + "/prior.json.gz"], design, tip)
    frozen = tree(c["scoring"])
    if name != "manifold":
        require(
            positions[c["confirm_lock"]] < positions[c["pilot_first_scores"]],
            "scores before lock",
        )
        # Later study implementations can add new files. All library code already
        # present at scoring registration must be identical in the inference archive.
        code = [f for f in frozen if f.startswith("blackstar/") and f.endswith(".py")]
        unchanged(code, frozen, tree(c["confirm_lock"]))
        for stage in ("pilot", "confirm"):
            lock = c[stage + "_lock"]
            first(lock, f"{data}/{stage}", tip)
            require(f"{data}/{stage}/lock.json" in tree(lock), "absent fit lock")
    else:
        require(positions[c["scoring"]] < positions[c["pilot_first_scores"]], "late controls")
        unchanged(["blackstar/composition/manifold.py"], frozen, tree(c["pilot_first_scores"]))
    total = 0
    for stage in ("pilot", "confirm"):
        directory = f"{data}/{stage}" + ("/evaluation" if name != "manifold" else "")
        total += first(c[stage + "_first_scores"], directory, tip)
    unchanged([data + "/repeat.json"], tree(c["repeat"]), tip)
    print(f"{name} · {files} design files and {total} first score files unchanged")
    return total


def main():
    state = json.loads(Path("PROJECT_STATE.json").read_bytes())["experiments"]["composition-1"]
    lineage = git("rev-list", "--first-parent", "--reverse", "HEAD").decode().splitlines()
    positions = {sha: i for i, sha in enumerate(lineage)}
    base = state["base"]
    require(
        re.fullmatch("[0-9a-f]{40}", base) and base in positions,
        "base absent, use a full clone of the research branch",
    )
    original, tip = tree(base), tree("HEAD")
    previous = [f for f in original if f.startswith(("configs/", "results/"))]
    print("Prior results and configurations unchanged", unchanged(previous, original, tip))
    count = 0
    for name, info in state["studies"].items():
        count += audit(name, info, positions, tip)
    print("First score files across all stages", count)


if __name__ == "__main__":
    main()
