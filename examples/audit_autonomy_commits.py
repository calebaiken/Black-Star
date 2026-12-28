"""Check the first-parent order and blob identities in an unshallowed checkout.

Git can attest to revisions. It cannot prove blinding, compute times or what
anyone saw before committing. The analysis receipts cover separate questions.
"""

import json
from pathlib import Path

from .audit_composition_commits import first, git, ordered, require, tree, unchanged

ROOT = "results/autonomy"
COMMON = "AUTONOMOUS_INTELLIGENCE_PROTOCOL.md"
FOLLOW = "AUTONOMOUS_IDENTIFICATION_FOLLOWUPS.md"
LIBRARY = "blackstar/"
DESIGN = LIBRARY + "autonomy/design.py"
KEYS = (
    "protocol",
    "design",
    "scoring",
    "pilot_lock",
    "pilot_scores",
    "decision",
    "confirm_lock",
    "confirm_scores",
)


def check_protocol(protocol, revision):
    original = git("show", f"{revision}:{protocol}").rstrip()
    require(
        original and git("show", f"HEAD:{protocol}").startswith(original), "edited protocol"
    )


def library(source):
    return [p for p in source if p.startswith(LIBRARY) or p == "pyproject.toml"]


def check_code(source, revision):
    """The sole later modification allowed in scientific library code is registering new studies."""
    dest = tree(revision)
    unchanged([p for p in library(tree(source)) if p != DESIGN], tree(source), dest)
    before, after = (git("show", f"{rev}:{DESIGN}").splitlines() for rev in (source, revision))
    require(len(before) == len(after), "design length")
    for a, b in zip(before, after, strict=True):
        if a != b:
            require(
                a.startswith(b"STUDIES = (") and b.startswith(a[:-1] + b", "), "design change"
            )


def first_file(path, revision, tip):
    log = (
        git("rev-list", "--reverse", "--first-parent", "HEAD", "--", path).decode().splitlines()
    )
    require(log == [revision], path)
    return unchanged([path], tree(revision), tip)


def check_study(study, commits, positions, tip, replay):
    path = f"{ROOT}/{study}"
    ordered([commits[k] for k in KEYS], positions)
    ordered([commits["confirm_scores"], replay], positions)
    require(len({commits[k] for k in KEYS[2:]}) == 6, "stage separation")
    protocol = FOLLOW if study in ("reach", "response", "routes") else COMMON
    for k in ("protocol", "design", "scoring"):
        check_protocol(protocol, commits[k])
    frozen = tree(commits["design"])
    config = commits.get("config", commits["design"])
    ordered([commits["protocol"], config, commits["design"]], positions)
    count = first_file(f"configs/autonomy_{study}.json", config, tip)
    count += first(commits["design"], f"{path}/design", tip)
    # Between design and the common smoke-path commit, adapter dispatch and
    # smoke loading evolved. Compare all study-specific sources and shared
    # scoring code, then check the entire library from the pre-fit gate.
    code = [p for p in library(frozen) if p not in (DESIGN, LIBRARY + "autonomy/run.py")]
    for suffix in ("", "_score", "_data"):
        require(f"{LIBRARY}autonomy/{study}{suffix}.py" in code, study + suffix)
    unchanged(code, frozen, tree(commits["scoring"]))
    for stage in ("pilot", "confirm"):
        lock = commits[stage + "_lock"]
        results = commits[stage + "_scores"]
        for rev in (lock, results):
            check_code(commits["scoring"], rev)
        count += first(lock, f"{path}/{stage}/lock", tip)
        count += first(results, f"{path}/{stage}/review", tip)
        if study == "programs":
            order = commits[stage + "_order"]
            ordered([lock, order, results], positions)
            check_code(commits["scoring"], order)
            count += first(order, f"{path}/{stage}/order", tip)
    count += first_file(f"{path}/decision.json", commits["decision"], tip)
    check_code(commits["scoring"], replay)
    print(study, count, "frozen config, designs, fits, decisions and scores")


def check_height(positions, tip, prerequisite):
    folder = ROOT + "/height"
    c = json.loads(Path(folder, "lineage.json").read_bytes())
    stages = (
        "protocol",
        "traversal",
        "design",
        "pilot",
        "decision",
        "confirm",
        "diagnosis",
        "wheel",
    )
    ordered([prerequisite, *[c[name] for name in stages]], positions)
    require(len(set(c.values())) == len(stages), "distinct depth gates")
    for k in ("protocol", "design"):
        check_protocol(FOLLOW, c[k])
    first_file("configs/autonomy_height.json", c["design"], tip)
    first_file(folder + "/groups.json", c["design"], tip)
    first(c["design"], folder + "/design", tip)
    first_file(folder + "/decision.json", c["decision"], tip)
    first_file(folder + "/checks.json", c["diagnosis"], tip)
    unchanged(["blackstar/autonomy/traversal.py"], tree(c["traversal"]), tree(c["design"]))
    methods = ["examples/evaluate_autonomy_height.py", "examples/audit_autonomy_height.py"]
    for key in ("pilot", "confirm", "wheel"):
        check_code(c["design"], c[key])
        unchanged(methods, tree(c["design"]), tree(c[key]))
        if key != "wheel":
            first(c[key], folder + "/" + key, tip)
    print(
        "height: committed protocol, traversal, design, pilot, decision, confirmation and check"
    )


def main():
    meta = json.loads(Path(ROOT, "chronology.json").read_bytes())
    line = git("rev-list", "--first-parent", "--reverse", "HEAD").decode().splitlines()
    positions = {k: i for i, k in enumerate(line)}
    base, replay = meta["base"], meta["wheel_source"]
    ordered([base, replay], positions)
    prior, tip = tree(base), tree("HEAD")
    inherited = [p for p in prior if p.startswith(("configs/", "results/"))]
    print("Parent results and configs", unchanged(inherited, prior, tip))
    print(
        "Parent package sources through replay",
        unchanged([p for p in prior if p.startswith(LIBRARY)], prior, tree(replay)),
    )
    for study, commits in meta["studies"].items():
        check_study(study, commits, positions, tip, replay)
    timing = meta["studies"]
    for old, new in (("programs", "reach"), ("laws", "response"), ("search", "routes")):
        ordered([timing[old]["confirm_scores"], timing[new]["protocol"]], positions)
    for name, check in meta["additional_checks"].items():
        spec, method, record = check["commits"]
        ordered([spec, method, record], positions)
        require(len({spec, method, record}) == 3, "follow-up separation")
        check_protocol(FOLLOW, spec)
        unchanged(check["source"], tree(method), tree(record))
        path = f"{ROOT}/{check['path']}"
        if path in tip:
            first_file(path, record, tip)
        else:
            first(record, path, tip)
        if name in ("localization", "amplitude"):
            s = timing["programs" if name == "localization" else "signals"]
            ordered([s["confirm_lock"], spec, method, s["confirm_scores"], record], positions)
        print(name, "first additional record retained")
    check_height(positions, tip, meta["additional_checks"]["regions"]["commits"][-1])


if __name__ == "__main__":
    main()
