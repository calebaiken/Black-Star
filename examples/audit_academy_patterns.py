"""Post-study audit of token patterns. Uses the standard library, without the model tokenizer.

The original sample weights remain fixed. We also count each masked input
once per fit to show the effective support of the extraction comparison.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .academy_followup_holdouts import external
from .audit_academy_followup import key, predictions, read
from .check_academy_followup import files
from .check_artifacts import compare

ROLES = ("coefficient", "degree", "offset", "variable")
A = r"(?P<coefficient>[0-9]{3,4})"
P = r"(?P<variable>[xy])\*\*(?P<degree>[0-9]{1,2})"
B = r"(?P<offset>[0-9]{1,3})"
LAYOUTS = [
    re.compile("diff " + s)
    for s in (rf"{A}\*{P}\+{B}", rf"{P}\*{A}\+{B}", rf"{B}\+{P}\*{A}", rf"{B}\+\({P}\)\*{A}")
]


def parse(prompt):
    """Locate source slots by character spans. Only 'diff' and '**' are atomic here."""
    matches = [m for pattern in LAYOUTS if (m := pattern.fullmatch(prompt))]
    if len(matches) != 1:
        raise ValueError("unrecognized derivative question")
    match = matches[0]
    tokens = list(re.finditer(r"diff|\*\*|.", prompt))
    text = (None, *(t.group() for t in tokens), None)
    tags = [0] * len(text)
    for code, name in enumerate(ROLES, 1):
        for i, t in enumerate(tokens, 1):
            if match.start(name) <= t.start() < match.end(name):
                tags[i] = code
    return text, tuple(tags), match.groupdict()


def copy_values(tokens, tags):
    chosen = [[] for _ in range(5)]
    for t, code in zip(tokens, tags, strict=True):
        if type(code) is not int or not 0 <= code <= 4:
            raise ValueError("invalid token role")
        chosen[code].append(t or "#")
    values = {}
    for name, group in zip(ROLES, chosen[1:], strict=True):
        text = "".join(group)
        if name == "variable":
            values[name] = text if text in ("x", "y") else None
        else:
            values[name] = str(int(text)) if re.fullmatch(r"\+?[0-9]{1,6}", text) else None
    return values


def layout(text, reader):
    if reader not in ("digits", "classes"):
        raise ValueError("expected a masked reader")
    masked = re.sub(r"[0-9]", "0", text)
    return masked if reader == "digits" else masked.replace("y", "x")


def familiar(pattern):
    # Training also uses t and 'b+a*v**n', neither of which appears here.
    return pattern in {"diff 000*x**0+0", "diff x**0*000+0"}


def summarize(trials):
    """A layout is solved only if all of its tag sequences are correct."""
    result = {}
    for seen in (True, False):
        subset = [v for k, v in trials.items() if familiar(k) == seen]
        result["seen" if seen else "new"] = {
            "patterns": len(subset),
            "tag_variation": sum(len(v["outputs"]) > 1 for v in subset),
            "all_tags_by_pattern": sum(v["tags"] == v["n"] for v in subset),
            "fully_correct_layouts": sorted(
                pattern.replace("0", "#")
                for pattern, cell in trials.items()
                if familiar(pattern) == seen and cell["tags"] == cell["n"]
            ),
            "all_values_by_pattern": sum(v["values"] == v["n"] for v in subset),
            "any_values_by_pattern": sum(v["values"] > 0 for v in subset),
            "views": sum(v["n"] for v in subset),
            "correct_fields": sum(v["values"] for v in subset),
            "exact_tags": sum(v["tags"] for v in subset),
        }
    return result


def panel_questions(path):
    for line in path.read_bytes().splitlines():
        r = json.loads(line)
        s = r["prompt"]
        if not s.startswith("diff "):
            continue
        tokens, truth, labels = parse(s)
        if copy_values(tokens, truth) != labels:
            raise ValueError("unaligned reference tags")
        yield r["split"], key(s), s, tokens, truth, labels


def replay(reader, questions, fields, traces, record):
    if list(fields) != [q[1] for q in questions]:
        raise ValueError("field log order or coverage changed")
    trials = defaultdict(lambda: {"n": 0, "tags": 0, "values": 0, "outputs": set()})
    counts = Counter()
    for (split, i, s, tokens, truth, labels), trace in zip(questions, traces, strict=True):
        values = copy_values(tokens, trace)
        if fields[i]["fields"] != values:
            raise ValueError("copy does not match token roles")
        if split == "parameter":
            continue
        exact = tuple(trace) == truth
        correct = values == labels
        counts.update(n=1, correct_fields=correct, all_tags=exact)
        if reader in ("digits", "classes"):
            cell = trials[layout(s, reader)]
            cell["n"] += 1
            cell["tags"] += exact
            cell["values"] += correct
            cell["outputs"].add(tuple(trace))
    measured = record["cells"]["all"]
    if (counts["n"], counts["correct_fields"], counts["all_tags"]) != (
        measured["n"],
        measured["correct_fields"],
        record["tokens"]["all"]["all_tags"],
    ):
        raise ValueError("tag or extraction count disagrees with the first score")
    result = {"copies_checked": len(questions), "factorial": dict(counts)}
    if trials:
        result["layouts"] = summarize(trials)
    return result, {s: t["outputs"] for s, t in trials.items()}


def audit(directory, records):
    directory = external(directory)
    if compare(directory, files(records, private=True))["errors"]:
        raise ValueError("external files changed")
    diagnostics = read(records / "diagnostics.json.gz")
    output = {"stage": "post hoc", "panels": {}, "between_panels": {}}
    previous = {}
    for panel in ("A", "B"):
        logs = directory / ("logs-" + panel)
        questions = list(panel_questions(directory / panel / "panel.jsonl"))
        scores = read(records / panel / "scores.json.gz")["readers"]
        d = diagnostics["panels"][panel]
        if d["scores_sha256"] != read(records / panel / "summary.json")["scores_sha256"]:
            raise ValueError("diagnostics refer to different results")
        fits = {}
        for seed in range(7, 12):
            traces = read(logs / f"tags-{seed}.json.gz")
            for reader in ("canonical", "varied", "digits", "classes"):
                cell = f"{reader}-{seed}"
                fields = predictions(logs / f"reader_{cell}.jsonl")
                result, patterns = replay(
                    reader, questions, fields, traces[reader], scores[cell]
                )
                fits[cell] = result
                if not patterns:
                    continue
                observed = d["effective_inputs"][reader]["strata"]["all"]
                for k, totals in result["layouts"].items():
                    expected = observed[k]["counts"][str(seed)]
                    if totals["views"] != observed[k]["n"] or any(
                        totals[tag] != value for tag, value in expected.items()
                    ):
                        raise ValueError("seen or new layout count changed")
                if panel == "A":
                    previous[cell] = patterns
                else:
                    common = patterns.keys() & previous[cell].keys()
                    output["between_panels"][cell] = {
                        "shared_patterns": len(common),
                        "same_tag_sets": sum(patterns[x] == previous[cell][x] for x in common),
                    }
        output["panels"][panel] = {"scores_sha256": d["scores_sha256"], "fits": fits}
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("external", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--records", type=Path, default=Path("results/academy_ii_followup"))
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit(args.external, args.records)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(result["between_panels"])
