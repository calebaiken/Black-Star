"""Record all bounded search results. Export inspectable and independently replayable proofs."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from ..composition.derivations import Limits
from ..generalization.grading import coefficients
from ..generalization.partition import sha
from ..geometry.records import publish, read
from .rewrites import Goal, proposals, verify
from .routing import METHODS, solve
from .search_data import PANELS


def snapshots(plan, stage, name):
    return ["last"]


def controls(plan):
    return [method for method in METHODS if not method.endswith(("rank", "value"))]


def predict(plan, name, model, data, development):
    methods = [name, "beam_" + name] if model is not None else [name]
    return {
        key: {
            p: [
                solve(**item, method=key, limits=Limits(**plan["budget"]), model=model)
                for item in items
            ]
            for p, items in data.items()
        }
        for key in methods
    }


def accepted(attempt):
    report = attempt["report"]
    return attempt["legal"] and report["outcome"] == "VERIFIED" and not report["obligations"]


def _independent(text, goal):
    name = next(iter(goal.context.symbols))
    domain = "nonzero" if goal.context.nonzero or goal.context.positive else "real"
    value = coefficients(text, name, domain)
    if value is None:
        raise ValueError("uncheckable identity in accepted derivation")
    return [[str(n), str(c)] for n, c in value]


def audit_trace(question, result, reference, budget):
    goal = Goal.read(**question)
    if (
        any(
            type(result[k]) is not int or result[k] < 0
            for k in ("nodes", "calls", "candidates")
        )
        or result["calls"] != len(result["attempts"])
        or result["calls"] > result["candidates"]
        or result["nodes"] > budget["nodes"]
        or result["calls"] > budget["calls"]
        or sha(result["context"]) != sha(asdict(goal.context))
        or result["limits"] != budget
        or _independent(question["source"], goal) != reference["coefficient"]
        or _independent(question["target"], goal) != reference["coefficient"]
    ):
        raise ValueError("inconsistent proof budget, domain or identity")
    reachable = {goal.start.render()}
    for attempt in result["attempts"]:
        step = attempt["step"]
        if step["previous"] not in reachable:
            raise ValueError("unverified parent")
        if accepted(attempt):
            if _independent(step["result"], goal) != reference["coefficient"]:
                raise ValueError("SENTINEL and independent coefficient map disagree")
            reachable.add(step["result"])
    if result["outcome"] != "VERIFIED":
        if result["path"] or not result["obligations"]:
            raise ValueError("unresolved obligations erased")
        return None
    if result["obligations"] or not result["path"]:
        raise ValueError("incomplete claimed proof")
    at = goal.start.render()
    if any(
        type(i) is not int or not 0 <= i < result["calls"] for i in result["path"]
    ) or result["path"] != sorted(set(result["path"])):
        raise ValueError("invalid proof indices")
    steps = []
    for i in result["path"]:
        attempt = result["attempts"][i]
        if not accepted(attempt) or attempt["step"]["previous"] != at:
            raise ValueError("broken proof chain")
        steps.append(attempt)
        at = attempt["step"]["result"]
    if at != goal.target.render():
        raise ValueError("wrong destination")
    return {"request": question, "context": result["context"], "steps": steps}


def recheck(proof):
    """Rebuild every local move and recompute the SENTINEL report from its stated domain."""
    request = proof["request"]
    goal = Goal.read(**request)
    if sha(asdict(goal.context)) != sha(proof["context"]) or not 1 <= len(proof["steps"]) <= 32:
        raise ValueError("changed proof domain or budget")
    current = goal.start
    expected = _independent(current.render(), goal)
    for item in proof["steps"]:
        step = item["step"]
        p = next(
            (
                a
                for a in proposals(current)
                if a.rule == item["rule"]
                and list(a.address) == list(item["address"])
                and a.result.render() == step["result"]
            ),
            None,
        )
        if p is None or not accepted(item):
            raise ValueError("illegal proof transition")
        fresh = verify(current, p, goal.context)
        if (
            not fresh.accepted
            or sha(asdict(fresh.step)) != sha(step)
            or sha(fresh.report.to_dict()) != sha(item["report"])
            or _independent(step["result"], goal) != expected
        ):
            raise ValueError("proof did not reverify")
        current = p.result
    if current != goal.target:
        raise ValueError("unmet proof target")
    return len(proof["steps"])


def observe(plan, name, snapshot, data, labels, outputs, dev):
    for method, panels in outputs.items():
        for panel, records in panels.items():
            for item, reference, result in zip(
                data[panel], labels[panel], records, strict=True
            ):
                proof = audit_trace(item, result, reference, plan["budget"])
                success = bool(proof)
                attempts = result["attempts"]
                length = len(result["path"])
                metrics = {
                    "success": success,
                    "proof_length": length if success else None,
                    "early": success and all(result[k] <= v for k, v in plan["early"].items()),
                    "nodes": result["nodes"],
                    "calls": result["calls"],
                    "candidates": result["candidates"],
                    "obligations": len(result["obligations"]),
                    "rejected": sum(not accepted(a) for a in attempts),
                    "contradictions": sum(
                        a["report"]["outcome"] == "CONTRADICTED" for a in attempts
                    ),
                    "unsupported": sum(
                        a["report"]["outcome"] == "UNSUPPORTED" for a in attempts
                    ),
                    "witness_length": len(reference["witness"]),
                    "first_witness_rule": bool(attempts)
                    and attempts[0]["rule"] == reference["witness"][0][0],
                }
                yield {
                    "arm": method,
                    "panel": panel,
                    "group": reference["group"],
                    "metrics": metrics,
                    "reason": result["reason"],
                    "proof": proof,
                }


def diagnostics(rows, output):
    proofs, manifest = {}, []
    for r in rows:
        key = None
        if r["proof"]:
            key = sha(r["proof"])
            proofs[key] = r["proof"]
        manifest.append([r["panel"], r["group"], r["arm"], r["seed"], key, r["reason"]])
    publish(output / "proofs.json.gz", {"proofs": proofs, "runs": manifest})
    return {
        "unique_proofs": len(proofs),
        "proofs_sha256": sha(proofs),
        "attempt_outcomes": dict(Counter(r["reason"] for r in rows)),
        "rejected": sum(r["metrics"]["rejected"] for r in rows),
    }


def contrasts(plan, stage):
    for panel in PANELS:
        for kind in ("rank", "value"):
            for arm, reference in [
                (kind, "edit"),
                ("beam_" + kind, "beam_edit"),
                (kind, "inner"),
                (kind, "outer"),
                (kind, "compact"),
                (kind, "breadth"),
                ("beam_" + kind, kind),
            ]:
                for metric in ("success", "early", "calls", "nodes"):
                    primary = (
                        metric == "success"
                        and panel == "compose"
                        and reference in ("edit", "beam_edit")
                    )
                    yield (
                        panel,
                        arm,
                        reference,
                        metric,
                        metric in ("success", "early"),
                        "primary" if primary else "diagnostic",
                    )


def replay_proofs(path):
    bundle = read(path)
    keys = {row[4] for row in bundle["runs"] if row[4]}
    if any(
        (key is not None) != (reason == "target reached") for *_, key, reason in bundle["runs"]
    ):
        raise ValueError("changed disposition")
    if keys != set(bundle["proofs"]):
        raise ValueError("unlinked proof")
    steps = 0
    for key, proof in bundle["proofs"].items():
        if key != sha(proof):
            raise ValueError("changed proof record")
        steps += recheck(proof)
    return {"verified_unique_proofs": len(keys), "rechecked_steps": steps}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    print(replay_proofs(parser.parse_args().bundle))
