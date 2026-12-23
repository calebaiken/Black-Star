"""Motif-blocked search transfer. Every policy uses the same legal moves and verifier."""

from ..composition.analysis import summarize, table
from . import search_score
from .search_score import snapshots

PANELS = ("recurring", "different")

__all__ = ["contrasts", "controls", "diagnostics", "observe", "predict", "snapshots"]


class Bag:
    """Fixed costs in the existing successor-value interface. No fitted quantities."""

    kind = "value"

    def __call__(self, x):
        # _term positions 6 and 7 store the two unmatched counts in units of 8.
        # At most 31+31 nodes, plus the possible divisor, so 128 preserves ordering.
        unmatched = (8 * (x[:, 6] + x[:, 7])).round()
        mismatch = (12 * x[:, 0]).round()
        return 128 * unmatched + mismatch


def controls(plan):
    return [*search_score.controls(plan), "bag", "beam_bag"]


def predict(plan, name, model, data, development):
    if name in ("bag", "beam_bag"):
        if model is not None:
            raise ValueError("the overlap heuristic is deterministic")
        key = name.replace("bag", "value")
        # Use exactly the value solver with its usual tie order and visited set.
        from ..composition.derivations import Limits
        from .routing import solve

        def fixed(item):
            outcome = solve(**item, method=key, limits=Limits(**plan["budget"]), model=Bag())
            return {**outcome, "method": name}

        return {name: {p: [fixed(item) for item in items] for p, items in data.items()}}
    return search_score.predict(plan, name, model, data, development)


def observe(plan, name, snapshot, data, labels, outputs, dev):
    lookup = {
        (p, item["group"]): item["motif"] for p, items in labels.items() for item in items
    }
    for row in search_score.observe(plan, name, snapshot, data, labels, outputs, dev):
        panel = row["panel"]
        motif = lookup[panel, row["group"]]
        # Keep the entire proof exactly once, together with its individual case key.
        yield {**row, "panel": panel + "_cases", "stratum": motif}
        yield {
            "panel": panel,
            "arm": row["arm"],
            "group": motif,
            "metrics": row["metrics"],
        }


def diagnostics(rows, output):
    index = summarize(
        [
            {
                "panel": r["panel"],
                "motif": r["group"],
                "arm": r["arm"],
                "seed": r["seed"],
                **r["metrics"],
            }
            for r in rows
            if r["panel"] in PANELS
        ],
        ["panel", "motif", "arm", "seed"],
    )
    table(output / "motifs.csv", index)
    return search_score.diagnostics([r for r in rows if "proof" in r], output)


def contrasts(plan, stage):
    for p in PANELS:
        for panel in (p, p + "_cases"):
            for prefix in ("", "beam_"):
                for name in ("rank", "value"):
                    for ref in ("edit", "bag"):
                        for metric in ("success", "calls", "nodes"):
                            primary = metric == "success" and name == "rank" and p == panel
                            yield (
                                panel,
                                prefix + name,
                                prefix + ref,
                                metric,
                                metric == "success",
                                "primary" if primary else "diagnostic",
                            )
