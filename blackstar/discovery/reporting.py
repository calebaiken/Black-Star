"""Recount committed sessions, including exhausted searches and interrupted runs."""

import json
import sqlite3
from collections import defaultdict

from ..conjecture.panel_metrics import interval
from .transfer import other


def hit(r, k):
    return int(r["first_rank"] is not None and r["first_rank"] <= k)


def report(root):
    path = root / "progress.sqlite"
    if not path.exists():
        return {"status": "no committed training or benchmark sessions", "trials": 0}
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        cfg = json.loads(db.execute("SELECT v FROM records WHERE k='plan'").fetchone()[0])[
            "config"
        ]
        history = [
            json.loads(v)
            for (v,) in db.execute("SELECT v FROM records WHERE k LIKE 'history/%' ORDER BY k")
        ]
        rows = []
        for (v,) in db.execute("SELECT v FROM records WHERE k LIKE 'trial/%' ORDER BY k"):
            r = json.loads(v)
            del r["events"]
            rows.append(r)
    groups = defaultdict(list)
    for r in rows:
        groups[
            r["target_domain"], r["arm"], r["domain"], r["stage"], r["family"], r["seed"]
        ].append(r)
    summaries = []
    for (target, a, d, stage, f, s), rs in sorted(groups.items()):
        summaries.append(
            {
                "target_domain": target,
                "arm": a,
                "domain": d,
                "stage": stage,
                "family": f,
                "seed": s,
                "parents": len(rs),
                "hits16": sum(hit(r, 16) for r in rs),
                "hits_max": sum(hit(r, cfg["candidate_budget"]) for r in rs),
                "raw": sum(r["raw"] for r in rs),
                "timeouts": sum(r["status"] == "timeout" for r in rs),
            }
        )
    # Only complete paired populations enter inference. Partial runs still return all summaries.
    meta = json.loads((root / "manifest.json").read_text())
    tests = []
    for d, primary, scratch in (("A", "C4", "C1"), ("B", "C3", "C2")):
        for control in (scratch, "C6", "C8", "source_before"):
            source = control == "source_before"
            ed = other(d) if source else d

            def cells(a, stage, d=d, ed=ed):
                return {
                    (r["family"], r["id"], r["seed"]): hit(r, 16)
                    for r in rows
                    if (r["target_domain"], r["domain"], r["stage"], r["arm"])
                    == (d, ed, stage, a)
                    and r["family"] != "familiar"
                }

            left = cells(primary, "final")
            right = cells(primary if source else control, "mid" if source else "final")
            expected = {
                (r["family"], r["id"], s)
                for r in meta["examples"]
                if r["domain"] == ed and r["split"] == "test" and r["family"] != "familiar"
                for s in cfg["seeds"]
            }
            if expected and left.keys() == right.keys() == expected:
                values = [(*key, left[key] - right[key]) for key in sorted(left)]
                effect = interval(values)
                by_seed = {
                    str(s): sum(v for _, _, ss, v in values if ss == s)
                    / sum(ss == s for _, _, ss, v in values)
                    for s in cfg["seeds"]
                }
                tests.append(
                    {
                        "target": d,
                        "arm": primary,
                        "control": control,
                        **effect,
                        "per_seed_parent_mean": by_seed,
                        "direction": "positive"
                        if effect["mean_effect"] > 0
                        else "negative"
                        if effect["mean_effect"] < 0
                        else "tie",
                        "catastrophic_forgetting": effect["mean_effect"] <= -0.20
                        and all(v < 0 for v in by_seed.values())
                        if source
                        else None,
                    }
                )
    directional = [t for t in tests if t["control"] != "source_before"]
    if len(directional) == 6:
        prev = 0.0
        for i, t in enumerate(sorted(directional, key=lambda t: t["sign_test_p"])):
            prev = max(prev, min(1.0, (6 - i) * t["sign_test_p"]))
            t["holm_p"] = prev
    return {
        "profile": cfg["profile"],
        "history_records": len(history),
        "complete_fits": sum(r["step"] == cfg["steps"] for r in history),
        "trials": len(rows),
        "per_family_seed": summaries,
        "comparisons": tests,
    }
