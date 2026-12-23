"""Regenerate report figures from published records without fitting models."""

import argparse
import csv
import json
import math
from pathlib import Path

from .jepa_figures import BLUE, COPPER, INK, LINE, MUTED, TEAL, Plot

ROOT = Path("results/autonomy")
DASH = 'stroke-dasharray="5 5"'
GRID = "#dfe8ea"
WHITE = "#ffffff"


def rows(path):
    with (ROOT / path).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def data(study, panel, stage="confirm"):
    folder = (
        f"{study}/{stage}"
        if study in {"height", "amplitude", "depth", "projection"}
        else f"{study}/{stage}/review"
    )
    return {
        r["arm"]: {k: float(v) for k, v in r.items() if v and k not in {"panel", "arm"}}
        for r in rows(folder + "/means.csv")
        if r["panel"] == panel
    }


def page(height, code, title, desc):
    p = Plot(height, title, desc)
    p.line(42, 30, 78, 30, TEAL, 6)
    p.label(
        92,
        35,
        "BLACK STAR    /    STRUCTURE AND IDENTIFICATION",
        size=15,
        heavy=True,
        tracking=1.4,
        color=TEAL,
    )
    p.label(1198, 35, code, anchor="end", size=15, heavy=True, tracking=1, color=MUTED)
    p.label(42, 80, title, size=34, heavy=True)
    p.label(42, 111, desc, size=19, color=MUTED)
    p.line(42, 135, 1198, 135)
    return p


def footer(p, y, msg):
    p.line(42, y - 27, 1198, y - 27)
    p.label(42, y, msg, size=17, color=MUTED)


def title(p, x, y, text):
    p.label(x, y, text, size=20, heavy=True)


def plan():
    trace = json.loads((ROOT / "height/example.json").read_text())
    p = page(
        662,
        "A     /    EXAMPLE",
        "One learned plan for a derivative",
        "The reader sees the types and edges of a parsed tree. It predicts a rule and two operand decisions at each operator.",
    )
    title(p, 42, 176, "x³(x + 2)⁴ + 5(x − 1)²")
    # The layout is for the worked example only. Use each actual model decision.
    if trace["source"] != "x**3*(x+2)**4+5*(x-1)**2":
        raise ValueError("different illustration")
    by_id = {r["site"]: r for r in trace["instructions"]}
    symbols = {"sum": "+", "difference": "−", "product": "×", "power": "^"}
    values = {4: "x", 5: "3", 8: "x", 9: "2", 10: "4", 12: "5", 15: "x", 16: "1", 17: "2"}
    coords = {
        1: (415, 188),
        2: (220, 266),
        3: (114, 344),
        4: (68, 422),
        5: (158, 422),
        6: (315, 344),
        7: (265, 422),
        8: (217, 500),
        9: (310, 500),
        10: (383, 422),
        11: (596, 266),
        12: (505, 344),
        13: (670, 344),
        14: (617, 422),
        15: (565, 500),
        16: (667, 500),
        17: (738, 422),
    }
    for site, r in by_id.items():
        for arg in r["operands"]:
            active = arg["differentiate"]
            p.line(
                *coords[site],
                *coords[arg["index"]],
                TEAL if active else "#8296a4",
                3 if active else 2,
                "" if active else DASH,
            )
    for site, (x, y) in coords.items():
        op = site in by_id
        expand = op and by_id[site]["expand"]
        p.dot(x, y, 24 if op else 20, TEAL if expand else INK if op else "#e6eef2")
        symbol = symbols[by_id[site]["instruction"]] if op else values[site]
        p.label(
            x,
            y + (12 if symbol == "^" else 8),
            symbol,
            size=24,
            anchor="middle",
            heavy=True,
            color=WHITE if op else INK,
        )
    p.line(794, 161, 794, 526)
    title(p, 830, 185, "Predictions")
    for y, c, caption in (
        (225, TEAL, "Expand at this operator"),
        (263, INK, "Apply a local rule"),
        (301, "#e6eef2", "Supplied leaf"),
    ):
        p.dot(843, y - 5, 11, c)
        p.label(869, y, caption, size=19)
    for y, active, caption in (
        (339, True, "Differentiate operand"),
        (377, False, "Skip operand derivative"),
    ):
        p.line(831, y - 6, 855, y - 6, TEAL if active else "#8296a4", 3, "" if active else DASH)
        p.label(869, y, caption, size=19)
    p.line(830, 404, 1198, 404)
    title(p, 830, 441, "SENTINEL")
    p.label(830, 476, trace["verification"]["outcome"], color=TEAL, size=23, heavy=True)
    p.label(830, 507, trace["verification"]["detail"].capitalize(), color=MUTED, size=18)
    p.label(42, 577, "Supplied rules and exact arithmetic give", size=19, color=MUTED)
    p.label(415, 578, "7x⁶ + 48x⁵ + 120x⁴ + 128x³ + 48x² + 10x − 10", heavy=True, size=25)
    footer(
        p,
        635,
        f"Single example   ·   Seed {trace['seed']}   ·   One upward sweep   ·   The verifier checks the derivative. It does not certify the internal plan.",
    )
    return p


def selection():
    p = page(
        683,
        "A–B     /    TRANSFER",
        "More joint examples left accuracy unchanged",
        "Left, exact plan accuracy on held-out products with a nested power. Right, two stricter tests move a relevant leaf farther away.",
    )
    title(p, 42, 178, "Products with a chain rule")
    title(p, 655, 178, "Both partners correct  ·  confirmation")
    p.line(608, 162, 608, 608)
    x = [108, 150, 192, 318, 528]
    axis = lambda v: 455 - 210 * v
    for frac in [0, 0.25, 0.5, 0.75, 1]:
        y = axis(frac)
        p.line(x[0], y, x[-1], y, GRID)
        p.label(94, y + 5, f"{frac:.0%}", color=MUTED, anchor="end")
    for i, stage in enumerate(("pilot", "confirm")):
        bank = data("programs", "combo", stage)
        scores = [bank["pointer" + s]["joint"] for s in ("", "1", "2", "5", "10")]
        c = TEAL if i else BLUE
        p.series(x, [axis(v) for v in scores], c, 3, "" if i else DASH)
        for j, v in enumerate(scores):
            p.dot(x[j], axis(v), 6, c)
        p.label(
            110,
            axis(scores[0]) - (16 if i else -30),
            ("Confirmation   " if i else "Pilot   ") + f"{scores[0]:.2%}",
            size=17,
            color=c,
            heavy=True,
        )
    for u, d in zip(x, (0, 1, 2, 5, 10), strict=True):
        p.label(u, 480, d, anchor="middle", size=18)
    p.label(313, 514, "Distinct joint training cases", size=18, anchor="middle", color=MUTED)
    pool = json.loads((ROOT / "programs/pooled.json").read_text())["confirm"]["panels"]["combo"]
    p.label(
        42,
        561,
        f"Pooled reader ceiling for a whole plan    {pool['possible_groups']['joint']} / {pool['groups']}",
        size=18,
        heavy=True,
    )
    p.label(42, 590, "The pooled head ties all occurrences of one kind.", size=17, color=MUTED)
    for x0, caption in ((944, "Roots"), (1055, "Plans"), (1170, "Verified")):
        p.label(x0, 223, caption, size=16, anchor="end", color=MUTED, heavy=True)
    for s, panel, caption, y, arms in [
        (
            "reach",
            "distant",
            "Depth 7   /   48 pairs",
            258,
            [
                ("pointer10", "Local, 10 rounds"),
                ("upward6", "Upward, 6 rounds"),
                ("upward10", "Upward, 10 rounds"),
            ],
        ),
        (
            "height",
            "pooled",
            "Depths 11–13   /   90 new pairs",
            451,
            [
                ("pointer10_extended", "Local, 14 rounds"),
                ("upward10", "Upward, 10 rounds"),
                ("upward10_sweep", "Upward, one sweep"),
            ],
        ),
    ]:
        p.line(654, y - 21, 1198, y - 21)
        p.label(655, y + 6, caption, size=17, color=BLUE, heavy=True)
        bank = data(s, panel)
        for j, (arm, name) in enumerate(arms):
            v = y + 50 + 40 * j
            p.label(655, v, name, size=18)
            for u, k in zip(
                [944, 1055, 1170], ["pair_root", "pair_joint", "pair_verified"], strict=True
            ):
                val = bank[arm][k]
                p.label(
                    u,
                    v,
                    f"{val:.0%}" if val in (0, 1) else f"{val:.1%}",
                    size=19,
                    anchor="end",
                    color=TEAL if val == 1 else INK,
                    heavy=bool(val),
                )
    footer(
        p,
        654,
        "Pilot and confirmation use different groups and seeds. Each joint case appears ten times. Deep tests reuse the same fitted weights.",
    )
    return p


def response():
    p = page(
        677,
        "C     /    GRAPH RESPONSE",
        "Clean force histories distinguish weak repulsion",
        "Two laws start with the same observed forces. Positive skill means the predicted difference beats treating the two as identical.",
    )
    clean = data("response", "graph_id_repulsive")
    noisy = data("response", "graph_noise_repulsive")
    for x, caption in (
        (42, "Method"),
        (329, "Force NRMSE   ↓"),
        (746, "Within-pair skill   ↑"),
    ):
        title(p, x, 180, caption)
    for x, c, tag in ((938, TEAL, "Clean"), (1062, COPPER, "Noisy")):
        p.dot(x, 174, 6, c)
        p.label(x + 14, 180, tag, size=17, color=MUTED)
    arms = [
        ("basis", "Original coefficients"),
        ("weighted", "Weighted loss"),
        ("relative", "Scale + weight"),
        ("anchor", "Initial constraint"),
        ("trend", "Measured slope"),
        ("snapshot", "First frame only"),
        ("sparse9", "Sparse regression"),
    ]
    # NRMSE is nonnegative. Skill is unbounded below, hence symmetric asinh scaling.

    def force(v):
        return 305 + v * 106

    def skill(v):
        return 749 + 58 * (math.asinh(v * 2) + math.asinh(60))

    for f, vals in ((force, (0, 1, 2, 3)), (skill, (-30, -5, -1, 0, 1))):
        for val in vals:
            x = f(val)
            p.line(x, 231, x, 573, LINE if val == 0 else GRID, 2 if val == 0 else 1)
            p.label(x, 220, str(val).replace("-", "−"), anchor="middle", color=MUTED)
    for i, (arm, caption) in enumerate(arms):
        y = 256 + 49 * i
        if i >= 5:
            y += 16
        if i == 5:
            p.line(42, y - 35, 1198, y - 35)
        p.label(42, y + 6, caption, size=18, heavy=arm == "trend")
        for field, f, x0 in (("force_nrmse", force, 640), ("skill", skill, 1196)):
            a, b = clean[arm][field], noisy[arm][field]
            p.line(f(a), y - 6, f(b), y + 6, "#8ea5b2", 2)
            for j, (val, c) in enumerate(((a, TEAL), (b, COPPER))):
                dy = j * 17 - 5
                p.dot(f(val), y + (6 if j else -6), 6, c)
                p.label(
                    x0,
                    y + dy,
                    f"{val:.3f}".replace("-", "−"),
                    size=15,
                    color=c,
                    anchor="end",
                    heavy=arm == "trend",
                )
    p.label(
        42,
        605,
        "The slope is a supplied statistic. The two panels use 32 fresh graph groups each. Noisy forces have σ = 0.01.",
        size=17,
        color=MUTED,
    )
    footer(
        p,
        650,
        "Means over five seeds or a deterministic fit. Force uses a linear scale. Skill uses asinh(2s) with ticks in the original units.",
    )
    return p


def prediction():
    p = page(
        689,
        "D     /    PREDICTIVE AUXILIARY",
        "State error fell while phase error rose",
        "Matched latent prediction minus each control on a joint shift of radius and stiffness. Lower is better on both measures.",
    )
    effects = {
        (r["metric"], r["reference"]): r
        for r in rows("overview/primary.csv")
        if r["stage"] == "confirm" and r["study"] == "signals" and r["arm"] == "matched"
    }
    for i, (arm, desc) in enumerate(
        [
            ("base", "Base"),
            ("detached", "Detached"),
            ("shuffled", "Shuffled"),
            ("observable", "Observable"),
        ]
    ):
        p.label(42, 243 + i * 39, desc, size=18)
    for k, caption, start in [
        ("state_nrmse", "Change in state NRMSE", 225),
        ("circular_mse", "Change in circular phase MSE", 757),
    ]:
        title(p, start, 174, caption)
        stop = start + 350

        def scale(v, offset=start):
            return offset + (v + 0.05) * 3500

        for v in (-0.05, -0.025, 0, 0.025, 0.05):
            u = scale(v)
            p.line(u, 214, u, 375, LINE if v == 0 else GRID, 2 if v == 0 else 1)
            p.label(u, 205, f"{v:g}".replace("-", "−"), anchor="middle", color=MUTED)
        for i, arm in enumerate(("base", "detached", "shuffled", "observable")):
            r = effects[(k, arm)]
            y = 237 + 39 * i
            c = {"supports": TEAL, "opposite": COPPER, "inconclusive": MUTED}[r["verdict"]]
            a, v, b = [float(r[f]) for f in ("low", "difference", "high")]
            p.line(scale(a), y, scale(b), y, c, 3)
            for q in (a, b):
                p.line(scale(q), y - 5, scale(q), y + 5, c, 2)
            p.dot(scale(v), y, 6.5, c)
            p.label(
                stop + 88,
                y + 6,
                f"{v:+.4f}".replace("-", "−"),
                anchor="end",
                heavy=True,
                color=c,
                size=18,
            )
    p.line(42, 394, 1198, 394)
    title(p, 42, 432, "Why the signs differ")
    p.label(
        42, 467, "Normalized MSE = 1 + power − 2 × alignment", size=18, heavy=True, color=BLUE
    )
    p.label(42, 500, "The matched model lost power. Its alignment", size=18)
    p.label(42, 526, "with the true state also declined. A zero", size=18)
    p.label(42, 552, "forecast has normalized MSE of one.", size=18)
    p.label(42, 601, "Offline analysis on the same 192-step rollouts", size=16, color=MUTED)
    bank = data("amplitude", "joint_1_192")
    for x, k in ((827, "Power"), (959, "Alignment"), (1067, "MSE"), (1196, "Restored")):
        p.label(x, 432, k, color=MUTED, heavy=True, size=17, anchor="end")
    for i, (arm, caption) in enumerate(
        [("base", "Base"), ("matched", "Matched"), ("rotation", "Rotation")]
    ):
        y = 476 + 40 * i
        p.label(578, y, caption, size=19, heavy=arm == "matched")
        for x, k in ((827, "power"), (959, "alignment"), (1067, "mse"), (1196, "restored_mse")):
            p.label(x, y, f"{bank[arm][k]:.4f}", size=18, anchor="end", heavy=arm == "matched")
    p.label(
        578,
        601,
        "Restored uses the starting radius. Rotation supplies the orbit form.",
        size=16,
        color=MUTED,
    )
    footer(
        p,
        661,
        "Points and 95% intervals use paired differences across five seeds and 32 whole orbits. Views share an orbit. All eight tests were required.",
    )
    return p


def proof():
    p = page(
        601,
        "F     /    VERIFIED SEARCH",
        "Extra calls helped deterministic search too",
        "Fraction reaching the exact ordered goal through checked steps. Primary budget at left of each line, exploratory budget at right.",
    )
    for start, panel, n in ((42, "recurring", 3), (652, "different", 8)):
        title(p, start, 178, f"{panel.title()} motifs   /   {n} groups")
        bank = data("depth", panel)
        for v in (0, 0.25, 0.5, 0.75, 1):
            x = start + 185 + v * 315
            p.line(x, 234, x, 465, GRID)
            p.label(x, 221, f"{v:.0%}", anchor="middle", color=MUTED)
        for i, (arm, name) in enumerate(
            (
                ("edit", "Edit"),
                ("bag", "Overlap"),
                ("rank", "Learned rank"),
                ("beam_edit", "Beam edit"),
                ("beam_bag", "Beam overlap"),
                ("beam_rank", "Beam rank"),
            )
        ):
            y = 252 + 38 * i
            p.label(start, y + 6, name, size=19, heavy=arm.endswith("rank"))
            scores = [bank[arm + s]["success"] for s in ("", "24")]
            a, b = [start + 185 + v * 315 for v in scores]
            p.line(a, y, b, y, LINE, 4)
            p.dot(b, y, 9, TEAL)
            p.dot(a, y, 5, BLUE)
            p.label(
                start + 545,
                y + 6,
                f"{scores[1]:.0%}",
                anchor="end",
                size=17,
                color=TEAL,
                heavy=True,
            )
    p.line(619, 160, 619, 473)
    for x, r, c, tag in (
        (47, 5, BLUE, "12 expanded states / 16 verification calls"),
        (633, 9, TEAL, "23 expanded states / 24 calls, percentage at right"),
    ):
        p.dot(x, 509, r, c)
        p.label(x + 19, 516, tag, size=18, color=MUTED)
    footer(
        p,
        575,
        "Both budgets use the same problems. Each motif contributes equally. The paired tables give intervals for individual contrasts.",
    )
    return p


def geometry():
    p = page(
        660,
        "E     /    INTRINSIC GEOMETRY",
        "Accuracy on one chart did not transfer to another",
        "The same 24 great circles appear in both coordinate views. All errors are rollout NRMSE at matched observation times.",
    )
    title(p, 42, 177, "Training chart and reciprocal chart")
    title(p, 670, 177, "Projection without learned acceleration")
    p.line(630, 162, 630, 565)
    a, b = data("metrics", "id"), data("metrics", "id_overlap")
    for x, c, tag in [(51, BLUE, "Training side"), (275, COPPER, "Overlap")]:
        p.dot(x, 212, 6, c)
        p.label(x + 15, 218, tag, size=17, color=MUTED)
    for i, (arm, name) in enumerate(
        (
            ("chart", "Chart MLP"),
            ("metric", "Learned metric"),
            ("calibrated", "With speeds"),
            ("conformal", "Conformal"),
            ("ambient", "Ambient MLP"),
            ("projected", "Projected MLP"),
        )
    ):
        y = 295 + 48 * i
        p.label(42, y + 6, name, size=18, heavy=arm == "metric")
        vals = a[arm]["clipped_nrmse"], b[arm]["clipped_nrmse"]
        ua, ub = [195 + v * 960 for v in vals]
        p.line(ua, y - 5, ub, y + 5, LINE, 3)
        for j, (u, v, c) in enumerate(zip((ua, ub), vals, (BLUE, COPPER), strict=True)):
            p.dot(u, y + (5 if j else -5), 6, c)
            p.label(
                590,
                y + (13 if j else -5),
                f"{v:.4f}",
                anchor="end",
                color=c,
                heavy=arm == "metric",
            )
    for i in range(4):
        u = 195 + 96 * i
        p.label(u, 258, f"{i / 10:g}", anchor="middle", color=MUTED)
        p.line(u, 265, u, 270)
    p.line(195, 270, 520, 270)
    p.label(670, 218, "Zero-field controls, original speed range", color=MUTED, size=18)
    proj = data("projection", "id")

    def axis(v):
        return 254 + 67 * (-math.log10(v) - 1)

    for v in [0.1, 0.01, 0.001, 0.0001, 0.00001]:
        y = axis(v)
        p.line(766, y, 1175, y, GRID)
        p.label(751, y + 6, f"{v:.5f}".rstrip("0"), color=MUTED, anchor="end")
    for name, caption, c in (
        ("project", "Position + tangent", BLUE),
        ("speed", "Also restore speed", TEAL),
    ):
        x = [786, 969, 1152]
        yy = [axis(proj[f"{name}{k}"]["state_nrmse"]) for k in (16, 32, 64)]
        p.series(x, yy, c, 3, "")
        for u, y in zip(x, yy, strict=True):
            p.dot(u, y, 6, c)
        p.label(798, yy[0] - 13, caption, size=17, heavy=True, color=c)
    for u, k in zip(x, [16, 32, 64], strict=True):
        p.label(u, 553, f"{k} steps", size=17, color=MUTED, anchor="middle")
    p.label(
        42,
        591,
        "The projection controls use measured initial speed only for the extra rescaling. The refinement plot has logarithmic axes.",
        size=17,
        color=MUTED,
    )
    footer(
        p,
        635,
        "The chart comparison uses five paired seeds. Projection and speed rescaling are supplied procedures. Both refinements use the same orbits.",
    )
    return p


FIGURES = {
    "geometry": geometry,
    "plan": plan,
    "selection": selection,
    "response": response,
    "prediction": prediction,
    "proof": proof,
}


def build(folder):
    folder.mkdir(parents=True, exist_ok=False)
    for name, generate in FIGURES.items():
        generate().write(folder / f"{name}.svg")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    build(cli.parse_args().output)
