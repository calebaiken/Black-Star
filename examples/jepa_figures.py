"""Lightweight vector figures for the registered experiments, from observed samples only."""

import math
from html import escape

import numpy as np

INK = "#152e42"
MUTED = "#425e70"
LINE = "#c9d4db"
BLUE = "#33629f"
TEAL = "#007770"
COPPER = "#bc4c2e"
RING = ("#125387", "#1784b2", "#008b80", "#508341", "#ad7d22", "#c95334", "#a74977", "#73599d")


class Plot:
    def __init__(self, height, title, desc):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="{height}" viewBox="0 0 1240 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            '<g font-family="Arial, Liberation Sans, sans-serif">',
        ]

    def label(self, x, y, text, *, size=16, color=INK, heavy=False, anchor="start", tracking=0):
        self.items.append(
            f'<text x="{x:g}" y="{y:g}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{700 if heavy else 400}" letter-spacing="{tracking}">{escape(str(text))}</text>'
        )

    def line(self, x, y, w, v, stroke=LINE, width=1, dash=""):
        self.items.append(
            f'<path d="M{x:.2f} {y:.2f}L{w:.2f} {v:.2f}" stroke="{stroke}" stroke-width="{width}" fill="none" {dash}/>'
        )

    def dot(self, x, y, r, color):
        self.items.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:g}" fill="{color}" stroke="white" stroke-width="0.4"/>'
        )

    def series(self, x, y, c, w, dash):
        pts = " ".join(f"{t:.2f},{q:.2f}" for t, q in zip(x, y, strict=True))
        self.items.append(
            f'<polyline points="{pts}" stroke-linejoin="round" stroke-width="{w}" stroke="{c}" fill="none" {dash}/>'
        )

    def write(self, path):
        path.write_text(
            "\n".join([*self.items, "</g></svg>"]) + "\n", encoding="utf8", newline="\n"
        )


def heading(plot, code, title, subtitle):
    plot.line(43, 30, 84, 30, TEAL, 6)
    plot.label(
        98,
        35,
        "BLACK STAR     /     AUXILIARY PREDICTION",
        color=TEAL,
        heavy=True,
        size=15,
        tracking=1.4,
    )
    plot.label(1197, 35, code, anchor="end", size=15, heavy=True, tracking=1, color=MUTED)
    plot.label(43, 82, title, size=34, heavy=True)
    plot.label(43, 114, subtitle, size=18, color=MUTED)


def cloud(plot, info, d, top):
    xy = np.array(d["xy"])
    scale = min(241 / max(1e-10, np.ptp(xy[:, 0])), 145 / max(1e-10, np.ptp(xy[:, 1])))
    x, y = ((xy - (xy.min(0) + xy.max(0)) / 2) * scale).T
    x, y = x + 427, top + 83 - y
    plot.line(299, top + 167, 554, top + 167)
    plot.line(299, top, 299, top + 167)
    if info["code"] == "H3":
        # The four observed codes coincide, to plotting precision. Draw all four colors.
        for i in range(0, len(x), 4):
            for j in range(4):
                a, b = (math.pi / 2 * k for k in (j, j + 1))
                xx, yy = x[i + j], y[i + j]
                u, v = xx + 5 * math.cos(a), yy + 5 * math.sin(a)
                p, q = xx + 5 * math.cos(b), yy + 5 * math.sin(b)
                c = RING[info["colors"][i + j]]
                plot.items.append(
                    f'<path d="M{xx:.2f} {yy:.2f}L{u:.2f} {v:.2f}A5 5 0 0 1 {p:.2f} {q:.2f}Z" fill="{c}"/>'
                )
    else:
        for a, b, col in zip(x, y, info["colors"], strict=True):
            plot.dot(a, b, 3.5, RING[col if info["code"] != "T4" else 4 * col])
    explained = sum(d["explained"])
    plot.label(
        426,
        top + 188,
        f"PC1 & PC2   ·   {explained:.1%} of variance",
        color=MUTED,
        size=15,
        anchor="middle",
    )


def trace(plot, info, r, top):
    paths = [
        np.array(a[0])[:, 0] for a in (info["truth"], r["base"]["path"], r["joint"]["path"])
    ]
    extent = math.ceil(np.max(np.abs(paths)) * 2) / 2
    x = np.linspace(622, 1190, len(paths[0]))
    span = (len(x) - 1) * info["dt"]
    for i in range(5):
        pos = x[0] + i * (x[-1] - x[0]) / 4
        plot.line(pos, top, pos, top + 167, "#e7ecf0")
        plot.label(pos, top + 188, f"{span * i / 4:g}", anchor="middle", color=MUTED, size=15)
    for frac in (-1, 0, 1):
        yy = top + 83.5 * (1 - frac)
        plot.line(622, yy, 1190, yy, LINE if frac == 0 else "#e7ecf0")
        plot.label(610, yy + 5, f"{frac * extent:g}", anchor="end", color=MUTED, size=15)
    # Offset dashes allow nearly coincident estimates to remain visible.
    for j, c, w, dash in (
        (0, INK, 2.4, ""),
        (2, COPPER, 3, ""),
        (1, BLUE, 2.4, 'stroke-dasharray="7 5"'),
    ):
        plot.series(x, top + 83.5 * (1 - paths[j] / extent), c, w, dash)


def dynamics(data, output, study):
    rows = [r for r in data["systems"].values() if r["study"] == study]
    h = study == "harmonic"
    title = (
        "An invariant code can lose all information about phase"
        if h
        else "Future features and observable trajectories can disagree"
    )
    desc = "B codes on the full primary panel. Trajectories use the first held group and first view, chosen by index."
    p = Plot(325 + 224 * len(rows), title, desc)
    heading(p, "H   /   HARMONIC" if h else "T   /   PHYSICAL TRANSFER", title, desc)
    p.label(43, 157, "MODEL   /   JOINT B", size=15, heavy=True, color=TEAL)
    p.label(299, 157, "LATENT PROJECTION", size=15, heavy=True, color=TEAL)
    for x, label, c in (
        (622, "Reference", INK),
        (796, "A   Baseline", BLUE),
        (976, "B   Joint JEPA", COPPER),
    ):
        p.line(x, 151, x + 29, 151, c, 3, 'stroke-dasharray="7 5"' if c == BLUE else "")
        p.label(x + 40, 157, label, size=16, color=c, heavy=True)
    for i, info in enumerate(rows):
        top = 193 + 224 * i
        seed = info["seeds"][0]
        r = info["data"][str(seed)]
        d = r["joint"]
        stats = d["metrics"]
        p.line(43, top - 18, 1197, top - 18)
        p.label(
            43,
            top + 14,
            info["code"] + "    /    " + info["panel"].upper(),
            size=15,
            heavy=True,
            color=TEAL,
            tracking=0.8,
        )
        p.label(43, top + 43, info["name"], size=19, heavy=True)
        p.label(
            43,
            top + 75,
            f"Effective rank   {stats['codes_raw_effective_rank']:.2f}",
            color=MUTED,
        )
        ratio = stats.get("codes_raw_within_orbit_fraction")
        message = (
            f"Within group   {ratio:.1%}" if ratio is not None else "96 edges   /   32 graphs"
        )
        p.label(43, top + 101, message, color=MUTED)
        p.label(43, top + 131, f"Panel NRMSE   {stats['state_nrmse']:.4f}", heavy=True)
        p.label(43, top + 159, f"Seed {seed}   ·   300 updates", color=MUTED, size=15)
        cloud(p, info, d, top)
        trace(p, info, r, top)
    y = 188 + 224 * len(rows)
    p.line(43, y - 12, 1197, y - 12)
    p.label(43, y + 18, "Initial phase", heavy=True)
    for i, c in enumerate(RING):
        p.dot(165 + i * 20, y + 12, 7, c)
    p.label(
        330,
        y + 18,
        "0 → 2π in eight bins. Each projection fits its own axes. Within group is the phase share of variance.",
        color=MUTED,
    )
    p.label(
        43,
        y + 51,
        "H3 uses four sectors at each point to show the coincident phase views."
        if h
        else "T4 uses edge colors for α = 0.5 (blue) and α = 1 (ochre). Its trace is particle 1’s x coordinate.",
        color=INK,
    )
    p.label(
        43,
        y + 81,
        "Lines show position versus dimensionless time. Dashed A can overlap B. Panel scores average all cases within the indicated seed.",
        color=MUTED,
    )
    p.label(
        43,
        y + 109,
        "Selected paths illustrate the signals. Use the five paired seeds and their grouped intervals for comparisons.",
        color=MUTED,
    )
    p.write(output / f"{study}.svg")


def short(value):
    if not value:
        return "0"
    if abs(value) < 0.0001:
        return f"{value:+.1e}"
    return f"{value:+.4f}"


def forest(data, output):
    title = "Does the joint loss beat the original model?"
    p = Plot(
        938,
        title,
        "Paired B minus A comparisons at equal updates and approximate matched CPU, by system.",
    )
    heading(
        p,
        "H   /   T   /   X",
        title,
        "Each line is a descriptive 95% paired interval across five seeds and held-out groups. Each cell has its own symmetric scale.",
    )
    for x, label in ((43, "PRIMARY PANEL"), (331, "300 UPDATES"), (777, "PILOT CPU PREFIX")):
        p.label(x, 166, label, heavy=True, color=TEAL, size=16, tracking=0.8)
    for i, info in enumerate(data["systems"].values()):
        y = 213 + 73 * i
        p.line(43, y - 28, 1197, y - 28)
        key = info["code"] + "." + info["endpoint"] + ".base."
        p.label(43, y + 6, info["code"], size=18, color=MUTED, heavy=True)
        p.label(88, y + 6, info["name"], size=18, heavy=True)
        for offset, budget in ((331, "last"), (777, "cpu")):
            e = info["effects"][key + budget]
            mu = e["mean"]
            lo, hi = e["interval"]
            c = TEAL if e["favorable_interval"] else COPPER if lo > 0 or hi < 0 else MUTED
            zero = offset + 68
            scale = 59 / max(abs(lo), abs(hi), 1e-7)
            p.line(zero - 64, y, zero + 64, y, "#e0e7eb")
            p.line(zero, y - 14, zero, y + 14, "#8da4ad", 1.1)
            p.line(zero + scale * lo, y, zero + scale * hi, y, c, 3)
            p.dot(zero + scale * mu, y, 5.2, c)
            p.label(offset + 153, y - 2, short(mu), size=17, heavy=True, color=c)
            p.label(
                offset + 153, y + 20, f"[ {short(lo)} ,  {short(hi)} ]", size=15, color=MUTED
            )
    p.line(43, 844, 1197, 844)
    p.label(
        43,
        875,
        "H and T show state NRMSE (lower is better). X shows joint accuracy as a proportion (higher is better). The vertical tick marks zero.",
        size=16,
    )
    p.label(
        43,
        904,
        "Teal favors the auxiliary, rust favors the baseline. Gray intervals include zero. Other controls also enter the decision rule.",
        color=MUTED,
        size=16,
    )
    p.write(output / "paired.svg")


def draw(data, output):
    for study in ("harmonic", "transfer"):
        dynamics(data, output, study)
    forest(data, output)
