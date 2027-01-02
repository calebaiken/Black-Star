"""Offline SVG plates and a self-contained, keyboard-accessible decision explorer."""

import base64
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

from ..geometry.records import read
from .analysis import matrix_y

INK = "#162d44"
TEAL = "#007967"
GOLD = "#b34523"
PALE = "#dae6ec"
LABELS = {"proof": "A    Ordered proofs", "clock": "B    Oscillator forecasts"}
POLICIES = (
    "uniform",
    "cheapest",
    "hand",
    "tree",
    "nearest",
    "logistic",
    "mlp",
    "fixed",
    "metis",
    "cost_0.25",
    "cost_1",
    "selective",
)
TRANSFER = ("half", "adapters", "heads", "joint", "pretrain", "frozen", "permuted", "unrelated")


def save(fig, path):
    FigureCanvasSVG(fig).print_svg(path, metadata={"Date": None})
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")


def architecture(path):
    fig = Figure(figsize=(12, 4.5))
    ax = fig.subplots()
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_axis_off()
    ax.text(
        0.03, 0.88, "METIS    /    One decision before execution", fontsize=19, weight="bold"
    )

    def box(x, y, w, title, text, color=INK):
        ax.add_patch(
            FancyBboxPatch((x, y), w, 0.22, boxstyle="round,pad=0.008", fc=color, ec="none")
        )
        ax.text(x + 0.012, y + 0.14, title, color="white", weight="bold", fontsize=11)
        ax.text(x + 0.012, y + 0.055, text, color="white", fontsize=10)

    def arrow(a, b):
        ax.annotate(
            "", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "lw": 1.6, "color": INK}
        )

    box(0.03, 0.53, 0.19, "Observable state", "24 bounded statistics")
    box(0.03, 0.17, 0.19, "Eligible strategies", "ID or descriptors")
    box(0.29, 0.35, 0.18, "Interaction", "[z, e, z × e]")
    box(0.53, 0.35, 0.19, "Utility and mask", "p(success) − λ cost", TEAL)
    box(0.78, 0.35, 0.19, "One strategy", "Independent check", TEAL)
    arrow((0.23, 0.64), (0.28, 0.51))
    arrow((0.23, 0.28), (0.28, 0.41))
    arrow((0.48, 0.46), (0.52, 0.46))
    arrow((0.73, 0.46), (0.77, 0.46))
    arrow((0.625, 0.34), (0.625, 0.24))
    ax.text(0.625, 0.17, "Abstain below threshold", ha="center", color=GOLD, weight="bold")
    ax.text(
        0.03,
        0.045,
        "Training only     •     Measured outcomes and costs supervise the heads. Optional later windows supervise a separate predictor.",
        fontsize=10,
    )
    save(fig, path)


def bars(ax, names, values):
    ax.barh(
        names,
        values,
        color=[TEAL if k == "metis" else GOLD if k == "fixed" else "#507897" for k in names],
    )
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)


def plot(ax, key, domain, result, rows):
    policies = result["policies"]
    census = result["census"]
    names = census["actions"]
    if key in ("outcomes", "complementarity"):
        if key == "outcomes":
            ax.imshow(
                matrix_y(domain, rows).T,
                cmap=ListedColormap([PALE, TEAL]),
                aspect="auto",
                interpolation="nearest",
                vmin=0,
                vmax=1,
            )
            ax.set_xlabel("Case index    /    green = passed")
        else:
            data = np.array(census["rescue"])
            ax.imshow(data, cmap="BuGn", vmin=0, vmax=1, aspect="auto")
            for (i, j), v in np.ndenumerate(data):
                ax.text(
                    j,
                    i,
                    f"{v:.0%}" if v else "·",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if v > 0.55 else INK,
                )
            ax.set_xticks(range(len(names)), names, rotation=55, ha="right")
            ax.set_xlabel("Row passes while column fails")
        ax.set_yticks(range(len(names)), names)
    elif key == "headroom":
        rates = [policies[k]["success"] for k in ("fixed", "metis")] + [census["oracle"]]
        bars(ax, ["fixed", "metis", "union"], rates)
        ax.set_xlim(0, 1)
        ax.set_xlabel(
            f"Development winner    {census['fixed']}     /     Headroom    {census['headroom']:.1%}"
        )
        ax.bar_label(
            ax.containers[0],
            labels=[f"{v:.1%}" for v in rates],
            label_type="center",
            color="white",
        )
    elif key == "policies":
        bars(ax, POLICIES, [policies[k]["success"] for k in POLICIES])
        ax.axvline(census["oracle"], ls=":", color=INK)
        ax.set_xlim(0, 1.01)
        ax.set_xlabel("Success per attempt    /    dotted line = union")
    elif key == "runtime":
        for k in POLICIES:
            m = policies[k]
            if "cpu" not in m:
                continue
            a, b = m["cpu"] * 1000, m["success"]
            color = TEAL if k == "metis" else GOLD if k == "fixed" else INK
            ax.scatter(a, b, s=45, c=color, label=k)
            if k in ("fixed", "metis", "tree"):
                ax.annotate(
                    k,
                    (a, b),
                    xytext=(5, -13 if k == "fixed" else 8),
                    textcoords="offset points",
                    color=color,
                )
        ax.margins(x=0.23, y=0.23)
        ax.set_xlabel("CPU milliseconds per attempt, including routing")
        ax.set_ylabel("Success")
        ax.grid(alpha=0.2)
    elif key in ("reliability", "risk"):
        for k, color in (("metis", TEAL), ("calibrated", GOLD)):
            m = policies[k]
            if key == "reliability":
                ax.plot([0, 1], [0, 1], ":", color=INK)
                _, count, p, y = np.array(m["selected"]["bins"]).T
                ax.scatter(p, y, s=20 + count, color=color, alpha=0.8, label=k)
                ax.set(
                    xlabel="Predicted probability of selected action",
                    ylabel="Observed frequency",
                )
            else:
                coverage, risk, _ = np.array(m["risk"]).T
                ax.step(coverage, risk, where="post", label=k, color=color)
                ax.set(xlabel="Coverage", ylabel="Error among accepted decisions")
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        ax.legend(frameon=False)
    elif key == "transfer":
        bars(
            ax,
            TRANSFER,
            [100 * (policies[k]["success"] - policies["metis"]["success"]) for k in TRANSFER],
        )
        ax.axvline(0, color=INK, lw=1)
        ax.set_xlabel("Percentage points versus separate training")
    elif key == "errors":
        failures = policies["metis"]["failures"]
        if failures:
            bars(ax, *zip(*sorted(failures.items(), key=lambda v: -v[1])[:9], strict=True))
        else:
            ax.text(0.1, 0.5, "No observed failures")
        ax.set_xlabel("Failed decisions across seeds")


@mpl.rc_context(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "metis",
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": PALE,
        "ytick.color": INK,
        "xtick.color": INK,
        "font.size": 10,
    }
)
def draw(root: Path, split: str, results: dict):
    path = root / split
    path.mkdir(exist_ok=True)
    architecture(path / "architecture.svg")
    rows = {}
    payload = {}
    for d in LABELS:
        rows[d] = (
            read(root / f"{d}-confirmation.json.gz")
            if split == "confirmation"
            else read(root / f"{d}-development.json.gz")["data"][split]
        )
        runs = read(root / f"{d}-{split}-predictions.json.gz")
        payload[d] = {
            "names": results[d]["census"]["actions"],
            "truth": matrix_y(d, rows[d]).astype(int).tolist(),
            "scores": {
                str(r["seed"]): [row["p"] for row in r["records"]]
                for r in runs
                if r["arm"] == "metis"
            },
        }
    titles = {
        "outcomes": "Strategy outcomes",
        "complementarity": "Directed complementarity",
        "headroom": "Available routing headroom",
        "policies": "Success under a fixed budget",
        "runtime": "End-to-end cost",
        "reliability": "Reliability of selected actions",
        "risk": "Risk and coverage",
        "transfer": "Cross-domain transfer",
        "errors": "Failure attribution",
    }
    for key, title in titles.items():
        fig = Figure(figsize=(13, 6 if key == "complementarity" else 4.6), layout="constrained")
        axes = fig.subplots(1, 2)
        fig.suptitle(
            f"METIS     /     {split.upper()}     /     {title}", weight="bold", fontsize=15
        )
        for ax, d in zip(axes, LABELS, strict=True):
            ax.set_title(LABELS[d], loc="left", color=TEAL, pad=10)
            plot(ax, key, d, results[d], rows[d])
        save(fig, path / f"{key}.svg")
    payload["plates"] = {
        key: base64.b64encode((path / f"{key}.svg").read_bytes()).decode("ascii")
        for key in ("architecture", *titles)
    }
    page = HTML.replace("PAYLOAD", json.dumps(payload, separators=(",", ":"))).replace(
        "SPLIT", split
    )
    (path / "index.html").write_text(page, encoding="utf-8")


HTML = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>METIS | Decision explorer</title>
<style>body{font:16px/1.5 system-ui;color:#162d44;margin:3% auto;max-width:1000px;padding:1rem}
h1{letter-spacing:-.04em}header{color:#007967;font-weight:bold}select,input{font:inherit;accent-color:#007967}
section{display:flex;flex-wrap:wrap;gap:1.6rem}strong{color:#007967}table{border-collapse:collapse;width:100%}
th,td{text-align:left;padding:.5rem;border-bottom:1px solid #dae6ec}tr.chosen{background:#d3f6ec}
meter{width:40%}output{font-variant-numeric:tabular-nums}img{width:100%}</style>
<header>BLACK STAR &nbsp; / &nbsp; SPLIT</header><h1>METIS decision explorer</h1>
<p>Inspect frozen predictions and independently graded outcomes. The threshold below is exploratory.</p>
<section><label>Domain <select id="domain"><option value="proof">Ordered proofs</option>
<option value="clock">Oscillators</option></select></label>
<label>Seed <select id="seed"></select></label>
<label>Case <input type="range" min="1" value="1" id="row"> <output id="idx"></output></label>
<label>Threshold <input type="range" min="0" max="1" value="0" step=".01" id="threshold"> <output id="th"></output></label></section>
<p aria-live="polite" id="status"></p>
<table><thead><tr><th>Strategy</th><th>Predicted success</th><th>Observed</th></tr></thead><tbody id="body"></tbody></table>
<h2>Study figures</h2><select id="plate" aria-label="Figure"></select><img id="picture" alt="Selected study figure">
<script>const data=PAYLOAD, el=id=>document.getElementById(id), pct=x=>(100*x).toFixed(1)+'%';
for(const k of Object.keys(data.proof.scores))el('seed').add(new Option(k,k));
for(const k of ['architecture','outcomes','complementarity','headroom','policies','runtime','reliability','risk','transfer','errors'])el('plate').add(new Option(k,k));
function update(){const d=data[el('domain').value], scores=d.scores[el('seed').value], t=+el('threshold').value;
el('row').max=scores.length;const i=el('row').value-1;
el('idx').value=(i+1)+' / '+scores.length;el('th').value=pct(t);
let covered=0,hits=0;const choices=scores.map((p,j)=>{const k=p.indexOf(Math.max(...p));if(p[k]<t)return -1;covered++;hits+=d.truth[j][k];return k});
el('status').textContent='Choice  '+(d.names[choices[i]]||'Abstain')+'   ·   Coverage  '+pct(covered/scores.length)+'   ·   Selective accuracy  '+(covered?pct(hits/covered):'n/a')+'   ·   Overall  '+pct(hits/scores.length);
el('body').replaceChildren(); d.names.forEach((name,j)=>{const tr=el('body').insertRow();if(j===choices[i])tr.className='chosen';
tr.insertCell().textContent=name;const td=tr.insertCell();const bar=document.createElement('meter');bar.value=scores[i][j];td.append(bar,'  '+pct(bar.value));
tr.insertCell().textContent=d.truth[i][j]?'Pass':'Fail'});
el('picture').src='data:image/svg+xml;base64,'+data.plates[el('plate').value]}
document.addEventListener('input',update);update()</script></html>"""
