"""Render nine static figures directly from archived discovery receipts."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from blackstar.geometry.records import read


def plot(root, out, panels):
    out.mkdir(parents=True, exist_ok=False)
    rows = read(root / "per_instance.json.gz")
    final = [r for r in rows if r["stage"] == "final" and r["domain"] == r["target_domain"]]
    palette = ["#17697a", "#c1522b", "#374d87", "#72943a", "#95517a"]
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": plt.cycler(color=palette),
            "font.size": 10,
            "savefig.dpi": 150,
            "axes.titlelocation": "left",
        }
    )

    def figure(n=1):
        fig, ax = plt.subplots(
            1, n, figsize=(5.1 * n, 3.9), squeeze=False, layout="constrained"
        )
        return fig, ax[0]

    def save(fig, name):
        fig.savefig(out / (name + ".png"), facecolor="white")
        plt.close(fig)

    def method(d):
        return ("C1" if d == "A" else "C2", "C4" if d == "A" else "C3", "C6", "C8", "exact")

    def choose(d, m):
        return [r for r in final if (r["domain"], r["arm"]) == (d, m)]

    def hit(row, k):
        return int(0 < (row["first_rank"] or 99999) <= k)

    title = {"A": "Partition identities", "B": "Conservation laws"}
    budgets = [
        k
        for k in (1, 4, 16, 64, 256, 512)
        if k <= read(root / "configuration.json")["config"]["candidate_budget"]
    ]
    fig, axes = figure(2)
    for d, ax in zip("AB", axes):
        for m in method(d):
            subset = choose(d, m)
            ax.plot(
                budgets, [mean(hit(r, k) for r in subset) for k in budgets], marker="o", label=m
            )
        ax.set(
            xscale="log",
            xticks=budgets,
            xticklabels=budgets,
            ylim=(-0.04, 1.05),
            xlabel="Raw proposals (K)",
            ylabel="Verified fraction",
            title=title[d],
        )
        ax.legend(ncol=3, fontsize=8)
    save(fig, "discovery-at-k")
    with (panels / "full_benchmark.csv").open() as f:
        v2 = list(csv.DictReader(f))
    fig, axes = figure(2)
    for d, ax in zip("AB", axes):
        for m in ("A0", "A8", "A10", "uniform"):
            pts = sorted(
                (float(r["total_cpu_s"]) * 1000 / int(r["instances"]), float(r["discovery"]))
                for r in v2
                if r["domain"] == d and r["method"] == m and r["budget"].startswith("K")
            )
            ax.plot(*zip(*pts), marker="o", label=m)
        ax.set(
            title=title[d] + " · five-seed panels",
            xscale="log",
            xlabel="Mean query CPU (ms, log scale)",
            ylabel="Verified fraction",
            ylim=(-0.03, 1.02),
        )
        ax.legend()
    save(fig, "discovery-cpu")
    fig, axes = figure(2)
    for ax, d in zip(axes, "AB"):
        families = sorted(
            {r["family"] for r in final if r["domain"] == d}, key=lambda f: (f != "familiar", f)
        )
        for i, m in enumerate((*method(d)[:2], "exact")):
            ax.bar(
                np.arange(len(families)) + (i - 1) * 0.24,
                [mean(hit(r, 16) for r in choose(d, m) if r["family"] == f) for f in families],
                0.23,
                label=m,
            )
        ax.set(
            xticks=np.arange(len(families)),
            xticklabels=[v.replace("_", " ") for v in families],
            ylabel="Discovery@16",
            title=title[d],
            ylim=(0, 1.04),
        )
        ax.legend()
    save(fig, "structural-generalization")
    fig, axes = figure(2)
    for d, ax in zip("AB", axes):
        for i, m in enumerate((*method(d)[:2], "exact")):
            counts = Counter()
            for r in choose(d, m):
                counts.update(r["proposal_lengths"])
            ax.bar(
                np.arange(3) + (i - 1) * 0.24,
                [counts[str(k)] / sum(counts.values()) for k in (1, 2, 3)],
                0.23,
                label=m,
            )
        ax.set(
            xticks=range(3),
            xticklabels=[1, 2, 3],
            xlabel="Signed atoms per emitted word",
            ylabel="Fraction of proposals",
            title=title[d],
        )
        ax.legend()
    save(fig, "candidate-complexity")
    resources = read(panels / "resources.json.gz")
    fig, axes = figure(2)
    for ax, d in zip(axes, "AB"):
        rr = [r for r in resources if r["domain"] == d and r["method"] == "A8"]
        splits = [f"S{i}" for i in range(8)]
        for r in rr:
            ax.plot(
                splits,
                [r["latent_effective_rank"][s] for s in splits],
                marker=".",
                alpha=0.65,
                label=str(r["seed"]),
            )
        ax.set(
            title=title[d] + " · A8 observation codes",
            ylabel="Effective rank (4 observations)",
            ylim=(0, 3.25),
        )
        ax.legend(ncol=3, fontsize=8)
    save(fig, "latent-rank")
    counts = read(root / "verdict_counts.json")
    fig, (ax,) = figure()
    cats = sorted(counts, key=counts.get)
    ax.barh([k.replace("_", " ") for k in cats], [counts[k] for k in cats])
    ax.set(
        xscale="log",
        title="Exact grading outcomes",
        xlabel="Emissions across qualification (log count)",
    )
    save(fig, "verification-outcomes")
    fig, (ax,) = figure()
    methods = method("B")
    for i, k in enumerate(("support_rank", "planted_rank")):
        ax.bar(
            np.arange(len(methods)) + (i - 0.5) * 0.33,
            [mean(0 < (r[k] or 99999) <= 16 for r in choose("B", m)) for m in methods],
            0.32,
            label=("Unsigned support", "Exact signed recovery")[i],
        )
    ax.set(
        xticks=np.arange(len(methods)),
        xticklabels=methods,
        title="Conservation-law recovery at 16 proposals",
        ylabel="Fraction of parents × seeds",
        ylim=(0, 1.04),
    )
    ax.legend()
    save(fig, "support-recovery")
    fig, (ax,) = figure()
    lengths = sorted({len(r["target_support"]) for r in final})
    ax.boxplot(
        [
            [r["sampled_worker_rss_mib"] for r in final if len(r["target_support"]) == n]
            for n in lengths
        ],
        showfliers=False,
    )
    ax.set(
        xticks=range(1, len(lengths) + 1),
        xticklabels=lengths,
        xlabel="Planted target atoms",
        ylabel="Trainer + verifier RSS (MiB)",
        title="Post-query process memory",
    )
    save(fig, "memory-complexity")
    stats = read(root / "statistics.json")["comparisons"]
    fig, (ax,) = figure()
    for i, r in enumerate(stats):
        lo, hi = r["group_bootstrap_95"]
        ax.plot([lo, hi], [i, i], color=palette[0], linewidth=1.5)
        ax.scatter(r["mean_effect"], i, s=25, color=palette[1])
    ax.set(
        yticks=range(len(stats)),
        yticklabels=[r["target"] + " · " + r["control"].replace("_", " ") for r in stats],
        title="Transfer and source retention",
        xlabel="Difference in verified fraction at K=16 (95% interval)",
    )
    ax.axvline(0, color="#999999", linewidth=0.8)
    save(fig, "transfer-effects")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--panels", type=Path, default=Path("results/conjecture/panels_v2"))
    a = p.parse_args()
    plot(a.archive, a.output, a.panels)
