"""Build an offline review of the first confirmation outputs. No checkpoints are loaded."""

import argparse
import json
from pathlib import Path

import numpy as np

from .composition_checks import table
from .regrade_physics import decode
from .repeat_composition import digest, read, require

ROOT = Path("results/jepa")
ARMS = ("base", "joint", "observable", "detached", "shuffled", "stop", "short")
TITLES = {
    "harmonic": "Fixed harmonic",
    "flow": "Variable latent flow",
    "rate": "Action and frequency",
    "duffing": "Duffing potential",
    "damped": "Damped oscillator",
    "driven": "Driven oscillator",
    "graph": "Interacting particles",
    "strict": "Withheld composition",
    "bridge": "Ten joint examples",
}


def principal(points):
    """Descriptive PCA of observed codes only. Orient each axis by its largest loading."""
    x = points - points.mean(0)
    _, s, v = np.linalg.svd(x, full_matrices=False)
    w = v[:2].copy()
    w *= np.sign(w[np.arange(2), np.abs(w).argmax(1)])[:, None]
    explained = s[:2] ** 2 / max(float(s @ s), 1e-30)
    return {"xy": (x @ w.T).round(7).tolist(), "explained": explained.tolist()}


def metrics(row):
    return {
        k: float(v)
        for k, v in row.items()
        if v and k not in ("system", "arm", "seed", "panel", "budget")
    }


def render_paths(array, graph):
    # Keep fixed case 0, with its four phase views where applicable.
    if graph:
        n = array.shape[-1] // 4
        return [array[0, :, : 2 * n].round(7).tolist()]
    return array[:4].round(7).tolist()


def input_panel(study, system, prompts, reference):
    if study == "trees":
        cases = [
            {
                "source": row["prompt"][5:],
                "answer": r["future"][0][5:],
                "template": r["template"],
                "fields": r["fields"],
            }
            for row, r in zip(prompts, reference, strict=True)
        ]
        shapes = list(dict.fromkeys(tuple(r["template"]) for r in reference))
        return {
            "cases": cases,
            "colors": [shapes.index(tuple(r["template"])) for r in reference],
        }
    graph = system == "graph"
    t = decode(reference)
    if graph:
        colors = [int(r["alpha2"]) - 1 for r in prompts for _ in r["edges"]]
    else:
        z = t[:, 0]
        colors = (
            np.floor((np.arctan2(-z[:, 1], z[:, 0]) % (2 * np.pi)) * 4 / np.pi)
            .astype(int)
            .tolist()
        )
    return {"initial": prompts[0], "truth": render_paths(t, graph), "colors": colors}


def charts(archive, study, systems, arms=ARMS, seeds=None):
    config = read(Path("configs") / f"jepa_{study}.json")
    folder = ROOT / study
    published = folder / "confirm" / "evaluation"
    receipt = read(published / "analysis.json")
    source = read(folder / "design/confirm_inputs.json.gz")
    labels = read(folder / "design/confirm_reference.json.gz")
    require(digest(source) == receipt["inputs_sha256"], "changed input descriptors")
    require(digest(labels) == receipt["reference_sha256"], "changed references")
    hashes = read(published / "inference.json")
    require(
        digest({k: v["outputs_sha256"] for k, v in hashes.items()})
        == receipt["outputs_sha256"],
        "changed inference hashes",
    )
    group = table(published / "means.csv")
    seed_rows = table(published / "per_seed.csv")
    if study == "trees":
        cases = read(published / "observations.json.gz")
        require(digest(cases) == receipt["observation_sha256"], "changed verdicts")
        math = {
            (r["system"], r["arm"], r["seed"]): r["metrics"]
            for r in cases
            if "last" in r["budgets"] and r["panel"] == "combo"
        }
    for system, spec in config["systems"].items():
        key, panel = spec["input"], spec["primary"]
        design = config["stages"]["confirm"]
        sample = source[key][panel]
        target = labels[key][panel]
        block = systems[system] = {
            "name": TITLES[system],
            "code": spec["code"],
            "panel": panel,
            "groups": len(sample),
            "seeds": design["seeds"][:seeds],
            "study": study,
            "lags": spec["horizons"],
            "endpoint": spec.get("endpoint", "state_nrmse"),
            "weight": read(folder / "selection.json")["weights"][system],
            **input_panel(study, system, sample, target),
            "effects": {k: v for k, v in receipt["effects"].items() if v["system"] == system},
            "means": {
                r["arm"]: metrics(r)
                for r in group
                if r["system"] == system and r["panel"] == panel and r["budget"] != "cpu"
            },
            "data": {},
        }
        if study != "trees":
            block["dt"] = config["network" if system == "graph" else "clock"]["dt"]
        for seed in block["seeds"]:
            detail = block["data"][str(seed)] = {}
            for arm in arms:
                name = f"{system}-{arm}-{seed}"
                raw = read(archive / study / "predictions-confirm" / f"{name}.json.gz")[
                    "outputs"
                ]
                require(
                    digest(raw) == hashes[name]["outputs_sha256"], "wrong predictions " + name
                )
                final = raw[str(config["training"]["steps"])][panel]
                z = decode(final["codes"]["current"])
                require(len(block["colors"]) == len(z), "unmatched latent rows")
                stats = next(
                    r
                    for r in seed_rows
                    if r["system"] == system
                    and r["panel"] == panel
                    and r["seed"] == str(seed)
                    and r["arm"] == arm
                    and r["budget"] == "last"
                )
                d = detail[arm] = {
                    "metrics": metrics(stats),
                    **principal(z),
                    "digest": hashes[name]["outputs_sha256"],
                }
                if study == "trees":
                    verdicts = math[system, arm, seed]
                    d["answers"] = [
                        {
                            "text": r["text"],
                            "status": r["status"],
                            "fields": r["fields"],
                            "shift": r["shift"],
                            "product": r["product"],
                            **{
                                k: int(verdicts[k][i])
                                for k in ("verified", "joint", "sentinel_contradicted")
                            },
                        }
                        for i, r in enumerate(final["answers"])
                    ]
                else:
                    d["path"] = render_paths(decode(final["path"]), system == "graph")
        print(
            spec["code"],
            system,
            "checked",
            len(block["seeds"]) * len(arms),
            "prediction digests",
            flush=True,
        )


def build(archive, output, *, subset=False):
    output.mkdir(exist_ok=False, parents=True)
    data = {"systems": {}}
    for study in ("harmonic", "transfer", "trees"):
        charts(
            archive,
            study,
            data["systems"],
            ("base", "joint") if subset else ARMS,
            1 if subset else None,
        )
    summary = ROOT / "overview"
    data["overhead"] = [r for r in table(summary / "overhead.csv") if r["stage"] == "confirm"]
    data["fits"] = [
        {
            k: r[k]
            for k in (
                "arm",
                "system",
                "seed",
                "trainable",
                "deployed",
                "mean_cosine",
                "conflict_fraction",
                "median_scaled_ratio",
            )
        }
        for r in table(summary / "fits.csv")
        if r["stage"] == "confirm"
    ]
    data["budgets"] = [r for r in table(summary / "cost.csv") if r["stage"] == "confirm"]
    data["source"] = read(ROOT / "baseline/inspection.json")["base"]
    from .jepa_figures import draw

    draw(data, output)
    if not subset:
        template = Path(__file__).with_name("jepa_viewer.html").read_text(encoding="utf8")
        payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        )
        require(template.count("%%DATA%%") == 1, "unknown template")
        (output / "index.html").write_text(
            template.replace("%%DATA%%", payload), encoding="utf8", newline="\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--subset", action="store_true", help="Only produce the static figures")
    args = parser.parse_args()
    build(args.archive, args.output, subset=args.subset)
