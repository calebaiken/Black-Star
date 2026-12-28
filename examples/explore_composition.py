"""Export a standalone, offline comparison viewer. Raw rollout panels are optional."""

import argparse
import base64
import csv
import hashlib
import json
import math
import struct
from pathlib import Path

from .repeat_composition import RESULTS, digest, read, require

PANELS = {
    "duffing": ("physics", "force", ["bounded", "augmented", "tail", "polynomial", "hybrid"]),
    "unit": (
        "physics",
        "unit",
        ["energy", "derivative", "frequency", "context", "short", "multi"],
    ),
    "graph": ("restoring", "graph", ["signed", "clipped", "offset", "positive", "message"]),
}


def select_paths(blocks, graph):
    """First of four phases per amplitude or first graph in each (n, topology, alpha)."""
    for block, record in enumerate(blocks):
        b, t, d = record["shape"]
        if graph:
            require((b, t, d) == (12, 81, 4 * (3 + block)), "unexpected graph paths")
        else:
            require((block, b, t, d) == (0, 96, 193, 2), "unexpected clock paths")
        data = base64.b64decode(record["f64"], validate=True)
        stride = 8 * t * d
        require(len(data) == b * stride, "truncated array")
        for i in range(4) if graph else range(0, b, 4):
            yield block * b + i, data[i * stride : (i + 1) * stride], d


def validate(reference, path, width, score):
    """Check the displayed subset against its reported state NRMSE in scalar arithmetic."""
    truth, predicted = (struct.unpack(f"<{len(x) // 8}d", x) for x in (reference, path))
    require(truth[:width] == predicted[:width], "different starting states")
    values = zip(truth[width:], predicted[width:], strict=True)
    error = math.fsum((a - b) ** 2 for a, b in values)
    energy = math.fsum(q**2 for q in truth[width:])
    require(
        math.isclose(math.sqrt(error / energy), score, rel_tol=2e-11, abs_tol=1e-13),
        "inconsistent state error",
    )


def panel(archive, system):
    study, prefix, methods = PANELS[system]
    graph = system == "graph"
    base = RESULTS / study
    directory = base / "confirm/evaluation"
    report = read(directory / "analysis.json")
    manifest = read(directory / "inference.json")
    data = read(base / "design/confirm_test.json.gz")
    require(digest(data) == report["test_sha256"], "changed test data")
    require(
        digest({k: v["outputs_sha256"] for k, v in manifest.items()})
        == report["outputs_sha256"],
        "changed inference manifest",
    )
    section = data[system]["scale"]
    target = section["targets"]
    blocks = [target[str(n)]["states"] for n in range(3, 7)] if graph else [target["states"]]
    refs = list(select_paths(blocks, graph))
    cases = []
    for i, path, width in refs:
        meta = section["inputs"][i if graph else i // 4]
        if graph:
            n = len(meta["mass"])
            label = f"{n} nodes · {meta['topology']} · α {meta['alpha2'] / 2:g}"
            edges = [edge[:2] for edge in meta["edges"]]
        else:
            label = f"Amplitude {meta['radius'] / 10000:g}"
            edges = []
        cases.append(
            {
                "id": i,
                "label": label,
                "d": width,
                "edges": edges,
                "target": base64.b64encode(path).decode("ascii"),
            }
        )
    require(len({c["label"] for c in cases}) == len(cases), "duplicate case")
    curves = {}
    for seed in report["seeds"]:
        for method in methods:
            name = f"{prefix}_{method}-{seed}"
            job = name.replace("graph_clipped", "graph_signed")
            location = archive / study / "predictions-confirm" / f"{job}.json.gz"
            require(
                hashlib.sha256(location.read_bytes()).hexdigest()
                == manifest[job]["file_sha256"],
                f"raw bytes differ for {job}",
            )
            values = read(location)["outputs"]
            require(
                digest(values) == manifest[job]["outputs_sha256"], f"outputs differ for {job}"
            )
            variant = values[f"{name}/300"] if graph else values["variants"]["300"]
            require("last" in variant["roles"], "unexpected budget")
            section = variant["panels"]["scale"]
            entries = []
            for (index, truth, d), (j, path, width) in zip(
                refs, select_paths(section["paths"], graph), strict=True
            ):
                require(index == j and d == width, "different ordering")
                error = section["metrics"]["state_nrmse"][index]
                validate(truth, path, width, error)
                entries.append([base64.b64encode(path).decode("ascii"), error])
            curves[f"{seed}-{method}"] = entries
    return {"cases": cases, "methods": methods, "seeds": report["seeds"], "curves": curves}


def export(output, archive=None):
    with (RESULTS / "overview/contrasts.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    content = {"contrasts": rows, "rollouts": {}}
    if archive is not None:
        for system in PANELS:
            content["rollouts"][system] = panel(archive, system)
    template = Path(__file__).with_name("composition_view.html").read_text(encoding="utf-8")
    text = json.dumps(content, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    # Do not allow even a future arbitrary string in a record to terminate a script tag.
    text = text.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(template.replace("__COMPOSITION_DATA__", text))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, help="original raw runs for interactive paths")
    args = parser.parse_args()
    export(args.output, args.archive)
