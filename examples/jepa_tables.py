"""Readable contrasts from registered data. Never select endpoints from their scores."""

import argparse
from pathlib import Path
from statistics import fmean

from .composition_checks import table
from .repeat_composition import load, read, require

ROOT = Path("results/jepa")
ARMS = {
    "base": "A",
    "joint": "B",
    "observable": "C",
    "detached": "D",
    "shuffled": "E",
    "stop": "Stop",
    "short": "Short",
}


def formatted(x):
    return f"{float(x):.5g}"


def render():
    lines = [
        "# Confirmation results by registered question",
        "",
        "[Research report](../../JEPA_REPORT.md) · [Full precision](overview/contrasts.csv) · [Paired seed differences](overview/paired.csv) · [Timing](overview/overhead.csv)",
        "",
        "All comparisons subtract the named control from B. Lower favors B on H and T. Higher favors B on X. Each table gives the two means, signed paired difference, sample SD of the five paired seed differences and a descriptive 95% crossed interval. Values are rounded to five significant digits. Gaps below printed precision can have nonzero intervals.",
        "",
        "A is the original fit. B is joint JEPA. C predicts a fixed observation code. D detaches the context. E shuffles targets. Stop uses the current encoder. Short trains the first target only. The CPU prefix uses frozen pilot timings. Use the four full-update comparisons and the B−A prefix on the main metric together. Other outcomes are reported separately. The intervals condition on these panels with no multiplicity adjustment.",
        "",
    ]

    def records(name):
        return [
            r for r in table(ROOT / "overview" / (name + ".csv")) if r["stage"] == "confirm"
        ]

    skills = records("latent_skill")
    costs = records("overhead")
    total = 0
    for name in ("harmonic", "transfer", "trees"):
        cfg = read(Path(f"configs/jepa_{name}.json"))
        plan = read(ROOT / name / "selection.json")
        ledger = ROOT / name / "confirm"
        _, fits, report = load(ledger)
        cases = table(ledger / "evaluation/per_seed.csv")
        for system, spec in cfg["systems"].items():
            code = spec["code"]
            primary = spec.get("endpoint", "state_nrmse")
            panel = spec["primary"]
            seeds = cfg["stages"]["confirm"]["seeds"]
            effects = [e for e in report["effects"].values() if e["system"] == system]
            total += len(effects)
            main = [d for d in effects if d["endpoint"] == primary]
            require(
                {(r["budget"], r["second"]) for r in main}
                == {
                    ("last", "base"),
                    ("last", "observable"),
                    ("last", "detached"),
                    ("last", "shuffled"),
                    ("cpu", "base"),
                }
                and len(main) == 5,
                "primary grid",
            )
            good = sum(e["favorable_interval"] for e in main)
            lines.extend(
                [
                    f"## {code} · {system}",
                    "",
                    "".join(
                        [
                            f"Panel **{panel}** · λ {plan['weights'][system]} · ",
                            f"**{good}/5** required intervals favor B · ",
                            f"[Per-seed data]({name}/confirm/evaluation/per_seed.csv)",
                        ]
                    ),
                    "",
                    "| Endpoint | Control | Budget | B | Control mean | Δ | Paired SD | Interval | Favors B |",
                    "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
                ]
            )
            for d in sorted(
                effects,
                key=lambda q: (
                    q["endpoint"] != primary,
                    q["budget"] == "cpu",
                    q["endpoint"],
                    q["second"],
                ),
            ):
                label = (
                    d["endpoint"]
                    .replace("_", " ")
                    .replace("nrmse", "NRMSE")
                    .replace("mse", "MSE")
                    .replace("mae", "MAE")
                )
                arm = ARMS[d["second"]]
                budget = "prefix" if d["budget"] == "cpu" else "300"
                if d["status"] == "complete":
                    numbers = " | ".join(
                        formatted(d[k]) for k in ("first_mean", "second_mean", "mean", "sd")
                    )
                    ci = ", ".join(map(formatted, d["interval"]))
                    lines.append(
                        f"| {label} | {arm} | {budget} | {numbers} | [{ci}] | {'Yes' if d['favorable_interval'] else 'No'} |"
                    )
                else:
                    lines.append(
                        f"| {label} | {arm} | {budget} | — | — | — | — | {d['unavailable_pairs']} missing seed–group pairs | No |"
                    )
            lines.extend(
                [
                    "",
                    "**State NRMSE by seed**"
                    if primary == "state_nrmse"
                    else "**Joint recognition by seed**",
                    "",
                    "| Seed | A | B | C | D | E | Stop | Short | B − A |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for seed in seeds:
                values = {
                    r["arm"]: float(r[primary])
                    for r in cases
                    if r["system"] == system
                    and r["panel"] == panel
                    and r["budget"] == "last"
                    and int(r["seed"]) == seed
                }
                require(values["base"] == values["detached"], "detached changed outcome")
                x = [formatted(values[a]) for a in ARMS] + [
                    formatted(values["joint"] - values["base"])
                ]
                lines.append(f"| {seed} | " + " | ".join(x) + " |")
            lines.extend(["", "**Timing and targets**", ""])
            for budget in ("last", "cpu"):
                row = next(
                    r
                    for r in costs
                    if r["arm"] == "joint" and r["system"] == system and r["budget"] == budget
                )
                steps = [
                    plan["prefixes"][system + "-" + k]
                    if budget == "cpu"
                    else cfg["training"]["steps"]
                    for k in ("joint", "base")
                ]
                lines.append(
                    f"* For B at {steps[0]} and A at {steps[1]} updates, the geometric mean CPU ratio was {float(row['ratio']):.3f}× [{float(row['lower']):.3f}, {float(row['upper']):.3f}]."
                )
            selected = [s for s in skills if s["system"] == system and s["skill_change"]]
            if selected:
                better = [s for s in selected if float(s["skill_change"]) > 0]
                wins = sum(
                    (1 if name == "trees" else -1) * float(s["score_change"]) > 0
                    for s in better
                )
                b, d = (
                    fmean(float(s[k]) for s in selected)
                    for k in ("joint_skill", "detached_skill")
                )
                lines.append(
                    f"* At the last registered target, mean skill over persistence was {b:.4g} for B and {d:.4g} for D. B improved this skill on {len(better)} of {len(selected)} seeds. Both skill and the primary outcome improved on {wins} of {len(selected)} seeds."
                )
            else:
                lines.append(
                    "* Persistence error is below the specified minimum. No skill ratio is defined."
                )
            joint = [r for r in fits if r["name"] == system + "-joint"]
            require([r["seed"] for r in joint] == seeds, "missing paired fits")
            lines.append(
                f"* B has {joint[0]['parameters']:,} trainable parameters. Each fit used {joint[0]['presentations']:,} presentations and {joint[0]['extra']['auxiliary_vectors']:,} auxiliary targets."
            )
            lines.append("")
    require(
        len(read(ROOT / "overview/summary.json")["confirm_ids"]) == total, "question coverage"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    with parser.parse_args().output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(render())
