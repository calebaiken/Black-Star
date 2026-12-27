"""Registered panel benchmark. Run prepare, fit, challenge and evaluate in that order."""

import argparse
import hashlib
import io
import multiprocessing as mp
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy
import sympy
import torch

from ..generalization.train import digest_weights
from ..geometry.records import publish, publish_bytes, read
from ..jepa.diagnostics import covariance
from .ir import identifier
from .panel_models import (
    MAIN,
    SECONDARY,
    SEEDS,
    Reader,
    Search,
    exposed,
    features,
    fit,
    setting,
)
from .panel_trials import EVENT, trial
from .panels import (
    ATOMS,
    PANEL_SEED,
    VERSION,
    audit,
    construct,
    historical_targets,
    panel,
    reachable,
    restore,
)
from .study import peak_mib

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "results/conjecture/panels_v2"
EXTRA_FITS = ("no_hard_negative", "unordered", "half_observations", "width16")
TRAINED = (*MAIN[1:9], *EXTRA_FITS)
CHALLENGE_SEED = 117049
SOURCES = (
    "domains",
    "ir",
    "model",
    "panels",
    "panel_verify",
    "panel_models",
    "panel_trials",
    "panel_run",
    "panel_metrics",
    "panel_report",
    "verify",
    "study",
)


def code_keys():
    return {
        name: hashlib.sha256(
            Path(__file__).with_name(name + ".py").read_text(encoding="utf-8").encode()
        ).hexdigest()
        for name in SOURCES
    }


def training_data(rows, domain):
    return [
        (e.observation, reachable(domain, e.target)[1])
        for e in rows
        if (e.domain, e.split) == (domain, "train")
    ]


def init_cpu():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def isolated(fn, *args):
    # Sequential fresh workers give per-fit/per-evaluation OS peak resident memory.
    ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
    p = ctx.Process(target=fn, args=args)
    p.start()
    p.join()
    if p.exitcode:
        raise RuntimeError(f"{fn.__name__} worker exited {p.exitcode}")


def validate_records(records):
    history = historical_targets()
    rows = []
    for r in records:
        e = restore(r)
        regenerated = construct(e.domain, e.split, e.seed, e.draw)
        if identifier(e.record(history)) != identifier(r) or identifier(
            regenerated.record(history)
        ) != identifier(r):
            raise ValueError("manifest metadata or construction mismatch")
        rows.append(e)
    audit(rows)
    train = [e for e in rows if e.split == "train"]
    for e in rows:
        same = [t for t in train if t.domain == e.domain]
        if e.split == "S2" and e.template in {t.template for t in same}:
            raise ValueError("template leakage")
        if e.split == "S3" and e.family in {t.family for t in same}:
            raise ValueError("family leakage")
        if e.split == "S4" and (
            e.template in {t.template for t in same}
            or {p[:2] for p in e.target} - {p[:2] for t in same for p in t.target}
        ):
            raise ValueError("invalid primitive composition holdout")
        if e.split == "S5" and len(e.target) <= max(len(t.target) for t in same):
            raise ValueError("complexity boundary violated")
    return rows


def prepare(design):
    init_cpu()
    design.mkdir(parents=True, exist_ok=False)
    history = historical_targets()
    examples = panel()
    records = [e.record(history) for e in examples]
    validate_records(records)
    publish(design / "static.json.gz", records)
    pilot = []
    for domain in ATOMS:
        pairs = training_data(examples, domain)
        model, _ = fit(domain, "A8", 911, pairs)
        for name in ("A0", "A8", "A10"):
            search = Search(domain, name, model, [set(c.terms) for _, c in pairs])
            for e in examples:
                if (e.domain, e.split) == (domain, "validation"):
                    r = trial(e, search, 911, 16, None)
                    pilot.append(
                        {
                            "id": e.uid,
                            "domain": domain,
                            "method": name,
                            "wall_s": r["elapsed_s"],
                            "raw": len(r["events"]),
                        }
                    )
    publish(design / "profile.json", pilot)
    p90 = float(np.quantile([r["wall_s"] for r in pilot], 0.9))
    seconds = min(0.1, max(0.01, np.ceil(2 * p90 / 0.005) * 0.005))
    budgets = [1, 4, 16] if p90 > 0.003 else [1, 4, 16, 64]
    plan = {
        "version": VERSION,
        "event_fields": EVENT,
        "development_environment": {
            "os": platform.system(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "sympy": sympy.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "static_digest": identifier(records),
        "profile_digest": identifier(pilot),
        "code": code_keys(),
        "seed": PANEL_SEED,
        "challenge_seed": CHALLENGE_SEED,
        "seeds": SEEDS,
        "models": {n: asdict(setting(n)) for n in (*MAIN, *SECONDARY)},
        "training": {
            "optimizer": "Adam",
            "lr": 0.003,
            "batch": 8,
            "clip": 2,
            "dropout": 0,
            "auxiliary_weight": 0.1,
            "variance_floor": 0.25,
            "weights": "last",
        },
        "grammar": ATOMS,
        "max_terms": 3,
        "preprocessing": "numeric_features and ordered positional integer digit embeddings; fixed sample-local transforms",
        "raw_budgets": budgets,
        "verifier_call_budgets": budgets,
        "primary_k": 16,
        "wall_seconds": float(seconds),
        "profile_rule": "K=1,4,16 plus 64 if validation P90 at K16 <=3 ms; clock = 2*P90 rounded up to 5 ms within [10,100] ms",
        "primary": "Discovery@16 on S2/S3/S4, equal family weights within each domain, A8 vs A0/uniform/shortest",
        "H2": "At least one verified N2 recovery in each S2/S3/S4 stratum at each seed in both domains.",
        "H3": "A6 vs A3, A4, A5",
        "H4": "A7 vs A5 and A8 vs A6",
        "H5": "reduction in restricted first rank (17 for failure)",
        "H6": "clock discovery rate vs three controls",
        "H7": "deferred",
        "cohorts": {
            "primary": list(MAIN),
            "secondary": ["A8", *SECONDARY],
            "secondary_split": "validation",
        },
        "exclusions": "none from frozen denominators; no adaptive model selection or test tuning",
        "statistics": {
            "unit": "family, then distinct parent, crossed paired training seed",
            "bootstrap": 999,
            "seed": 75109,
            "test": "one-sided exact family sign test on nonzero paired effects",
            "multiplicity": "Holm across all directional H1/H3/H4/H5/H6 contrasts",
            "qualification": "positive mean effect, lower bootstrap limit >0 and adjusted p<0.05 for every registered contrast; H2 descriptive threshold",
        },
        "expected_resources": "one CPU thread, sequential workers, <2 GiB resident, planning allowance 5-30 min on laptop; OS and speed vary",
    }
    plan["partitions"] = {
        "S0": "fresh instances of familiar templates",
        "S1": "free part 24 or speed coefficient 7 withheld",
        "S2": "new template within familiar family",
        "S3": "new construction family",
        "S4": "unseen combination of trained primitives",
        "S5": "four terms beyond training maximum two",
        "S6": "post-freeze independent seeded draw",
        "S7": "prefix/grid aliases",
    }
    publish(design / "registration.json", plan)


def registered(design):
    plan = read(design / "registration.json")
    records = read(design / "static.json.gz")
    if (
        plan["static_digest"] != identifier(records)
        or plan["code"] != code_keys()
        or plan["profile_digest"] != identifier(read(design / "profile.json"))
    ):
        raise ValueError("registered source, exposure or pilot changed")
    return plan, validate_records(records)


def fit_id(domain, name, seed):
    return f"{domain}-{name}-{seed}"


def fitted_arm(name):
    if name in ("A0", "uniform", "shortest"):
        return None
    return name if name in TRAINED else "A8"


def train_worker(root, key, domain, name, seed, pairs):
    init_cpu()
    model, receipt = fit(domain, name, seed, pairs)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    data = buf.getvalue()
    publish_bytes(root / "weights" / (key + ".pt"), data)
    receipt.update(file_sha256=hashlib.sha256(data).hexdigest(), peak_mib=peak_mib())
    publish(root / "fits" / (key + ".json"), receipt)


def train_all(design, root):
    plan, rows = registered(design)
    root.mkdir(parents=True, exist_ok=False)
    init_cpu()
    fits = {}
    for domain in ATOMS:
        pairs = training_data(rows, domain)
        for name in TRAINED:
            for seed in plan["seeds"]:
                key = fit_id(domain, name, seed)
                isolated(train_worker, root, key, domain, name, seed, pairs)
                fits[key] = read(root / "fits" / (key + ".json"))
    seal = {
        "registration": identifier(plan),
        "source": plan["code"],
        "grammar": plan["grammar"],
        "preprocessing": plan["preprocessing"],
        "budgets": [plan["raw_budgets"], plan["wall_seconds"]],
        "hyperparameters": plan["models"],
        "optimizer": plan["training"],
        "fits": fits,
    }
    publish(root / "fit-lock.json", seal)


def validate_lock(root, plan):
    seal = read(root / "fit-lock.json")
    expected = {fit_id(d, n, s) for d in ATOMS for n in TRAINED for s in plan["seeds"]}
    if (
        seal["registration"] != identifier(plan)
        or set(seal["fits"]) != expected
        or seal["source"] != code_keys()
    ):
        raise ValueError("incomplete or incompatible prechallenge freeze")
    for key, expected_value in (
        ("grammar", plan["grammar"]),
        ("preprocessing", plan["preprocessing"]),
        ("budgets", [plan["raw_budgets"], plan["wall_seconds"]]),
        ("hyperparameters", plan["models"]),
        ("optimizer", plan["training"]),
    ):
        if seal[key] != expected_value:
            raise ValueError("frozen configuration changed")
    for key, r in seal["fits"].items():
        if (
            r != read(root / "fits" / (key + ".json"))
            or hashlib.sha256((root / "weights" / (key + ".pt")).read_bytes()).hexdigest()
            != r["file_sha256"]
        ):
            raise ValueError("frozen checkpoint changed")
    return seal


def release_challenge(design, root):
    plan, static = registered(design)
    seal = validate_lock(root, plan)
    history = historical_targets()
    released = [e.record(history) for e in panel(("S6",), plan["challenge_seed"], static)]
    publish(
        root / "challenge.json",
        {
            "fit_lock": identifier(seal),
            "registration": identifier(plan),
            "examples": released,
            "examples_sha256": identifier(released),
        },
    )


def evaluate_worker(root, domain, name, seed, examples, pairs, plan, receipt):
    init_cpu()
    key = fit_id(domain, name, seed)
    started, started_cpu = time.perf_counter(), time.process_time()
    model = None
    if receipt:
        model = Reader(receipt["config"]["width"])
        path = root / "weights" / (fit_id(domain, fitted_arm(name), seed) + ".pt")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if digest_weights(model) != receipt["weights"]:
            raise ValueError("wrong checkpoint")
        model.eval()
    search = Search(domain, name, model, [set(c.terms) for _, c in pairs])
    setup_cpu = time.process_time() - started_cpu
    setup_wall = time.perf_counter() - started
    rows = []
    for e in examples:
        for k, dt in ((max(plan["raw_budgets"]), None), (None, plan["wall_seconds"])):
            rows.append(trial(e, search, seed, k, dt))
    diag = {}
    if model:
        with torch.no_grad():
            for split in sorted({e.split for e in examples}):
                subset = [e for e in examples if e.split == split]
                zs = []
                for e in subset:
                    n, s = features(exposed(e.observation, search.config))
                    zs.append(model.context(n[None], s[None], search.config.arm)[0])
                diag[split] = covariance(torch.stack(zs))["effective_rank"]
        if digest_weights(model) != receipt["weights"]:
            raise ValueError("model changed during evaluation")
    publish(root / "trials" / (key + ".json.gz"), rows)
    publish(
        root / "costs" / (key + ".json"),
        {
            "domain": domain,
            "method": name,
            "seed": seed,
            "checkpoint": receipt["weights"] if receipt else None,
            "training": receipt,
            "setup_cpu_s": setup_cpu,
            "setup_wall_s": setup_wall,
            "latent_effective_rank": diag,
            "evaluation_worker_wall_s": time.perf_counter() - started,
            "evaluation_peak_mib": peak_mib(),
        },
    )


def evaluate_all(design, root):
    plan, static = registered(design)
    seal = validate_lock(root, plan)
    release = read(root / "challenge.json")
    if (
        release["fit_lock"] != identifier(seal)
        or release["registration"] != identifier(plan)
        or release["examples_sha256"] != identifier(release["examples"])
    ):
        raise ValueError("challenge is not bound to the checkpoint freeze")
    rows = static + validate_records(release["examples"])
    expected = panel(("S6",), plan["challenge_seed"], static)
    if [e.uid for e in expected] != [r["id"] for r in release["examples"]]:
        raise ValueError("challenge draw order changed")
    audit(rows)
    init_cpu()
    for domain in ATOMS:
        pairs = training_data(static, domain)
        for name in (*MAIN, *SECONDARY):
            subset = [
                e
                for e in rows
                if e.domain == domain
                and (
                    e.split.startswith("S")
                    and name in MAIN
                    or e.split == "validation"
                    and (name in SECONDARY or name == "A8")
                )
            ]
            for seed in plan["seeds"]:
                parent = fitted_arm(name)
                receipt = seal["fits"][fit_id(domain, parent, seed)] if parent else None
                isolated(
                    evaluate_worker, root, domain, name, seed, subset, pairs, plan, receipt
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "fit", "challenge", "evaluate", "report"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--design", type=Path, default=DESIGN)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.path)
    elif args.action == "report":
        from .panel_report import report

        report(args.design, args.path)
    else:
        {"fit": train_all, "challenge": release_challenge, "evaluate": evaluate_all}[
            args.action
        ](args.design, args.path)


if __name__ == "__main__":
    main()
