"""A timed policy receives a request only. Commit choices before joining independent labels."""

from dataclasses import asdict
from random import Random
from time import process_time

import torch
from torch.nn import functional as F

from ..discovery import storage
from ..generalization.partition import sha
from ..geometry.records import publish, read
from .controls import control, grow
from .experiment import PROFILES, TASKS, measure, prepare, rss, summary
from .model import choose
from .state import ACTIONS, batch, observe
from .training import ARMS, AUX, dataset, fit, view

CONTROLS = ("fixed", "cheapest", "hand", "tree", "nearest", "uniform")
POLICIES = ("cost_0.25", "cost_1", "selective", "calibrated")
LIVE = (*CONTROLS, "logistic", "mlp", "metis", *POLICIES)


@torch.no_grad()
def settings(model, dev, cal, domain):
    logits, _ = model(cal.x, cal.ids, domain)
    temp = min(
        (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0),
        key=lambda t: float(F.binary_cross_entropy_with_logits(logits / t, cal.y)),
    )
    logits, _ = model(dev.x, dev.ids, domain)
    confidence = logits.sigmoid().amax(1)
    return {"temperature": temp, "threshold": float(confidence.median())}


@torch.no_grad()
def infer(model, state, arm, options):
    x, ids, valid = batch([state])
    logits, cost = model(view(x, arm), ids, state.domain)
    decision = choose(
        logits,
        cost,
        valid,
        penalty={"cost_0.25": 0.25, "cost_1": 1.0}.get(arm, 0.0),
        temperature=options["temperature"] if arm == "calibrated" else 1.0,
        threshold=options["threshold"] if arm == "selective" else 0.0,
    )
    return int(decision.index.item()), decision.probability[0].tolist(), cost[0].tolist()


def deploy(domain, rows, models, policy, arm, live):
    records = []
    for case in rows:
        start = process_time()
        i, p, c = policy(case[0])
        routing = process_time() - start
        if i == -1 and arm == "selective":
            action = None
        else:
            if not 0 <= i < len(ACTIONS[domain]):
                raise ValueError("invalid choice")
            action = ACTIONS[domain][i]
        record = {
            "key": sha(asdict(case[0])),
            "action": action,
            "p": p,
            "cost": c,
            "routing": routing,
        }
        if live and action is not None:
            outcome = measure(domain, case, action, models)
            outcome.pop("proof", None)
            record["outcome"] = outcome
        records.append(record)
    return records


def inputs(root, profile, confirm, auxiliary):
    banks, models, labels, train, dev, cal = {}, {}, {}, {}, {}, {}
    for d in TASKS:
        frozen = read(root / f"{d}-development.json.gz")
        banks[d], models[d], receipt = prepare(d, profile, confirm)
        if (
            frozen["profile"] != profile
            or frozen["specialists"]["weights"] != receipt["weights"]
        ):
            raise ValueError("specialist or profile mismatch")
        labels[d] = frozen["data"]
        for key, target in [("train", train), ("development", dev), ("calibration", cal)]:
            rows = banks[d][key]
            if [sha(asdict(r[0])) for r in rows] != [r["key"] for r in labels[d][key]]:
                raise ValueError("unaligned data")
            target[d] = dataset(d, rows, labels[d][key], auxiliary and key == "train")
    return banks, models, labels, train, dev, cal


def run(root, profile, mode, *, width=32, updates=None, auxiliary=False, stop=None):
    cfg = PROFILES[profile]
    updates = cfg.updates if updates is None else updates
    confirm = mode == "confirm"
    run_spec = {
        "profile": profile,
        "updates": updates,
        "width": width,
        "auxiliary": auxiliary,
        "seeds": list(cfg.seeds),
    }
    path = root / "fit.json"
    if path.exists() and read(path) != run_spec:
        raise ValueError("changed study options")
    if not path.exists():
        if mode != "fit":
            raise ValueError("train first")
        publish(path, run_spec)
    if confirm and (profile != "qualification" or updates != cfg.updates or width != 32):
        raise ValueError("confirmation requires the registered profile")
    banks, models, labels, train, dev, cal = inputs(root, profile, confirm, auxiliary)
    db = storage.database(root / "routers.sqlite")
    try:
        for domain in TASKS:
            split = "confirmation" if confirm else "development"
            rows = banks[domain][split]
            result = []
            if mode != "fit":
                baseline = summary(domain, labels[domain]["development"])
                tree = grow(train[domain].x.numpy(), train[domain].y.numpy())
                for arm in CONTROLS:
                    for seed in cfg.seeds if arm == "uniform" else cfg.seeds[:1]:
                        rng = Random(seed)

                        def policy(
                            problem,
                            arm=arm,
                            rng=rng,
                            domain=domain,
                            tree=tree,
                            baseline=baseline,
                        ):
                            if arm in ("fixed", "cheapest"):
                                i = ACTIONS[domain].index(baseline[arm])
                            else:
                                i = control(arm, observe(problem), train[domain], tree, rng)
                            return i, None, None

                        records = deploy(domain, rows, models[domain], policy, arm, True)
                        result.append({"arm": arm, "seed": seed, "records": records})
            arms = (*ARMS, *AUX) if domain == "clock" and auxiliary else ARMS
            for seed in cfg.seeds:
                for arm in arms:
                    model, receipts = fit(
                        db, train, dev, domain, arm, seed, updates, width, stop, mode != "fit"
                    )
                    if stop is not None:
                        return
                    if mode == "fit":
                        continue
                    options = (
                        settings(model, dev[domain], cal[domain], domain)
                        if arm == "metis"
                        else {}
                    )
                    for variant in ("metis", *POLICIES) if arm == "metis" else (arm,):

                        def policy(problem, model=model, variant=variant, options=options):
                            return infer(model, observe(problem), variant, options)

                        # Secondary interventions are paired counterfactual lookups, never timed as deployment.
                        records = deploy(
                            domain, rows, models[domain], policy, variant, variant in LIVE
                        )
                        result.append(
                            {
                                "arm": variant,
                                "seed": seed,
                                "records": records,
                                "fit": receipts,
                                "options": options,
                            }
                        )
                print(mode, domain, seed, round(rss(), 1), "MiB", flush=True)
            if mode != "fit":
                file = root / f"{domain}-{split}-predictions.json.gz"
                if file.exists():
                    check_choices(read(file), result)
                else:
                    publish(file, result)
    finally:
        db.close()


def check_choices(reference, replay):
    def choices(items):
        return [
            (
                r["arm"],
                r["seed"],
                [
                    (
                        v["key"],
                        v["action"],
                        v["p"],
                        v["cost"],
                        v.get("outcome", {}).get("success"),
                    )
                    for v in r["records"]
                ],
            )
            for r in items
        ]

    if choices(reference) != choices(replay):
        raise ValueError("decisions failed to replay")
