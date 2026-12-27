"""Stage addressed, deterministic CPU training and independent benchmark sessions."""

import time
from pathlib import Path
from random import Random

import psutil
import torch

from ..conjecture.domains import grammar
from ..conjecture.ir import identifier
from ..conjecture.panels import reachable
from ..geometry.records import publish, read
from . import data
from .storage import database, get, load, put, save, writer
from .transfer import (
    ARMS,
    Network,
    grammar_table,
    minibatch,
    other,
    propose,
    synthetic,
    tensors,
    update,
    weights,
)
from .verification import Grader


def prepared(root, cfg):
    path = root / "manifest.json"
    schema = {k: cfg[k] for k in ("profile", "parents", "per_family")} | {"domains": ["A", "B"]}
    if not path.exists():
        rows = [
            e
            for d in "AB"
            for e in data.build(d, schema["profile"], schema["parents"], schema["per_family"])
        ]
        publish(path, data.manifest(rows, schema))
    record = read(path)
    if record["configuration"] != schema:
        raise ValueError("run manifest configuration mismatch")
    return data.validate(record), record["digest"]


def setup(cfg):
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)


def train(db, bank, domain, arm, seed, cfg, binding):
    key = f"{domain}-{arm}-{seed}"
    torch.manual_seed(seed)
    model = Network(cfg["width"])
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    step = load(db, key, binding, model, opt, required=False)
    previous = get(db, f"history/{key}/{step}") or {}
    elapsed = previous.get("cpu_s", 0.0)
    wall = previous.get("wall_s", 0.0)
    half = cfg["steps"] // 2
    start = time.process_time()
    clock = time.perf_counter()
    for i in range(step, cfg["steps"]):
        if i == half:
            opt = torch.optim.Adam(model.parameters(), lr=0.002)
        batch = minibatch(bank, arm, domain, i, cfg, seed)
        loss = update(model, opt, batch, arm == "C7" and i >= half)
        if elapsed + time.process_time() - start > cfg["fit_cpu_seconds"]:
            raise RuntimeError("registered fit CPU budget exhausted")
        last = i + 1
        if last in (half, cfg["steps"]) or last % cfg["checkpoint_every"] == 0:
            cpu = elapsed + time.process_time() - start
            meta = {
                "domain": domain,
                "arm": arm,
                "seed": seed,
                "loss": loss,
                "cpu_s": cpu,
                "wall_s": wall + time.perf_counter() - clock,
                "presentations": last * cfg["batch"],
                "parameters": sum(p.numel() for p in model.parameters()),
                "weights": weights(model),
                "shared_weights": weights(model.shared),
                "shared_frozen": arm == "C7" and last > half,
            }
            save(db, key, last, model, opt, binding, meta, last == half)
    return key


def evaluate(
    db, grader, rows, table, domain, arm, seed, cfg, binding, stage="final", eval_domain=None
):
    d = eval_domain or domain
    key = f"{domain}-{arm}-{seed}"
    model = None
    if arm not in ("exact", "uniform"):
        torch.manual_seed(seed)
        model = Network(cfg["width"]).eval()
        if arm != "untrained":
            step = load(db, key + ("-mid" if stage == "mid" else ""), binding, model)
            expected = cfg["steps"] // (2 if stage == "mid" else 1)
            if step != expected:
                raise ValueError("incomplete fit")
    for e in rows:
        if (e.domain, e.split) != (d, "test"):
            continue
        name = f"trial/{key}/{stage}/{e.uid}"
        if get(db, name) is not None:
            continue
        start = time.perf_counter()
        cpu = time.process_time()
        words = table[d][0]
        if arm == "exact":
            wl = None
        elif arm == "uniform":
            wl = Random(identifier([seed, e.observation.rows])).sample(
                words, min(len(words), cfg["candidate_budget"])
            )
        else:
            wl = propose(model, e.observation, table[d], cfg["candidate_budget"])
        gen_cpu = time.process_time() - cpu
        gen_s = time.perf_counter() - start
        receipt = grader(e, wl, cfg)
        ev = receipt["events"]
        hits = [(i + 1, t) for i, (t, status, _) in enumerate(ev) if status == "verified"]
        truth = reachable(d, e.target)[1].terms
        row = {
            "id": e.uid,
            "family": e.family,
            "domain": d,
            "target_domain": domain,
            "arm": arm,
            "seed": seed,
            "stage": stage,
            "sampled_worker_rss_mib": (
                psutil.Process().memory_info().rss
                + (
                    psutil.Process(grader.process.pid).memory_info().rss
                    if grader.process
                    else 0
                )
            )
            / 2**20,
            "first_rank": hits[0][0] if hits else None,
            "returned_support": [abs(t) for t in hits[0][1]] if hits else [],
            "target_support": [abs(t) for t in truth],
            "planted_rank": next((i for i, t in hits if tuple(t) == truth), None),
            "raw": len(wl) if wl is not None else len(ev),
            "pool_scored": len(words) if model is not None else 0,
            "generation_s": gen_s,
            "generation_cpu_s": gen_cpu,
            "elapsed_s": time.perf_counter() - start,
            **receipt,
        }
        with db:
            put(db, name, row)


def run(root, cfg, action, experiment, resume):
    setup(cfg)
    with writer(root):
        rows, digest = prepared(root, cfg)
        if action == "generate":
            return {
                "manifest": str(root / "manifest.json"),
                "parents": len(rows),
                "digest": digest,
            }
        db = database(root / "progress.sqlite")
        try:
            fixed = {k: v for k, v in cfg.items() if k not in ("max_runtime", "memory_limit")}
            binding = identifier([data.VERSION, digest, fixed, source_id()])
            plan = get(db, "plan")
            if plan and plan["binding"] != binding:
                raise ValueError("frozen configuration or source changed")
            if plan and not resume and action != "benchmark":
                raise ValueError("existing progress; pass --resume")
            if not plan:
                with db:
                    put(
                        db,
                        "plan",
                        {
                            "config": cfg,
                            "manifest": digest,
                            "binding": binding,
                            "source": source_id(),
                        },
                    )
            domains = {"partitions": "A", "invariants": "B", "transfer": "AB", "both": "AB"}[
                experiment
            ]
            jobs = [
                (d, a, s)
                for d in domains
                for a in (ARMS[d] if experiment == "transfer" else ARMS[d][:1])
                for s in cfg["seeds"]
            ]
            bank = {
                (d, i): tensors(
                    [
                        data.supervision(e)
                        for e in rows
                        if (e.domain, e.split) == (d, f"train{i}")
                    ]
                )
                for i in range(2)
                for d in "AB"
            }
            if action in ("train", "run"):
                for d, a, s in jobs:
                    bank["unrelated", 0] = synthetic(cfg["parents"], s + 250)
                    train(db, bank, d, a, s, cfg, binding)
            if action in ("run", "benchmark"):
                if (
                    cfg["max_cache"]
                    < sum(1 for d in domains for _ in grammar(d)) + 4 * cfg["parents"]
                ):
                    raise ValueError("grammar and bank exceed cache limit")
                tables = {d: grammar_table(d) for d in domains}
                with Grader() as grader:
                    for d in domains:
                        for s in cfg["seeds"]:
                            for a in ("exact", "uniform", "untrained"):
                                evaluate(db, grader, rows, tables, d, a, s, cfg, binding)
                    for d, a, s in jobs:
                        evaluate(db, grader, rows, tables, d, a, s, cfg, binding)
                        if a in ("C3", "C4"):
                            for stage in ("mid", "final"):
                                evaluate(
                                    db,
                                    grader,
                                    rows,
                                    tables,
                                    d,
                                    a,
                                    s,
                                    cfg,
                                    binding,
                                    stage,
                                    other(d),
                                )
            return {
                "fits_requested": len(jobs),
                "progress": str(root / "progress.sqlite"),
                "action": action,
            }
        finally:
            db.close()


def source_id():
    import hashlib

    root = Path(__file__).parent
    paths = [*root.glob("*.py"), root / "prior_targets.json"]
    for name in ("panel_verify", "panels", "ir", "domains", "model", "verify"):
        paths.append(root.parent / "conjecture" / (name + ".py"))
    return identifier(
        {
            p.name: hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
            for p in paths
        }
    )
