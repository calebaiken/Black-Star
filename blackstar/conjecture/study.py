"""CPU-only research runner. All writes live in a newly created run directory."""

import argparse
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from ..generalization.train import digest_weights
from ..geometry.records import publish, publish_bytes, read
from .domains import partitions
from .ir import identifier
from .model import (
    ARMS,
    DEFAULT_WEIGHTS,
    VERSION,
    Proposer,
    ScoreWeights,
    diagnostics,
    losses,
    numeric_features,
)
from .search import proposals
from .verify import Status, verify

CONTROLS = ("uniform", "complexity", "algebraic")
SEEDS = (17, 43, 71)
HOLD = {"A": "capped_plus_free", "B": "coupled"}
DESIGN = Path(__file__).with_name("design.json")
MODES = ("rank", "construct")


def freeze():
    return {
        d: {
            name: {
                "ordered_sha256": identifier([c.record() for c in rows]),
                "members": [c.key for c in rows],
                "families": dict(Counter(c.family for c in rows)),
            }
            for name, rows in partitions(d).items()
        }
        for d in ("A", "B")
    }


def load_fit(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["version"] != VERSION:
        raise ValueError("incompatible action vocabulary")
    model = Proposer(state["domain"])
    model.load_state_dict(state["weights"])
    if digest_weights(model) != state["digest"]:
        raise ValueError("weight digest mismatch")
    return model.eval()


def fit(domain, arm, seed, rows, steps, path):
    start = time.perf_counter()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Proposer(domain)
    init = digest_weights(model)
    optim = torch.optim.Adam(model.parameters(), lr=0.003)
    obs = torch.stack([numeric_features(c.observation.rows) for c in rows])
    order = []
    batches = []
    history = []
    for _ in range(steps):
        if len(order) < 8:
            order += rng.sample(range(len(rows)), len(rows))
        batch, order = order[:8], order[8:]
        batches.append(batch)
        optim.zero_grad(set_to_none=True)
        loss = losses(model, obs[batch], [rows[i].truth for i in batch], arm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        optim.step()
        history.append(float(loss.detach()))
    digest = digest_weights(model)
    buf = BytesIO()
    torch.save(
        {
            "version": VERSION,
            "domain": domain,
            "arm": arm,
            "weights": model.state_dict(),
            "digest": digest,
        },
        buf,
    )
    publish_bytes(path, buf.getvalue())
    restored = load_fit(path)
    return restored, {
        "initial_digest": init,
        "weights": digest,
        "steps": steps,
        "examples": 8 * steps,
        "batch_digest": identifier(batches),
        "first_loss": history[0],
        "last_loss": history[-1],
        "parameters": sum(p.numel() for p in model.parameters()),
        "fit_reload_s": time.perf_counter() - start,
    }


def evaluate(case, method, mode, seed, model, archive, clock, weights, sample):
    # Split metadata, planted construction, family and exact system never enter proposals().
    # Seed inference from observations, not the planted target identifier.
    start = time.perf_counter()
    deadline = start + 0.050 if clock else float("inf")
    search_seed = int(identifier(case.observation.rows)[:12], 16) ^ seed
    shortlist, work = proposals(
        case.observation,
        method,
        mode,
        search_seed,
        model,
        archive,
        w=weights,
        sample=sample,
        deadline=deadline,
    )
    proposal_s = time.perf_counter() - start
    trace = []
    for proposal in shortlist:
        if time.perf_counter() >= deadline:
            break
        verdict = verify(case.system, proposal.candidate, deadline)
        elapsed = time.perf_counter() - start
        trace.append(
            {
                "terms": proposal.candidate.terms,
                "status": verdict.status,
                "evidence": verdict.evidence,
                "history": (*verdict.history, verdict.status),
                "novelty_review": verdict.novelty_review,
                "planted": proposal.candidate == case.truth,
                "confidence": proposal.confidence,
                "score": proposal.score,
                "components": proposal.components,
                "elapsed_s": elapsed,
            }
        )
    elapsed = time.perf_counter() - start
    wins = [
        i + 1
        for i, p in enumerate(trace)
        if p["status"] == Status.symbolically_verified
        and (not clock or p["elapsed_s"] <= 0.050)
    ]
    # Every shortlisted candidate screened before reranking consumes one distinct evaluation.
    first = max(wins[0], work["screened"]) if wins else None
    return {
        "key": case.key,
        "family": case.family,
        "domain": case.truth.domain,
        "mode": mode,
        "method": method,
        "seed": seed,
        "budget": "clock" if clock else "count",
        "proposals": trace,
        "work": work,
        "proposal_s": proposal_s,
        "elapsed_s": elapsed,
        "timed_out": clock and elapsed >= 0.050,
        "first_hit": first,
        "capped_cost": first or 9,
        "hit": bool(wins),
        "planted_hit": any(trace[i - 1]["planted"] for i in wins),
        "submitted": len(shortlist),
    }


def summarize(rows):
    bins = defaultdict(list)
    for r in rows:
        bins[
            tuple(r[k] for k in ("domain", "mode", "family", "budget", "seed", "method"))
        ].append(r)
    out = []
    for keys, group in sorted(bins.items()):
        summary = dict(zip(("domain", "mode", "family", "budget", "seed", "method"), keys))
        summary.update(
            n=len(group),
            verified=sum(r["hit"] for r in group),
            planted=sum(r["planted_hit"] for r in group),
            capped_cost=sum(r["capped_cost"] for r in group) / len(group),
            timeouts=sum(r["timed_out"] for r in group),
            mean_ms=1000 * sum(r["elapsed_s"] for r in group) / len(group),
        )
        out.append(summary)
    return out


def assess(summary):
    data = defaultdict(dict)
    for r in summary:
        if r["family"] == HOLD[r["domain"]]:
            data[r["domain"], r["mode"], r["budget"], r["seed"]][r["method"]] = r
    decisions = defaultdict(list)
    for (domain, mode, budget, seed), group in data.items():
        rates = {k: r["verified"] / r["n"] for k, r in group.items()}
        advantage = rates["combined"] - max(rates[k] for k in CONTROLS)
        margins = (
            {"H6": advantage}
            if budget == "clock"
            else {
                "H1": advantage,
                "H2": group["combined"]["verified"],
                "H3": rates["alignment"] - max(rates["observation"], rates["joint"]),
                "H4": min(
                    rates["predictive"] - rates["joint"], rates["combined"] - rates["alignment"]
                ),
                "H5": min(group[k]["capped_cost"] for k in CONTROLS)
                - group["combined"]["capped_cost"],
            }
        )
        for name, margin in margins.items():
            decisions[name].append(
                {
                    "domain": domain,
                    "mode": mode,
                    "seed": seed,
                    "margin": margin,
                    "passes": margin > 0,
                }
            )
    return {
        k: {"passes": all(r["passes"] for r in rs), "contrasts": rs}
        for k, rs in sorted(decisions.items())
    }


def peak_mib():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("faults", wintypes.DWORD),
                *(
                    (k, ctypes.c_size_t)
                    for k in ("peak", "work", "pp", "p", "np", "n", "page", "pagepeak")
                ),
            ]

        data = Counters()
        data.cb = ctypes.sizeof(data)
        process = ctypes.windll.kernel32.GetCurrentProcess
        process.restype = wintypes.HANDLE
        inspect = ctypes.windll.psapi.GetProcessMemoryInfo
        inspect.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        inspect.restype = wintypes.BOOL
        if not inspect(process(), ctypes.byref(data), data.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return data.peak / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def run(out, stage, weights=DEFAULT_WEIGHTS, sample=False):
    if stage == "final" and (weights != DEFAULT_WEIGHTS or sample):
        raise ValueError("registered final configuration is locked")
    if read(DESIGN) != freeze():
        raise ValueError("split commitment changed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    cpu_start = time.process_time()
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=DESIGN.parents[2],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    meta = {
        "stage": stage,
        "revision": revision,
        "tokenizer": VERSION,
        "python": sys.version,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "threads": torch.get_num_threads(),
        "clock_limit_s": 0.050,
        "candidate_limit": 8,
        "weights": asdict(weights),
        "sample": sample,
        "split_digest": identifier(freeze()),
        "environment_threads": {
            k: os.environ.get(k)
            for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }
    publish(out / "manifest.json", meta)
    rows = []
    fits = []
    for domain in ("A", "B"):
        parts = partitions(domain)
        train = parts["train"]
        cases = parts[stage]
        archive = tuple(set(c.truth.terms) for c in train)
        for seed in SEEDS if stage == "final" else (5,):
            for method in (*CONTROLS, *ARMS):
                model = None
                if method in ARMS:
                    model, m = fit(
                        domain,
                        method,
                        seed,
                        train,
                        60 if stage == "final" else 3,
                        out / f"{domain}-{seed}-{method}.pt",
                    )
                    m.update(domain=domain, seed=seed, method=method)
                    fits.append(m)
                group = [
                    evaluate(c, method, mode, seed, model, archive, clock, weights, sample)
                    for clock in (False, True)
                    for mode in MODES
                    for c in cases
                ]
                if model is not None:
                    m["diagnostics"] = diagnostics(model, cases)
                publish(out / f"{domain}-{seed}-{method}.json.gz", group)
                rows.extend(group)
    summary = summarize(rows)
    publish(out / "summary.json.gz", summary)
    publish(out / "fits.json.gz", fits)
    publish(
        out / "outcome.json",
        {
            "stage": stage,
            "decisions": assess(summary) if stage == "final" else {},
            "rows": len(rows),
            "peak_process_mib": peak_mib(),
            "process_cpu_s": time.process_time() - cpu_start,
            "elapsed_s": time.perf_counter() - start,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "final", "freeze"))
    parser.add_argument(
        "output", type=Path, help="fresh directory (or split-manifest filename for freeze)"
    )
    parser.add_argument(
        "--sample", action="store_true", help="stochastic beam expansion in smoke runs"
    )
    for k, v in asdict(ScoreWeights()).items():
        parser.add_argument("--" + k, type=float, default=v)
    args = parser.parse_args()
    if args.stage == "freeze":
        publish(args.output, freeze())
    else:
        run(
            args.output,
            args.stage,
            ScoreWeights(**{k: getattr(args, k) for k in asdict(ScoreWeights())}),
            args.sample,
        )


if __name__ == "__main__":
    main()
