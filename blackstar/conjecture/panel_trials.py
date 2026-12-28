"""Charge complete attempted outputs at emission. Keep grading outside the proposer."""

import time

from .ir import Candidate, identifier
from .panel_models import exposed
from .panel_verify import grade, wedge
from .panels import affine_key, program_terms, reachable

# Compact per-emission receipt. Times are cumulative elapsed since this query began.
EVENT = (
    "terms",
    "confidence",
    "status",
    "prefix",
    "stress",
    "planted",
    "independent",
    "independent_of_plant",
    "completed_s",
    "inference_cpu_s",
    "inference_wall_s",
    "verification_cpu_s",
    "verification_wall_s",
    "total_cpu_s",
)


def trial(e, search, seed, cap, seconds):
    start = time.perf_counter()
    start_cpu = time.process_time()
    deadline = float("inf") if seconds is None else start + seconds
    obs = exposed(e.observation, search.config)
    info = {"pool_scored": 0}
    key = int(identifier([obs.domain, obs.rows])[:12], 16) ^ seed
    stream = search.stream(obs, key, info)
    seen = set()
    basis = []
    events = []
    gen_cpu = time.process_time() - start_cpu
    gen_wall = time.perf_counter() - start
    ver_cpu = ver_wall = 0.0
    while (cap is None or len(events) < cap) and time.perf_counter() < deadline:
        w, cpu = time.perf_counter(), time.process_time()
        emission = next(stream, False)
        gen_cpu += time.process_time() - cpu
        gen_wall += time.perf_counter() - w
        if emission is False:
            break
        terms, p = emission
        completed = time.perf_counter()
        prefix = stress = planted = independent = other = False
        try:
            candidate = Candidate(e.domain, terms)
            if len(terms) > search.config.atoms:
                raise ValueError("outside active grammar")
        except ValueError:
            candidate = None
        if time.perf_counter() >= deadline:
            status = "late_proposal"
        elif candidate is None:
            status = "invalid"
        elif terms in seen:
            status = "duplicate"
        else:
            seen.add(terms)
            w, cpu = time.perf_counter(), time.process_time()
            prefix, stress, ok = grade(e.system, obs, candidate)
            completed = time.perf_counter()
            ver_cpu += time.process_time() - cpu
            ver_wall += time.perf_counter() - w
            status = "verified" if ok else "refuted"
            if completed >= deadline:
                status = "late_grade"
            if status == "verified":
                t = program_terms(candidate)
                planted = (
                    t == e.target if e.domain == "A" else affine_key(t) == affine_key(e.target)
                )
                independent = not basis or (
                    e.domain == "B" and len(basis) == 1 and wedge(t, basis[0])
                )
                other = e.domain == "B" and wedge(t, e.target)
                if independent:
                    basis.append(t)
        events.append(
            [
                terms,
                p,
                status,
                prefix,
                stress,
                planted,
                independent,
                other,
                completed - start,
                gen_cpu,
                gen_wall,
                ver_cpu,
                ver_wall,
                time.process_time() - start_cpu,
            ]
        )
    stream.close()
    elapsed = time.perf_counter() - start
    return {
        "id": e.uid,
        "split": e.split,
        "family": e.family,
        "parent": e.ancestry[0],
        "domain": e.domain,
        "seed": seed,
        "method": search.name,
        "cap": cap,
        "seconds": seconds,
        "grammar_size": search.grammar_size,
        "reachability": reachable(e.domain, e.target, search.config.atoms)[0],
        "events": events,
        "pool_scored": info["pool_scored"],
        "elapsed_s": elapsed,
        "inference_cpu_s": gen_cpu,
        "generation_wall_s": gen_wall,
        "verification_cpu_s": ver_cpu,
        "verification_wall_s": ver_wall,
        "total_cpu_s": time.process_time() - start_cpu,
        "timeout": seconds is not None and elapsed >= seconds,
    }
