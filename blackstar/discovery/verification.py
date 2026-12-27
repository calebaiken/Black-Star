"""Finite symbolic jobs, with one supervised spawn worker for an entire benchmark."""

import multiprocessing as mp
import time
from types import SimpleNamespace

from ..conjecture.ir import Candidate
from ..conjecture.panel_verify import grade, gradient, reconstructed_actions
from ..conjecture.panels import program_terms
from ..conjecture.verify import series


def check_limits(e, words, cfg):
    # Bounds include expanded products, formal coefficient DP and the sparse Lie product.
    if e.domain == "A":
        sizes = [(s, p.cap) for p in e.system for s in p.sizes()]
        deg = sum(s * (cap or 1) for s, cap in sizes) + max(
            (sum(abs(t) * 2 for t in w) for w in words if w), default=0
        )
        nodes = 1 + 6 * (len(sizes) + max((len(w) for w in words if w), default=0))
        bits = 1 + sum((cap + 1 if cap else 2).bit_length() for s, cap in sizes) + 3
        # Product of up to three geometric factors through order 64.
        bits = max(bits, (65 ** max(3, len(sizes))).bit_length())
    else:
        terms = (*e.system.dx, *e.system.dy)
        deg = max(i + j for i, j, _ in terms) + 7
        nodes = 6 * (len(terms) + 3)
        bits = max(abs(a).bit_length() for _, _, a in terms) + deg * 2 + 12
    return deg <= cfg["max_degree"] and nodes <= cfg["max_nodes"] and bits <= cfg["max_bits"]


def check_query(e, words, cfg):
    start = time.perf_counter()
    cpu = time.process_time()

    def result(events, status):
        return {
            "events": events,
            "status": status,
            "verification_s": time.perf_counter() - start,
            "verification_cpu_s": time.process_time() - cpu,
        }

    if not check_limits(e, words or [], cfg):
        return result([], "resource_limit")
    if words is None and e.domain == "B":
        # Bound exact elimination by minors of the 16 x 10 integer Lie matrix.
        # Monomials have degree <= 7 and observation coordinates have |x|, |y| <= 2.
        entry = max(abs(u) + abs(v) for _, _, u, v in e.observation.rows) * 7 * 2**6
        minor_bits = 10 * (entry.bit_length() + 2) + 1
        if 2 * minor_bits + 1 > cfg["max_bits"]:
            return result([], "resource_limit")
    if words is None:
        words = list(reconstructed_actions(e.observation))[: cfg["candidate_budget"]]
    if len(words) > cfg["candidate_budget"] or not check_limits(e, words, cfg):
        return result([], "resource_limit")
    events = []
    seen = set()
    for w in words:
        if time.perf_counter() - start >= cfg["symbolic_seconds"]:
            return result(events, "timeout")
        try:
            c = Candidate(e.domain, w)
        except ValueError:
            events.append([w, "invalid", None])
            continue
        if w in seen:
            events.append([w, "duplicate", None])
            continue
        seen.add(w)
        prefix, stress, ok = grade(e.system, e.observation, c)
        if time.perf_counter() - start >= cfg["symbolic_seconds"]:
            return result(events + [[w, "late", None]], "timeout")
        proof = None
        if ok:
            proof = (
                "finite product cross multiplication"
                if e.domain == "A"
                else "identically zero polynomial Lie derivative"
            )
        elif not prefix and not events:
            if e.domain == "A":
                v = series(SimpleNamespace(domain="A", terms=tuple(2 * t for t in w)), 24)
                i = next(i for i, r in enumerate(e.observation.rows) if r[0] != v[i])
                proof = {"degree": i, "candidate": v[i], "observed": e.observation.rows[i][0]}
            else:
                for x, y, u, v in e.observation.rows:
                    hx, hy = gradient(program_terms(c), x, y)
                    if hx * u + hy * v:
                        proof = {"point": [x, y], "Lie": hx * u + hy * v}
                        break
        events.append(
            [
                w,
                "verified"
                if ok
                else "symbolic_refutation"
                if stress
                else "stress_refutation"
                if prefix
                else "observation_refutation",
                proof,
            ]
        )
    return result(events, "complete")


def worker(conn):
    conn.send(True)
    try:
        while True:
            args = conn.recv()
            if args is None:
                break
            conn.send(check_query(*args))
    except EOFError:
        pass
    finally:
        conn.close()


class Grader:
    def __init__(self):
        self.process = None

    def close(self):
        if self.process is not None:
            self.conn.close()
            self.process.terminate()
            self.process.join()
            self.process.close()
            self.process = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __call__(self, e, words, cfg):
        if self.process is None:
            ctx = mp.get_context("spawn")
            self.conn, child = ctx.Pipe()
            self.process = ctx.Process(target=worker, args=(child,), daemon=True)
            self.process.start()
            child.close()
            if not self.conn.poll(60) or not self.conn.recv():
                self.close()
                raise RuntimeError("symbolic worker startup failed")
        start = time.perf_counter()
        self.conn.send((e, words, cfg))
        if self.conn.poll(cfg["symbolic_seconds"]):
            return self.conn.recv()
        self.close()
        return {
            "events": [],
            "status": "timeout",
            "verification_s": time.perf_counter() - start,
            "verification_cpu_s": None,
        }
