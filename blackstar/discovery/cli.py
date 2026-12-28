"""Black Star discovery CLI, with explicit profile and resource overrides."""

import argparse
import json
import sys
from pathlib import Path

from .config import PROFILES, config


def parser():
    p = argparse.ArgumentParser(prog="python -m blackstar discovery")
    p.add_argument(
        "action",
        choices=(*PROFILES, "generate", "audit", "train", "benchmark", "verify", "report"),
    )
    p.add_argument(
        "--experiment", choices=("partitions", "invariants", "transfer", "both"), default="both"
    )
    p.add_argument("--profile", choices=PROFILES)
    p.add_argument("--config", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--seed", type=int)
    p.add_argument("--threads", type=int)
    p.add_argument("--memory-limit", type=int, help="sampled whole-process-tree ceiling in MiB")
    p.add_argument("--max-runtime", type=float, help="seconds for this invocation")
    p.add_argument("--candidate-budget", type=int)
    p.add_argument("--output", "--run", dest="output", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--candidate", type=Path, help="NEXUS v2 verify request")
    return p


def main(argv=None, worker=False):
    argv = sys.argv[1:] if argv is None else argv
    p = parser()
    a = p.parse_args(argv)
    profile = a.action if a.action in PROFILES else a.profile or "smoke"
    overrides = {
        k: getattr(a, k)
        for k in ("threads", "memory_limit", "max_runtime", "candidate_budget")
        if getattr(a, k) is not None
    }
    if a.seed is not None:
        overrides["seeds"] = [a.seed]
    cfg = config(profile, a.config, overrides)
    if (a.profile and a.profile != cfg["profile"]) or (
        a.action in PROFILES and a.action != cfg["profile"]
    ):
        p.error("profile selections disagree")
    root = a.output or Path("runs/discovery") / cfg["profile"]
    if a.dry_run:
        print(
            json.dumps(
                {
                    "action": a.action,
                    "output": str(root),
                    "config": cfg,
                    "experiment": a.experiment,
                },
                indent=2,
            )
        )
        return
    if not worker:
        from .resources import supervise

        supervise(argv, cfg, root)
        return
    if a.action == "audit":
        from .data import validate

        doc = json.loads((a.manifest or root / "manifest.json").read_text())
        result = {"audited": len(validate(doc)), "sha256": doc["digest"]}
    elif a.action == "verify":
        if not a.candidate:
            p.error("--candidate is required")
        from .external import verify_file

        result = verify_file(a.candidate, cfg)
    elif a.action == "report":
        from .reporting import report

        result = report(root)
    else:
        from .study import run

        result = run(
            root, cfg, "run" if a.action in PROFILES else a.action, a.experiment, a.resume
        )
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main(worker=True)
