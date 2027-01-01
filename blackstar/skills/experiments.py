"""Reproducible pilot/confirm experiments for the OpenCode research branch.

Stages:
  prepare  -- generate and freeze the confirm task set + dataset hash
  pilot    -- end-to-end smoke run on the small pilot task set (never confirm counts)
  confirm  -- locked evaluation using the frozen task file

All evaluations share task assumptions, budgets and the same independent
verifier.  Heavy blocks are checkpointed under ``runs/opencode`` keyed by a
config + task-set hash, so an interrupted run resumes at block granularity.
"""

from __future__ import annotations

import os

for _thread_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    if os.environ.get(_thread_var) != "1":
        os.environ[_thread_var] = "2"

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import psutil
import sympy as sp
import torch

from ..mir import Assumptions, Store, equivalence, parse
from .benchmark import (
    fit_logistic,
    ladder_analysis,
    mir_benchmark,
    paired_stats,
    predict_logistic,
    split_key,
    stop_features,
    summarize,
)
from .engine import Budget, Engine
from .macro import Macro, TraceExample, mine_macros
from .memory import StructuralMemory, structural_signature
from .policy import LearnedPolicy, RankExample, action_features, train_ranknet
from .rules import raw_actions
from .tasks import TaskSpec, generate_dataset, generate_pilot
from .verify import ProofStep, verify_trace

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "opencode-research" / "configs" / "opencode_confirm.json"
RESULTS = ROOT / "opencode-research" / "results"
BASE_METHODS = ("dfs_catalog", "dfs_size", "best_first_h", "beam_h", "random_valid")


# ---------------------------------------------------------------------------
# utilities


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def config_hash(cfg: dict) -> str:
    text = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def budget_from(cfg: dict, max_states: int | None = None, max_ver: int | None = None) -> Budget:
    b = cfg["budget"]
    return Budget(
        max_states=int(max_states if max_states is not None else b["max_states"]),
        max_verifications=int(max_ver if max_ver is not None else b["max_verifications"]),
        max_depth=int(b["max_depth"]),
        max_prim_steps=int(b["max_prim_steps"]),
    )


class ResourceGuard:
    """Process-tree RSS guard for the laptop CPU environment."""

    def __init__(self, limit_mib: float = 2560.0, abort_mib: float = 2400.0) -> None:
        self.limit_mib = float(limit_mib)
        self.abort_mib = float(abort_mib)
        if not 0 < self.abort_mib <= self.limit_mib <= 2560:
            raise ValueError("require 0 < abort <= limit <= 2560 MiB")
        self.peak_mib = 0.0
        self.samples = 0

    def rss_mib(self) -> float:
        me = psutil.Process()
        total = me.memory_info().rss
        for child in me.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.NoSuchProcess:
                continue
        return total / 1048576.0

    def check(self) -> None:
        current = self.rss_mib()
        self.samples += 1
        self.peak_mib = max(self.peak_mib, current)
        if current > self.abort_mib:
            raise MemoryError(
                f"resource guard: process-tree RSS {current:.1f} MiB > abort threshold {self.abort_mib}"
            )

    def to_dict(self) -> dict:
        return {
            "peak_process_tree_rss_mib": round(self.peak_mib, 2),
            "samples": self.samples,
            "limit_mib": self.limit_mib,
            "abort_mib": self.abort_mib,
            "exceeded": self.peak_mib > self.limit_mib,
            "abort_exceeded": self.peak_mib > self.abort_mib,
        }


def run_key(outdir: Path) -> str:
    return outdir.name + "-" + hashlib.sha256(str(outdir.resolve()).encode()).hexdigest()[:16]


def source_hash() -> str:
    digest = hashlib.sha256()
    root = ROOT / "blackstar"
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


def checkpoint_dir(outdir: Path) -> Path:
    """Checkpoint directory under ignored ``runs/``, keyed by resolved output path."""
    path = ROOT / "runs" / "opencode" / "checkpoints" / run_key(outdir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def shuffled_macros(macros: tuple[Macro, ...]) -> tuple[Macro, ...]:
    """Invalid-order control macros: reverse each rule sequence (rotate if palindromic)."""
    out: list[Macro] = []
    for macro in macros:
        rules = tuple(reversed(macro.rules))
        if rules == macro.rules:
            rules = macro.rules[1:] + macro.rules[:1]
        out.append(
            Macro(
                name=f"s_{macro.name}",
                rules=rules,
                support_groups=macro.support_groups,
                support_tasks=macro.support_tasks,
                occurrences=macro.occurrences,
                validated_occurrences=macro.validated_occurrences,
                validation_ok=False,
            )
        )
    return tuple(out)


def payload_hash(payload) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def compute_or_load(path: Path, meta: dict, fn, force: bool = False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not force and path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["meta"] == meta and data["sha256"] == payload_hash(data["payload"]):
                return data["payload"], True
        except (ValueError, TypeError, KeyError):
            pass
    payload = fn()
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            {"meta": meta, "payload": payload, "sha256": payload_hash(payload)},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    tmp.replace(path)
    return payload, False


# ---------------------------------------------------------------------------
# dataset preparation


def prepare_frozen(cfg: dict, outpath: Path) -> dict:
    tasks = generate_dataset(cfg["seed_tasks"], per_shape=cfg["per_shape"])
    counts = Counter(t.split for t in tasks)
    shap_counts = Counter(t.shape for t in tasks)
    payload = {
        "meta": {
            "protocol": cfg["protocol"],
            "seed": cfg["seed_tasks"],
            "per_shape": cfg["per_shape"],
            "counts": dict(sorted(counts.items())),
            "shape_counts": dict(sorted(shap_counts.items())),
            "n_tasks": len(tasks),
        },
        "tasks": [t.to_dict() for t in tasks],
    }
    outpath.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=1, ensure_ascii=False)
    with outpath.open("x", encoding="utf-8") as handle:
        handle.write(text)
    return {"path": str(outpath), "sha256": file_sha256(outpath), **payload["meta"]}


def load_tasks(path: Path) -> tuple[list[TaskSpec], dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [TaskSpec.from_dict(record) for record in data["tasks"]], data["meta"]


def training_overlap(splits: dict[str, list[TaskSpec]]) -> dict:
    """Conservative source audit. Retain names and powers, mask literal coefficients.

    Compare inputs only. This catches copied templates even under different
    group names, but cannot certify the absence of algebraic equivalences.
    """

    def key(t, mask):
        s = Store()

        def visit(nid):
            node = s.get(nid)
            if node.op == "num" and mask:
                return ("num", "constant", ())
            args = [visit(i) for i in node.args]
            if node.op in ("mul", "add"):
                args.sort()
            return (node.op, str(node.value), tuple(args))

        return (
            visit(parse(s, t.source)),
            t.variable,
            tuple((k, visit(parse(s, v))) for k, v in t.substitutions),
            replace(t.assumptions, excluded=frozenset()),
            tuple(sorted(visit(parse(s, v)) for v in t.assumptions.excluded)),
        )

    result = {}
    for mask, label in [(False, "exact"), (True, "template")]:
        train = {key(t, mask) for t in splits["train"]}
        result[label] = {
            k: [t.id for t in splits[k] if key(t, mask) in train]
            for k in ("dev", "test", "physics")
        }
    return result


def tasks_by_split(tasks: list[TaskSpec]) -> dict[str, list[TaskSpec]]:
    out: dict[str, list[TaskSpec]] = {}
    seen = set()
    owners = {}
    for task in tasks:
        split = split_key(task)
        if task.id in seen or owners.setdefault(task.group, split) != split:
            raise ValueError(f"duplicate id or group crossing splits: {task.id}")
        seen.add(task.id)
        out.setdefault(split, []).append(task)
    return out


# ---------------------------------------------------------------------------
# rollout and evaluation primitives


@dataclass
class TraceRecord:
    task: TaskSpec
    trace: TraceExample
    store: Store
    target_nid: int
    decisions: list[dict]


def rollout(
    tasks: list[TaskSpec],
    budget: Budget,
    guard: ResourceGuard,
    *,
    method: str = "best_first_h",
    policy: LearnedPolicy | None = None,
    macros: tuple = (),
    use_macros: bool = False,
) -> tuple[list[dict], list[TraceRecord]]:
    engine = Engine(macros=macros, use_macros=use_macros, budget=budget)
    rows: list[dict] = []
    records: list[TraceRecord] = []
    for task in tasks:
        guard.check()
        result = engine.solve(task, method=method, policy=policy)
        row = result.to_dict()
        row.update(split=task.split, family=task.family, shape=task.shape, group=task.group)
        rows.append(row)
        if result.solved:
            trace = engine.build_trace(task, result)
            store = trace.store
            target_nid = parse(store, task.target)
            subs = tuple((name, parse(store, expr)) for name, expr in task.substitutions)
            decisions = []
            for index, rule in enumerate(trace.rules):
                state = trace.states[index]
                choices = raw_actions(store, state, var=task.variable, substitutions=subs)
                label = next(
                    (i for i, action in enumerate(choices) if action.rule == rule), None
                )
                if label is None or choices[label].result != trace.states[index + 1]:
                    raise ValueError(
                        f"cannot reconstruct teacher action for {task.id} at {index}"
                    )
                decisions.append({"state": state, "choices": choices, "label": label})
            records.append(TraceRecord(task, trace, store, target_nid, decisions))
    return rows, records


def evaluate(
    tasks: list[TaskSpec],
    budget: Budget,
    guard: ResourceGuard,
    *,
    method: str,
    macros: tuple = (),
    use_macros: bool = False,
    policy: LearnedPolicy | None = None,
    plans_fn=None,
    beam_width: int = 3,
) -> list[dict]:
    engine = Engine(
        macros=macros,
        use_macros=use_macros,
        budget=budget,
        beam_width=beam_width,
    )
    rows: list[dict] = []
    for task in tasks:
        guard.check()
        plans = plans_fn(task) if plans_fn is not None else ()
        result = engine.solve(task, method=method, policy=policy, plans=plans)
        row = result.to_dict()
        row.update(split=task.split, family=task.family, shape=task.shape, group=task.group)
        rows.append(row)
    return rows


def make_policy_examples(records: list[TraceRecord]) -> list[RankExample]:
    examples: list[RankExample] = []
    for record in records:
        for decision in record.decisions:
            choices = decision["choices"]
            rows = [
                action_features(record.store, decision["state"], action, record.target_nid)
                for action in choices
            ]
            examples.append(
                RankExample(group=record.task.shape, features=rows, label=decision["label"])
            )
    return examples


def retain_macros(
    candidates: list[Macro],
    dev_tasks: list[TaskSpec],
    budget: Budget,
    guard: ResourceGuard,
    *,
    beam_width: int = 3,
) -> tuple[list[Macro], list[dict], list[dict]]:
    """Backward-elimination dev retention gate over validated macros.

    Start from all validated candidates and repeatedly drop the single macro
    whose removal leaves the best lexicographic dev objective
    ``(solved, -mean_verifications, -mean_states, -mean_prim_steps)`` if that
    objective is at least as good as the current library's; stop when every
    single removal is strictly worse.  Trial evaluations are cached by the
    frozenset of active macro names.
    """
    by_name = {m.name: m for m in candidates}
    cache: dict[frozenset[str], tuple[list[dict], dict]] = {}

    def measure(names: frozenset[str]) -> tuple[list[dict], dict]:
        if names in cache:
            return cache[names]
        lib = sorted((by_name[n] for n in names), key=lambda m: m.name)
        rows = evaluate(
            dev_tasks,
            budget,
            guard,
            method="best_first_h",
            macros=tuple(lib),
            use_macros=bool(lib),
            beam_width=beam_width,
        )
        s = summarize(rows)
        cache[names] = (rows, s)
        return rows, s

    def objective(s: dict) -> tuple:
        return (
            int(s["solved"]),
            -round(float(s["mean_verifications"]), 9),
            -round(float(s["mean_states"]), 9),
            -round(float(s["mean_prim_steps"]), 9),
        )

    all_names = frozenset(by_name)
    current_rows, current = measure(all_names)
    kept = set(all_names)
    trace: list[dict] = [
        {
            "action": "baseline_all_validated",
            "kept": sorted(kept),
            "summary": current,
        }
    ]
    while kept:
        trials = []
        for name in sorted(kept):
            trial_names = frozenset(kept - {name})
            rows, s = measure(trial_names)
            trials.append((objective(s), name, trial_names, rows, s))
        # Preserve the original locked implementation (last name on ties).
        best = max(trials, key=lambda item: (item[0], item[1]))
        best_obj, best_name, best_names, best_rows, best_s = best
        removable = best_obj >= objective(current)
        trace.append(
            {
                "action": "remove" if removable else "stop",
                "macro": best_name,
                "removed": bool(removable),
                "trial_kept": sorted(best_names),
                "solved": best_s["solved"],
                "mean_verifications": best_s["mean_verifications"],
                "mean_states": best_s["mean_states"],
                "mean_prim_steps": best_s["mean_prim_steps"],
                "current_solved": current["solved"],
                "current_mean_verifications": current["mean_verifications"],
                "current_mean_states": current["mean_states"],
                "current_mean_prim_steps": current["mean_prim_steps"],
            }
        )
        if not removable:
            break
        kept = set(best_names)
        current_rows, current = best_rows, best_s
    kept_macros = [by_name[name] for name in sorted(kept)]
    return kept_macros, trace, current_rows


# ---------------------------------------------------------------------------
# pipeline blocks


def _macro_dict(macro: Macro) -> dict:
    return macro.to_dict()


def policy_block(
    cfg: dict,
    train_records: list[TraceRecord],
    dev_records: list[TraceRecord],
    stage_out: Path,
) -> tuple[LearnedPolicy, dict]:
    pc = cfg["policy"]
    train_examples = make_policy_examples(train_records)
    dev_examples = make_policy_examples(dev_records)
    model, info = train_ranknet(
        train_examples,
        dev_examples,
        seed=int(pc["seed"]),
        hidden=int(pc["hidden"]),
        epochs=int(pc["epochs"]),
        patience=int(pc["patience"]),
        lr=float(pc["lr"]),
        weight_decay=float(pc["weight_decay"]),
    )
    weights_dir = ROOT / "runs" / "opencode"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weight_path = weights_dir / f"{run_key(stage_out)}_policy.pt"
    torch.save(model.state_dict(), weight_path)
    payload = {
        **info,
        "train_examples": len(train_examples),
        "dev_examples": len(dev_examples),
        "hidden": int(pc["hidden"]),
        "seed": int(pc["seed"]),
        "weights": str(weight_path.relative_to(ROOT)),
    }
    return LearnedPolicy(model), payload


def eval_condition(
    cfg: dict,
    tasks: list[TaskSpec],
    split: str,
    condition: str,
    budget: Budget,
    guard: ResourceGuard,
    outdir: Path,
    meta_base: dict,
    *,
    macros: tuple[Macro, ...],
    policy: LearnedPolicy | None,
    force: bool,
    shuffled: tuple[Macro, ...] = (),
) -> list[dict]:
    safe = condition.replace("+", "_plus_")
    path = checkpoint_dir(outdir) / f"eval_{split}__{safe}.json"
    shuffled_condition = condition.endswith("+shuffled_macros")
    normal_macros = condition.endswith("+macros")
    active_macros = shuffled if shuffled_condition else (macros if normal_macros else ())
    meta = {
        **meta_base,
        "block": "eval",
        "split": split,
        "condition": condition,
        "budget": budget.to_dict(),
        "macro_names": [m.name for m in active_macros],
        "shuffled_control": bool(shuffled_condition),
    }

    def compute():
        if condition == "dfs_learned":
            return evaluate(
                tasks,
                budget,
                guard,
                method="dfs_learned",
                macros=(),
                use_macros=False,
                policy=policy,
                beam_width=cfg["beam_width"],
            )
        use_macros = normal_macros or shuffled_condition
        if shuffled_condition:
            method = condition[: -len("+shuffled_macros")]
        elif normal_macros:
            method = condition[: -len("+macros")]
        else:
            method = condition
        return evaluate(
            tasks,
            budget,
            guard,
            method=method,
            macros=active_macros if use_macros else (),
            use_macros=use_macros,
            beam_width=cfg["beam_width"],
        )

    payload, loaded = compute_or_load(path, meta, compute, force=force)
    print(
        f"  [{split}] {condition}: {'checkpoint' if loaded else 'computed'} rows={len(payload)}",
        flush=True,
    )
    return payload


def memory_block(
    cfg: dict,
    tasks: list[TaskSpec],
    train_records: list[TraceRecord],
    budget: Budget,
    guard: ResourceGuard,
    outdir: Path,
    meta_base: dict,
    force: bool,
) -> dict:
    mc = cfg["memory"]
    memory = StructuralMemory()
    for record in train_records:
        memory.add(record.task, record.trace.rules)
    shuffled = memory.shuffled(seed=int(mc["shuffle_seed"]))
    splits = tasks_by_split(tasks)
    existing_sources = {t.source for t in tasks}
    panel_raw = generate_dataset(
        int(mc["panel_seed"]),
        per_shape={"train": int(mc["panel_per_train_shape"])},
        include=("train",),
    )
    panel: list[TaskSpec] = []
    for index, task in enumerate(panel_raw):
        if task.source in existing_sources:
            continue
        panel.append(replace(task, id=f"mem-panel-{index:03d}", split="memory-panel"))
    panel_sources = {t.source for t in panel}
    result = {
        "memory_records": len(memory),
        "records": memory.to_dict()["records"],
        "panel_size": len(panel),
        "panel_unique_sources": len(panel_sources),
        "panel_shapes": sorted({t.shape for t in panel}),
    }
    for split_name, eval_tasks in (("memory_panel", panel), ("test", splits["test"])):
        path = checkpoint_dir(outdir) / f"memory_{split_name}.json"
        meta = {**meta_base, "block": "memory", "split": split_name, "k": mc["k"]}

        def compute(eval_tasks=eval_tasks, split_name=split_name):
            out = {}
            for mode, mem in (
                ("empty", None),
                ("structural", memory),
                ("shuffled", shuffled),
            ):

                def plans_fn(task, m=mem):
                    if m is None:
                        return ()
                    return m.plans(task, k=int(mc["k"]))

                rows = evaluate(
                    eval_tasks,
                    budget,
                    guard,
                    method="best_first_h",
                    macros=(),
                    use_macros=False,
                    plans_fn=plans_fn,
                    beam_width=cfg["beam_width"],
                )
                out[mode] = rows
                print(
                    f"  [memory:{split_name}] {mode}: {summarize(rows)['solved']}/{len(rows)}",
                    flush=True,
                )
            return out

        payload, _loaded = compute_or_load(path, meta, compute, force=force)
        if split_name == "test":
            excluded = set(training_overlap(splits)["template"]["test"])
            result["exploratory_test_without_training_templates"] = {
                mode: summarize([r for r in rows if r["task_id"] not in excluded])
                for mode, rows in payload.items()
            }
        result[split_name] = {
            "conditions": {mode: summarize(rows) for mode, rows in payload.items()},
            "paired_structural_vs_empty": {
                metric: paired_stats(payload["structural"], payload["empty"], metric)
                for metric in ("solved", "verifications", "states_expanded")
            },
            "paired_structural_vs_shuffled": {
                metric: paired_stats(payload["structural"], payload["shuffled"], metric)
                for metric in ("solved", "verifications", "states_expanded")
            },
        }
    return result


def ladder_block(
    cfg: dict,
    tasks: list[TaskSpec],
    macros: tuple[Macro, ...],
    guard: ResourceGuard,
    outdir: Path,
    meta_base: dict,
    force: bool,
) -> dict:
    splits = tasks_by_split(tasks)
    eval_tasks = splits["test"] + splits["physics"]
    train_tasks = splits["train"]
    ladder = [(int(a), int(b)) for a, b in cfg["ladder"]]
    low, high = ladder[0], ladder[-1]

    def get_ladder(tasks_list, mode, states, ver, name):
        path = checkpoint_dir(outdir) / f"ladder_{name}_{int(mode)}_{states}_{ver}.json"
        meta = {
            **meta_base,
            "block": "ladder",
            "dataset": name,
            "mode": bool(mode),
            "max_states": states,
            "max_ver": ver,
            "macro_names": [m.name for m in macros],
        }

        def compute():
            return evaluate(
                tasks_list,
                budget_from(cfg, states, ver),
                guard,
                method="best_first_h",
                macros=macros if mode else (),
                use_macros=bool(mode),
                beam_width=cfg["beam_width"],
            )

        payload, loaded = compute_or_load(path, meta, compute, force=force)
        print(
            f"  [ladder:{name}] mode={'macros' if mode else 'prim'} {states}/{ver}: "
            f"{'checkpoint' if loaded else 'computed'}",
            flush=True,
        )
        return payload

    rows_by_mode: dict = {}
    for mode in (False, True):
        key = "with_macros" if mode else "primitives"
        by_budget = {}
        for states, ver in ladder:
            by_budget[(states, ver)] = get_ladder(eval_tasks, mode, states, ver, "eval")
        rows_by_mode[key] = by_budget

    # Train-split low/high ladder for the learned STOP gate.
    train_low: dict[bool, list[dict]] = {}
    train_high: dict[bool, list[dict]] = {}
    for mode in (False, True):
        train_low[mode] = get_ladder(train_tasks, mode, low[0], low[1], "train")
        train_high[mode] = get_ladder(train_tasks, mode, high[0], high[1], "train")

    task_by_id = {t.id: t for t in train_tasks + eval_tasks}
    signature_cache: dict[str, tuple[tuple[float, ...], str, int]] = {}

    def signature(task: TaskSpec):
        if task.id not in signature_cache:
            store = Store()
            source = parse(store, task.source)
            signature_cache[task.id] = structural_signature(store, source)
        return signature_cache[task.id]

    x_train: list[list[float]] = []
    y_train: list[int] = []
    train_low_unsolved: dict[str, dict] = {}
    for mode in (False, True):
        key = "with_macros" if mode else "primitives"
        high_map = {r["task_id"]: r for r in train_high[mode]}
        failed = [row for row in train_low[mode] if not row["solved"]]
        positives = sum(1 for row in failed if high_map[row["task_id"]]["solved"])
        train_low_unsolved[key] = {
            "low_unsolved": len(failed),
            "high_solved_given_low_failure": positives,
            "positive_rate": round(positives / max(1, len(failed)), 4),
        }
        for row in failed:
            task = task_by_id[row["task_id"]]
            sig, root_op, nvars = signature(task)
            x_train.append(stop_features(sig, root_op, nvars, row, mode, low[0], low[1]))
            y_train.append(int(bool(high_map[row["task_id"]]["solved"])))
    weights = fit_logistic(x_train, y_train)

    gate_eval: dict = {}
    for mode in (False, True):
        key = "with_macros" if mode else "primitives"
        by_budget = rows_by_mode[key]
        low_rows = {r["task_id"]: r for r in by_budget[low]}
        high_rows = {r["task_id"]: r for r in by_budget[high]}
        strategies = {
            "fixed_low": {"solved": 0, "cost": 0.0},
            "verification_guided": {"solved": 0, "cost": 0.0},
            "learned_stop": {"solved": 0, "cost": 0.0},
        }
        gate_tp = gate_fp = gate_tn = gate_fn = 0
        ids = sorted(low_rows)
        for task_id in ids:
            task = task_by_id[task_id]
            lr, hr = low_rows[task_id], high_rows[task_id]
            sig, root_op, nvars = signature(task)
            prob = predict_logistic(
                weights, stop_features(sig, root_op, nvars, lr, mode, low[0], low[1])
            )
            gate = prob >= 0.5
            actually_high_solvable = bool(hr["solved"])
            if lr["solved"]:
                for stat in strategies.values():
                    stat["solved"] += 1
                    stat["cost"] += lr["verifications"]
                continue
            if actually_high_solvable:
                gate_fn += 0 if gate else 1
                gate_tp += 1 if gate else 0
            else:
                gate_fp += 1 if gate else 0
                gate_tn += 0 if gate else 1
            # fixed_low: abstain, cost already paid at low budget
            for name in ("fixed_low", "verification_guided", "learned_stop"):
                strategies[name]["cost"] += lr["verifications"]
            # verification-guided continues whenever low budget failed; accepts if verified.
            strategies["verification_guided"]["cost"] += hr["verifications"]
            if hr["solved"]:
                strategies["verification_guided"]["solved"] += 1
            if gate:
                strategies["learned_stop"]["cost"] += hr["verifications"]
                if hr["solved"]:
                    strategies["learned_stop"]["solved"] += 1
        n = len(ids)
        gate_eval[key] = {}
        for name, stat in strategies.items():
            gate_eval[key][name] = {
                "n": n,
                "accepted": stat["solved"],
                "coverage": round(stat["solved"] / max(1, n), 4),
                "abstain": n - stat["solved"],
                "mean_verifications_all": round(stat["cost"] / max(1, n), 3),
            }
        gate_eval[key]["gate_confusion_low_unsolved"] = {
            "tp": gate_tp,
            "fp": gate_fp,
            "tn": gate_tn,
            "fn": gate_fn,
            "threshold": 0.5,
        }
    return {
        "ladder": ladder,
        "ladder_analysis": ladder_analysis(rows_by_mode),
        "stop_gate": {
            "weights": weights,
            "feature_dim": len(weights) - 1,
            "train_examples": len(x_train),
            "train_positive_rate": round(sum(y_train) / max(1, len(y_train)), 4),
            "train_low_unsolved": train_low_unsolved,
            "eval": gate_eval,
        },
    }


def _rejected(check, expected_status: str) -> bool:
    """Only a mathematical mismatch counts as rejection, never a replay error."""
    if check.ok:
        return False
    if (
        check.status != expected_status
        or not check.step_reports
        or check.step_reports[-1]["status"] not in {"refuted", "invalid"}
    ):
        raise RuntimeError(f"inconclusive corruption check: {check.status} {check.detail}")
    return True


def adversarial_block(
    cfg: dict,
    tasks: list[TaskSpec],
    macros: tuple[Macro, ...],
    budget: Budget,
    guard: ResourceGuard,
    outdir: Path,
    meta_base: dict,
    force: bool,
) -> dict:
    path = checkpoint_dir(outdir) / "adversarial.json"
    meta = {**meta_base, "block": "adversarial", "macro_names": [m.name for m in macros]}

    def compute():
        splits = tasks_by_split(tasks)
        test_tasks = splits["test"]
        engine = Engine(macros=macros, use_macros=True, budget=budget)
        proof_cases = 0
        corrupted_step_cases = 0
        corrupted_step_rejected = 0
        corrupted_step_false_accepts = []
        conclusion_cases = 0
        conclusion_rejected = 0
        recovery_cases = 0
        recovered = 0
        recovery_details = []
        for task in test_tasks:
            guard.check()
            result = engine.solve(task, method="best_first_h")
            if not result.solved:
                continue
            proof_cases += 1
            steps = list(result.proof_steps)
            indices = sorted({0, len(steps) - 1}) if steps else []
            for index in indices:
                step = steps[index]
                corrupted = list(steps)
                corrupted[index] = replace(step, after="987654321")
                check = verify_trace(
                    task.source,
                    task.target,
                    corrupted,
                    task.assumptions,
                    variable=task.variable,
                    substitutions=task.substitutions,
                )
                corrupted_step_cases += 1
                if _rejected(check, "step_invalid"):
                    corrupted_step_rejected += 1
                else:
                    corrupted_step_false_accepts.append(
                        {"task_id": task.id, "step": index, "status": check.status}
                    )
            fake_conclusion = verify_trace(
                task.source,
                "987654321",
                steps,
                task.assumptions,
                variable=task.variable,
                substitutions=task.substitutions,
            )
            conclusion_cases += 1
            if _rejected(fake_conclusion, "conclusion_invalid"):
                conclusion_rejected += 1
            good_plan = tuple(step.rule for step in steps)
            bad_plan = (
                ("factor_common", "differentiate")
                if task.variable
                else ("differentiate", "factor_common")
            )
            r2 = engine.solve(
                task,
                method="best_first_h",
                use_macros=False,
                plans=[bad_plan, good_plan],
            )
            recovery_cases += 1
            ok = bool(r2.solved and r2.solved_by_plan and r2.plans_tried >= 2)
            if ok:
                recovered += 1
            recovery_details.append(
                {
                    "task_id": task.id,
                    "recovered": ok,
                    "solved": r2.solved,
                    "plans_tried": r2.plans_tried,
                    "solved_by_plan": r2.solved_by_plan,
                    "reason": r2.reason,
                }
            )

        # Static domain / degenerate / insufficient-case diagnostics.
        s = Store()
        x = s.var("x")
        static = []

        def add_case(name, expected, got, passed):
            static.append(
                {"name": name, "expected": expected, "got": got, "passed": bool(passed)}
            )

        rep = equivalence(s, s.div(x, x), s.num(1), Assumptions())
        add_case(
            "insufficient_domain_x_over_x",
            "conditional",
            rep.status,
            rep.status == "conditional" and bool(rep.obligations),
        )
        rep = equivalence(s, s.sqrt(s.pow(x, 2)), x, Assumptions())
        add_case(
            "domain_trap_sqrt_x2_no_assumption", "refuted", rep.status, rep.status == "refuted"
        )
        rep = equivalence(s, s.sqrt(s.pow(x, 2)), x, Assumptions(positive=frozenset({"x"})))
        add_case("domain_sqrt_x2_positive", "valid", rep.status, rep.status == "valid")
        sm = Store()
        lhs = parse(sm, "m*v*(-(k*x)/m)")
        rhs = parse(sm, "-(k*x)*v")
        rep = equivalence(sm, lhs, rhs, Assumptions())
        add_case(
            "degenerate_mass_cancel_no_guard",
            "conditional",
            rep.status,
            rep.status == "conditional",
        )
        rep = equivalence(sm, lhs, rhs, Assumptions(excluded=frozenset({"m"})))
        add_case(
            "degenerate_mass_cancel_with_guard", "valid", rep.status, rep.status == "valid"
        )
        src = "w*z*u + p*q*z"
        step = ProofStep(
            rule="substitute",
            before=src,
            after="w*z*(-(p*q)/w) + p*q*z",
            guards=("w",),
            target="u",
            replacement="-(p*q)/w",
        )
        check = verify_trace(
            src, "0", [step], Assumptions(), substitutions=(("u", "-(p*q)/w"),)
        )
        got = {
            "ok": check.ok,
            "total": check.total,
            "residual_guards": list(check.residual_guards),
            "status": check.status,
        }
        add_case(
            "insufficient_guard_residual_derivation",
            {"ok": True, "total": False, "residual_nonempty": True},
            got,
            bool(check.ok and not check.total and check.residual_guards),
        )
        return {
            "proof_cases": proof_cases,
            "corrupted_step": {
                "cases": corrupted_step_cases,
                "rejected": corrupted_step_rejected,
                "false_accepts": corrupted_step_false_accepts,
            },
            "fake_conclusion": {
                "cases": conclusion_cases,
                "rejected": conclusion_rejected,
            },
            "error_correction_recovery": {
                "cases": recovery_cases,
                "recovered_after_instance_rejected": recovered,
                "details": recovery_details,
            },
            "static_diagnostics": static,
            "static_passed": sum(1 for c in static if c["passed"]),
            "static_total": len(static),
        }

    payload, loaded = compute_or_load(path, meta, compute, force=force)
    print(f"  [adversarial] {'checkpoint' if loaded else 'computed'}", flush=True)
    return payload


def identifiability_block(
    cfg: dict,
    tasks: list[TaskSpec],
    macros: tuple[Macro, ...],
    budget: Budget,
    guard: ResourceGuard,
    outdir: Path,
    meta_base: dict,
    force: bool,
) -> dict:
    """Signed-coefficient / identifiability checks, reported separately from transfer."""
    path = checkpoint_dir(outdir) / "identifiability.json"
    meta = {
        **meta_base,
        "block": "identifiability",
        "macro_names": [m.name for m in macros],
    }

    def compute():
        static: list[dict] = []

        def add_case(
            name: str, lhs: str, rhs: str, assumptions: Assumptions, expected: str
        ) -> None:
            s = Store()
            left = parse(s, lhs)
            right = parse(s, rhs)
            report = equivalence(s, left, right, assumptions)
            static.append(
                {
                    "name": name,
                    "lhs": lhs,
                    "rhs": rhs,
                    "expected": expected,
                    "got": report.status,
                    "method": report.method,
                    "passed": report.status == expected,
                }
            )

        A = Assumptions()
        add_case("sign_flip_refuted", "k*x**2", "-(k*x**2)", A, "refuted")
        add_case("equivalent_prefactor_valid", "(c/2)*(2*k)*x", "c*k*x", A, "valid")
        add_case("coefficient_doubling_refuted", "c*k*x", "2*c*k*x", A, "refuted")
        add_case("degenerate_mass_no_guard", "m*v*(-(k*x)/m)", "-(k*x)*v", A, "conditional")
        add_case(
            "degenerate_mass_with_guard",
            "m*v*(-(k*x)/m)",
            "-(k*x)*v",
            Assumptions(excluded=frozenset({"m"})),
            "valid",
        )
        add_case("massless_limit_refuted", "k*x/m", "0", A, "refuted")
        add_case("negative_prefactor_refuted", "k*x**2/2", "k*x**2", A, "refuted")

        # Signed-coefficient sensitivity on exact physics targets.  For every
        # solved physics task with a nonzero target, both the negated target
        # and a doubled target must be refuted as identities, and a proof whose
        # conclusion is replaced by the negated target must be rejected.
        splits = tasks_by_split(tasks)
        physics = splits["physics"]
        engine = Engine(macros=macros, use_macros=True, budget=budget)
        details: list[dict] = []
        solved = nonzero = neg_refuted = scaled_refuted = proof_rejected = 0
        failures: list[dict] = []
        for task in physics:
            guard.check()
            result = engine.solve(task, method="best_first_h")
            if not result.solved:
                details.append({"task_id": task.id, "solved": False, "reason": result.reason})
                continue
            solved += 1
            s = Store()
            target = parse(s, task.target)
            if equivalence(s, target, s.num(0), task.assumptions).status == "valid":
                details.append({"task_id": task.id, "solved": True, "zero_target": True})
                continue
            nonzero += 1
            neg_text = f"-({task.target})"
            scaled_text = f"2*({task.target})"
            neg = parse(s, neg_text)
            scaled = parse(s, scaled_text)
            neg_report = equivalence(s, target, neg, task.assumptions)
            scaled_report = equivalence(s, target, scaled, task.assumptions)
            if neg_report.status == "refuted":
                neg_refuted += 1
            else:
                failures.append(
                    {"task_id": task.id, "kind": "negated_target", "status": neg_report.status}
                )
            if scaled_report.status == "refuted":
                scaled_refuted += 1
            else:
                failures.append(
                    {
                        "task_id": task.id,
                        "kind": "scaled_target",
                        "status": scaled_report.status,
                    }
                )
            bad = verify_trace(
                task.source,
                neg_text,
                list(result.proof_steps),
                task.assumptions,
                variable=task.variable,
                substitutions=task.substitutions,
            )
            rejected = _rejected(bad, "conclusion_invalid")
            if rejected:
                proof_rejected += 1
            else:
                failures.append(
                    {"task_id": task.id, "kind": "negated_proof", "status": bad.status}
                )
            details.append(
                {
                    "task_id": task.id,
                    "shape": task.shape,
                    "solved": True,
                    "target": task.target,
                    "negated_target_status": neg_report.status,
                    "scaled_target_status": scaled_report.status,
                    "negated_proof_rejected": rejected,
                }
            )
        return {
            "note": (
                "Signed-coefficient and identifiability checks are reported separately "
                "from transfer; they verify sign/scale sensitivity and guard obligations, "
                "not full physical-law discovery."
            ),
            "static_diagnostics": static,
            "static_passed": sum(1 for c in static if c["passed"]),
            "static_total": len(static),
            "physics_signed_targets": {
                "n_physics": len(physics),
                "solved": solved,
                "nonzero_targets": nonzero,
                "negated_target_refuted": neg_refuted,
                "scaled_target_refuted": scaled_refuted,
                "negated_proof_rejected": proof_rejected,
                "failures": failures,
                "details": details,
            },
        }

    payload, loaded = compute_or_load(path, meta, compute, force=force)
    print(f"  [identifiability] {'checkpoint' if loaded else 'computed'}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# main pipeline


def environment_info() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "sympy": sp.__version__,
        "threads_env": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        "torch_num_threads": torch.get_num_threads(),
    }


def summarize_eval_conditions(conditions: dict[str, list[dict]]) -> dict:
    return {name: summarize(rows) for name, rows in conditions.items()}


def paired_eval_summary(conditions: dict[str, list[dict]]) -> dict:
    out = {}
    for method in BASE_METHODS:
        off = conditions.get(method)
        on = conditions.get(method + "+macros")
        if off is None or on is None:
            continue
        out[f"{method}+macros_vs_{method}"] = {
            metric: paired_stats(on, off, metric)
            for metric in ("solved", "verifications", "states_expanded", "elapsed_s")
        }
    shuffled_off = conditions.get("best_first_h")
    shuffled_on = conditions.get("best_first_h+shuffled_macros")
    if shuffled_off is not None and shuffled_on is not None:
        out["best_first_h+shuffled_macros_vs_best_first_h"] = {
            metric: paired_stats(shuffled_on, shuffled_off, metric)
            for metric in ("solved", "verifications", "states_expanded")
        }
    macros_on = conditions.get("best_first_h+macros")
    if macros_on is not None and shuffled_on is not None:
        out["best_first_h+macros_vs_best_first_h+shuffled_macros"] = {
            metric: paired_stats(macros_on, shuffled_on, metric)
            for metric in ("solved", "verifications", "states_expanded")
        }
    return out


def run_pipeline(
    cfg: dict,
    tasks: list[TaskSpec],
    outdir: Path,
    tasks_sha: str,
    guard: ResourceGuard,
    *,
    force: bool = False,
    stage_name: str = "confirm",
    frozen_meta: dict | None = None,
) -> dict:
    if not 1 <= cfg["threads"] <= 2:
        raise ValueError("require one or two CPU threads")
    if (outdir / "results.json").exists() or (outdir / "task_results.csv").exists():
        raise FileExistsError("select a fresh output directory")
    guard.check()
    torch.set_num_threads(int(cfg["threads"]))
    cfg_hash = config_hash(cfg)
    meta_base = {
        "config_hash": cfg_hash,
        "source_sha256": source_hash(),
        "runtime": environment_info(),
        "tasks_sha": tasks_sha,
        "protocol": cfg["protocol"],
    }
    splits = tasks_by_split(tasks)
    budget = budget_from(cfg)

    t_start = time.perf_counter()
    cpu_start = time.process_time()

    print("[1/10] teacher rollouts on train split", flush=True)
    train_rows, train_records = rollout(
        splits["train"],
        budget,
        guard,
        method=cfg["teacher_method"],
        use_macros=False,
    )
    teacher_summary = summarize(train_rows)
    print(f"  teacher: {teacher_summary['solved']}/{teacher_summary['n']} solved", flush=True)

    print("[2/10] macro mining from verified train traces", flush=True)
    mining = cfg["macro_mining"]
    all_candidates = mine_macros(
        [r.trace for r in train_records],
        min_length=int(mining["min_length"]),
        max_length=int(mining["max_length"]),
        min_groups=int(mining["min_groups"]),
        min_tasks=int(mining["min_tasks"]),
        max_macros=int(mining["max_macros"]),
        max_occurrences_per_candidate=int(mining["max_occurrences"]),
    )
    validated = [m for m in all_candidates if m.validation_ok]
    print(
        f"  candidates={len(all_candidates)} validated={len(validated)}: "
        f"{[m.name for m in validated]}",
        flush=True,
    )

    print("[3/10] dev retention gate for macros", flush=True)
    kept, retention_trace, dev_after_rows = retain_macros(
        validated, splits["dev"], budget, guard, beam_width=int(cfg["beam_width"])
    )
    kept = tuple(kept)
    shuffled_kept = shuffled_macros(kept)
    print(f"  retained={[m.name for m in kept]}", flush=True)

    print("[4/10] compact learned selector training on verified train traces", flush=True)
    _dev_policy_rows, dev_policy_records = rollout(
        splits["dev"], budget, guard, method="best_first_h", use_macros=False
    )
    policy, policy_info = policy_block(cfg, train_records, dev_policy_records, outdir)
    print(
        f"  policy params={policy_info['parameter_count']} "
        f"dev_rank_acc={policy_info['best_dev_rank_acc']}",
        flush=True,
    )

    meta_base["policy_sha256"] = payload_hash(
        {k: v.tolist() for k, v in policy.model.state_dict().items()}
    )
    guard.check()
    print("[5/10] MIR vs alternative representation baseline benchmark", flush=True)
    mir_path = checkpoint_dir(outdir) / "mir_benchmark.json"
    mir_result, mir_loaded = compute_or_load(
        mir_path, {**meta_base, "block": "mir_benchmark"}, mir_benchmark, force=force
    )
    print(
        f"  MIR corpus {mir_result['mir']['matches']}/{mir_result['n_cases']} "
        f"({'checkpoint' if mir_loaded else 'computed'})",
        flush=True,
    )

    print("[6/10] locked split evaluation (test / physics)", flush=True)
    eval_conditions: dict[str, dict[str, list[dict]]] = {"test": {}, "physics": {}}
    for split_name in ("test", "physics"):
        eval_tasks = splits[split_name]
        for method in BASE_METHODS:
            for use_macros in (False, True):
                condition = method + ("+macros" if use_macros else "")
                rows = eval_condition(
                    cfg,
                    eval_tasks,
                    split_name,
                    condition,
                    budget,
                    guard,
                    outdir,
                    meta_base,
                    macros=kept,
                    policy=None,
                    force=force,
                )
                eval_conditions[split_name][condition] = rows
        rows = eval_condition(
            cfg,
            eval_tasks,
            split_name,
            "dfs_learned",
            budget,
            guard,
            outdir,
            meta_base,
            macros=(),
            policy=policy,
            force=force,
        )
        eval_conditions[split_name]["dfs_learned"] = rows
        rows = eval_condition(
            cfg,
            eval_tasks,
            split_name,
            "best_first_h+shuffled_macros",
            budget,
            guard,
            outdir,
            meta_base,
            macros=(),
            policy=None,
            force=force,
            shuffled=shuffled_kept,
        )
        eval_conditions[split_name]["best_first_h+shuffled_macros"] = rows

    print("[7/10] explicit structural memory experiment", flush=True)
    memory_result = memory_block(
        cfg, tasks, train_records, budget, guard, outdir, meta_base, force
    )

    print("[8/10] budget ladder, adaptive termination and learned STOP gate", flush=True)
    ladder_result = ladder_block(cfg, tasks, kept, guard, outdir, meta_base, force)

    print("[9/10] adversarial / domain / error-correction diagnostics", flush=True)
    adversarial_result = adversarial_block(
        cfg, tasks, kept, budget, guard, outdir, meta_base, force
    )

    print("[10/10] signed-coefficient / identifiability checks", flush=True)
    identifiability_result = identifiability_block(
        cfg, tasks, kept, budget, guard, outdir, meta_base, force
    )

    overlap = training_overlap(splits)
    sensitivity = {}
    for split, conditions in eval_conditions.items():
        expected = {t.id for t in splits[split]}
        excluded = set(overlap["template"][split])
        for rows in conditions.values():
            if len(rows) != len(expected) or {r["task_id"] for r in rows} != expected:
                raise ValueError("incomplete or duplicated evaluation panel")
        if excluded:
            sensitivity[split] = summarize_eval_conditions(
                {
                    name: [r for r in rows if r["task_id"] not in excluded]
                    for name, rows in conditions.items()
                }
            )
    eval_summary = {
        split: summarize_eval_conditions(conds) for split, conds in eval_conditions.items()
    }
    paired = {split: paired_eval_summary(conds) for split, conds in eval_conditions.items()}
    # Also compare best_first_h+macros against the learned selector and best primitives.
    for split, conds in eval_conditions.items():
        if "dfs_learned" in conds and "best_first_h" in conds:
            paired[split]["dfs_learned_vs_best_first_h_primitives"] = {
                metric: paired_stats(conds["dfs_learned"], conds["best_first_h"], metric)
                for metric in ("solved", "verifications", "states_expanded")
            }
        if "best_first_h+macros" in conds:
            for other in ("dfs_catalog+macros", "dfs_size+macros", "beam_h+macros"):
                if other in conds:
                    paired[split][f"best_first_h+macros_vs_{other}"] = {
                        metric: paired_stats(conds["best_first_h+macros"], conds[other], metric)
                        for metric in ("solved", "verifications", "states_expanded")
                    }

    guard.check()
    summary = {
        "meta": {
            **meta_base,
            "stage": stage_name,
            "frozen": frozen_meta,
            "counts": dict(sorted(Counter(split_key(t) for t in tasks).items())),
            "n_tasks": len(tasks),
            "budget": budget.to_dict(),
            "teacher_method": cfg["teacher_method"],
            "verifications": "uncached search primitive calls including plans, final replay counted separately",
            "random_valid_seed": "first 8 SHA-256 bytes of UTF-8 task id, big endian, reset at each expansion",
            "bootstrap": {"seed": 0, "unit": "task", "resamples": 2000},
            "retention": "historical best objective then lexicographically last name",
        },
        "environment": environment_info(),
        "teacher": teacher_summary,
        "macro_mining": {
            "candidates": [_macro_dict(m) for m in all_candidates],
            "validated": [m.name for m in validated],
            "retained": [_macro_dict(m) for m in kept],
            "shuffled_control": [_macro_dict(m) for m in shuffled_kept],
            "retention_trace": retention_trace,
            "dev_after": summarize(dev_after_rows),
        },
        "policy": policy_info,
        "mir": mir_result,
        "eval": {
            "training_overlap": overlap,
            "exploratory_without_training_templates": sensitivity,
            "summaries": eval_summary,
            "paired": paired,
        },
        "memory": memory_result,
        "ladder": ladder_result,
        "adversarial": adversarial_result,
        "identifiability": identifiability_result,
        "resource": {
            **guard.to_dict(),
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "worker_cpu_s": round(time.process_time() - cpu_start, 2),
            "forced_recomputation": force,
        },
    }
    outdir.mkdir(parents=True, exist_ok=True)
    # Flat task-level CSV for the primary condition sweep.
    csv_path = outdir / "task_results.csv"
    fields = [
        "split",
        "condition",
        "task_id",
        "group",
        "solved",
        "conditional_only",
        "reason",
        "states_expanded",
        "verifications",
        "goal_checks",
        "replay_calls",
        "replay_steps",
        "cpu_s",
        "prim_steps",
        "depth",
        "macro_applications",
        "plans_tried",
        "plan_steps",
        "solved_by_plan",
        "elapsed_s",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for split_name, conds in eval_conditions.items():
            for condition, rows in conds.items():
                for row in rows:
                    writer.writerow(
                        {
                            "split": split_name,
                            "condition": condition,
                            **{
                                key: row.get(key, "")
                                for key in fields
                                if key not in ("split", "condition")
                            },
                        }
                    )
    with (outdir / "results.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1, ensure_ascii=False, allow_nan=False)
    print(f"wrote {outdir / 'results.json'}", flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "pilot", "confirm"), required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--frozen", default=str(RESULTS / "frozen_tasks_confirm.json"))
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    guard = ResourceGuard(
        limit_mib=float(cfg.get("memory_limit_mib", 2560)),
        abort_mib=float(cfg.get("memory_abort_mib", 2400)),
    )
    if args.stage == "prepare":
        frozen_path = Path(args.frozen)
        info = prepare_frozen(cfg, frozen_path)
        print(json.dumps(info, indent=1))
        return 0
    if args.stage == "pilot":
        tasks = generate_pilot(int(cfg.get("pilot_seed", 123)))
        outdir = Path(args.outdir) if args.outdir else ROOT / "runs" / "opencode" / "pilot"
        tasks_sha = hashlib.sha256(
            json.dumps([t.to_dict() for t in tasks], sort_keys=True).encode("utf-8")
        ).hexdigest()
        print(f"pilot tasks={len(tasks)} outdir={outdir}", flush=True)
        run_pipeline(
            cfg,
            tasks,
            outdir,
            tasks_sha,
            guard,
            force=args.force,
            stage_name="pilot",
        )
        return 0
    frozen_path = Path(args.frozen)
    if not frozen_path.exists():
        print(
            f"frozen tasks missing: {frozen_path}; run --stage prepare first",
            file=sys.stderr,
        )
        return 2
    # Bind to the Windows archive across native newline conventions.
    normalized = hashlib.sha256(frozen_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if (
        normalized != "217ed6aa3be4bf191e70bae6dd9af1403715bc31585ec8d2cc7787e915addc44"
        or config_hash(cfg) != "a1aa412ad8858a1e"
    ):
        raise ValueError("frozen confirm dataset/config commitment mismatch")
    tasks, frozen_meta = load_tasks(frozen_path)
    outdir = Path(args.outdir) if args.outdir else ROOT / "runs" / "opencode" / "confirm"
    tasks_sha = file_sha256(frozen_path)
    print(f"confirm tasks={len(tasks)} outdir={outdir}", flush=True)
    run_pipeline(
        cfg,
        tasks,
        outdir,
        tasks_sha,
        guard,
        force=args.force,
        stage_name="confirm",
        frozen_meta=frozen_meta,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
