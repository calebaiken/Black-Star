"""Paired seed summaries and paired cluster resampling conditional on fitted seeds."""

from collections import defaultdict

import numpy as np

from ..generalization.metrics import paired, stats
from .audit import DIAGNOSTICS, cluster
from .evaluate import FIXED, ROUTES, methods_and_seeds
from .holdout import PUBLIC
from .problems import FAMILIES


def _counts(keys, draws, rng):
    ids = {key: i for i, key in enumerate(dict.fromkeys(keys))}
    n = len(ids)
    sampled = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    return sampled[:, [ids[k] for k in keys]]


def weights(rows, draws, rng):
    """Keep equivalent targets together. Cross two random dimensions for ax+b=c."""
    if len({(r.split, r.family) for r in rows}) != 1:
        raise ValueError("resample one stratum and family at a time")
    groups = [cluster(r) for r in rows]
    counts = _counts(groups, draws, rng)
    if rows[0].family == "linear" and rows[0].split in ("parameter", "syntax", "rename"):
        targets = [r.problem.target for r in rows]
        if len(set(groups)) * len(set(targets)) != len(set(zip(groups, targets))) or len(
            set(zip(groups, targets))
        ) != len(rows):
            raise ValueError("expected the full coefficient-pair by root design")
        counts *= _counts(targets, draws, rng)
    return counts / counts.sum(axis=1, keepdims=True)


def outcomes(rows, scores):
    """Each column is a prompt. Use both-correct indicators for all paired views."""
    ids = {r.id: i for i, r in enumerate(rows)}
    values = np.asarray(scores, dtype=float).copy()
    if values.ndim != 2 or values.shape[1] != len(rows) or len(ids) != len(rows):
        raise ValueError("invalid outcome grid")
    for i, r in enumerate(rows):
        if r.split in DIAGNOSTICS:
            values[:, i] *= values[:, ids[r.anchor]]
    return values


def distributions(rows, by_method, cfg):
    """Average fits first. Reuse each draw across models, including modular controls."""
    opt = cfg["uncertainty"]
    rng = np.random.default_rng(opt["seed"])
    draws = opt["draws"]
    names = list(by_method)
    values = np.stack([outcomes(rows, by_method[k]).mean(axis=0) for k in names])
    result = defaultdict(dict)
    for split in (*PUBLIC, "blind", *DIAGNOSTICS):
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            if r.split == split:
                groups[r.family].append(i)
        combined = np.zeros((len(names), draws))
        denominators = np.zeros(len(names))
        for family, indices in groups.items():
            w = weights([rows[i] for i in indices], draws, rng)
            sub = values[:, indices]
            active = np.isfinite(sub).all(axis=1)
            if np.any(np.isfinite(sub).any(axis=1) != active):
                raise ValueError("missing predictions within a family")
            estimates = sub[active] @ w.T
            for name, vec in zip(np.array(names)[active].tolist(), estimates, strict=True):
                result[name][f"{split}/{family}"] = vec
            # The primary metric is family macro. Paired endpoints are prompt rates.
            scale = len(indices) if split in DIAGNOSTICS else 1
            combined[active] += scale * estimates
            denominators[active] += scale
        for name, sums, n in zip(names, combined, denominators, strict=True):
            if n:
                result[name][split] = sums / n
    return result


def contrasts(cfg):
    """Positive differences favor the first arm for accuracy, the second for forgetting."""
    for arch in cfg["architectures"]:
        for order in cfg["order"][1:]:
            yield f"{arch}_{order}", f"{arch}_shuffle"
        yield f"{arch}_replay", f"{arch}_strict"
    for method in cfg["small_controls"]:
        yield f"small_{method}", "small_shuffle"
    yield "small_trace_tokens", "small_answer_mask"
    yield "small_trace_updates", "small_trace_tokens"
    for order in cfg["order"]:
        yield f"nano_{order}", f"small_{order}"
        yield f"rotary_{order}", f"nano_{order}"
    for parser in ("parsed", "reader", "reader_varied"):
        yield f"{parser}_units", f"{parser}_mlp"
        for method in ("mlp", "units"):
            yield f"{parser}_{method}", f"{parser}_exact"
    for op in ("exact", "units", "mlp"):
        yield f"reader_varied_{op}", f"reader_{op}"
        yield f"reader_{op}", f"parsed_{op}"
        yield f"reader_varied_{op}", f"parsed_{op}"
    yield "product", "affine"


def endpoints(name, scores, lock):
    series = defaultdict(list)
    for seed, data in scores.items():
        for split, row in data.items():
            if split == "public":
                continue
            for key, r in (
                (split, row),
                *((f"{split}/{k}", v) for k, v in row["families"].items()),
            ):
                if split in DIAGNOSTICS:
                    value = r["paired"]["both_accuracy"]
                else:
                    value = r["family_macro"] if key == split else r["prompt_accuracy"]
                series[key].append(value)
        if name not in ROUTES and name != "symbolic":
            drops = lock["fits"][f"{name}-{seed}"]["forgetting"]
            for family in FAMILIES:
                for metric in ("accuracy_drop", "loss_increase"):
                    series[f"{metric}/{family}"].append(drops[family][metric])
    return series


def interval(draws):
    return np.quantile(draws, [0.025, 0.975]).tolist()


def estimate(rows, by_method, scores, lock, cfg):
    for name, seeds in methods_and_seeds(cfg).items():
        if list(scores[name]) != list(map(str, seeds)) or len(by_method[name]) != len(seeds):
            raise ValueError("incorrect seed matching")
    draws = distributions(rows, by_method, cfg)
    samples = {k: endpoints(k, v, lock) for k, v in scores.items()}
    estimates = {}
    for name, fields in samples.items():
        estimates[name] = {}
        for key, v in fields.items():
            summary = stats(v)
            if key in draws[name]:
                summary["group_interval"] = interval(draws[name][key])
            estimates[name][key] = summary
    differences = {}
    for a, b in contrasts(cfg):
        change = {}
        for key, left in samples[a].items():
            right = samples[b][key]
            # Compare to a fixed reference per fit, never count it as multiple fits.
            if b in FIXED:
                right = right * len(left)
            diff = paired(left, right)
            if key in draws[a]:
                diff["group_interval"] = interval(draws[a][key] - draws[b][key])
            change[key] = diff
        differences[f"{a} - {b}"] = change
    return {
        "seeds": cfg["seeds"],
        "fixed": list(FIXED),
        "uncertainty": cfg["uncertainty"],
        "estimates": estimates,
        "paired_differences": differences,
    }
