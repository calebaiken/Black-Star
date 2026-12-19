"""Equal-family decoder rates and paired, conditional mathematical-group contrasts."""

from collections import Counter
from statistics import mean

import numpy as np

from ...generalization.metrics import stats
from ..analysis import interval, weights
from ..metrics import count, grade
from ..problems import FAMILIES
from .design import decoders

PRIMARY = {
    "order": ("parameter", "small_strict_flat", "small_shuffle_flat"),
    "extraction": ("fields", "digits", "varied"),
    "arithmetic": ("decrement", "crossed", "original"),
}


def decoder_scores(rows, answers):
    data = [(r, p, grade(r, p)) for r, p in zip(rows, answers, strict=True)]
    result = {}
    for split in ("parameter", "scalar_shift", "factorial"):
        block = [t for t in data if t[0].split == split]
        by_family = {
            f: count([t for t in block if t[0].family == f])
            for f in sorted({t[0].family for t in block})
        }
        result[split] = {
            **count(block),
            "families": by_family,
            "family_macro": mean(v["prompt_accuracy"] for v in by_family.values()),
            "exact_macro": mean(v["exact"] / v["n"] for v in by_family.values()),
        }
    return result, [g.ok for r, _, g in data if r.split == "parameter"]


def parameter_weights(rows, draws, rng):
    """Each family gets a third of the mass regardless of its prompt count."""
    if len(rows) != 167 or any(r.split != "parameter" for r in rows):
        raise ValueError("expected 167 parameter rows")
    point = np.zeros(len(rows))
    resampled = np.zeros((draws, len(rows)))
    for family in FAMILIES:
        ii = [i for i, r in enumerate(rows) if r.family == family]
        point[ii] = 1 / (len(ii) * len(FAMILIES))
        resampled[:, ii] = weights([rows[i] for i in ii], draws, rng) / len(FAMILIES)
    if not np.allclose(resampled.sum(1), 1):
        raise ValueError("unaccounted parameter mass")
    return point, resampled


def central_ids(cases, indices):
    keys = [(cases[i].key, cases[i].item.problem.params[1]) for i in indices]
    if (
        len(keys) != 48
        or len(set(keys)) != len(keys)
        or set(Counter(a for a, _ in keys).values()) != {3}
        or {n for _, n in keys} != {7, 8, 9}
    ):
        raise ValueError("incomplete suffix by degree block")
    return [i for _, i in sorted(zip(keys, indices, strict=True))]


def central_weights(draws, rng):
    """Columns are sorted by suffix then exponent. All three powers travel together."""
    counts = rng.multinomial(16, np.full(16, 1 / 16), size=draws)
    return np.full(48, 1 / 48), np.repeat(counts, 3, axis=1) / 48


def estimate(values, design, num_seeds):
    """Average fits within each prompt before every group resample."""
    point, resampled = design
    x = np.asarray(values, dtype=float)
    if x.shape != (num_seeds, len(point)) or not np.isin(x, (0, 1)).all():
        raise ValueError("unmatched or incomplete paired grid")
    return x @ point, resampled @ x.mean(0)


def summarize(pair):
    values, draws = pair
    # Exact ties of rational family averages can differ by one floating-point ulp.
    return {
        **stats(np.where(abs(values) < 1e-14, 0.0, values).tolist()),
        "group95": interval(np.where(abs(draws) < 1e-14, 0.0, draws)),
    }


def minus(left, right):
    return tuple(a - b for a, b in zip(left, right, strict=True))


def comparisons(cfg):
    for arch in cfg["followup"]["architectures"]:
        for a, b in [
            ("strict", "shuffle"),
            ("replay", "shuffle"),
            ("reverse", "shuffle"),
            ("replay", "strict"),
        ]:
            for rate in cfg["followup"]["profiles"]:
                yield arch, a, b, rate


def estimates(rows, indicators, cfg):
    """All effects use the same five seed positions and the same draws per stratum."""
    f = cfg["followup"]
    n = len(f["seeds"])
    resampling = f["bootstrap"]
    rng = np.random.default_rng(resampling["seed"])
    draws = resampling["draws"]
    primary = parameter_weights([r for r in rows if r.split == "parameter"], draws, rng)
    central = central_weights(draws, rng)
    raw = {}
    for k, series in indicators.items():
        design = primary if k == "parameter" else central
        raw[k] = {m: estimate(v, design, n) for m, v in series.items()}
    effects = {}
    for k, left, right in PRIMARY.values():
        effects[k] = {left + "-" + right: minus(raw[k][left], raw[k][right])}
    for a, b in [("varied", "canonical"), ("classes", "digits")]:
        effects["fields"][a + "-" + b] = minus(raw["fields"][a], raw["fields"][b])
    effects["decrement_wide"] = {
        "crossed-original": minus(
            raw["decrement_wide"]["crossed"], raw["decrement_wide"]["original"]
        )
    }
    effects["wide_minus_base"] = {
        k: minus(v, raw["decrement"][k]) for k, v in raw["decrement_wide"].items()
    }
    effects["wide_minus_base"]["crossed-original"] = minus(
        effects["decrement_wide"]["crossed-original"], effects["decrement"]["crossed-original"]
    )
    for arch, a, b, profile in comparisons(cfg):
        left, right = f"{arch}_{a}_{profile}", f"{arch}_{b}_{profile}"
        effects["parameter"][left + "-" + right] = minus(
            raw["parameter"][left], raw["parameter"][right]
        )
    effects["order_by_rate"] = {}
    for arch, a, b, profile in comparisons(cfg):
        if profile == "cosine":
            continue
        effects["order_by_rate"][f"{arch}_{a}-{b}_{profile}-cosine"] = minus(
            effects["parameter"][f"{arch}_{a}_{profile}-{arch}_{b}_{profile}"],
            effects["parameter"][f"{arch}_{a}_cosine-{arch}_{b}_cosine"],
        )
    return {
        "resampling": resampling,
        "seeds": f["seeds"],
        "estimates": {k: {m: summarize(v) for m, v in arm.items()} for k, arm in raw.items()},
        "differences": {
            k: {m: summarize(v) for m, v in arm.items()} for k, arm in effects.items()
        },
        "primary": {
            question: {
                "endpoint": k,
                "left": a,
                "right": b,
                **summarize(effects[k][a + "-" + b]),
            }
            for question, (k, a, b) in PRIMARY.items()
        },
    }


def curriculum(fits, scores, cfg):
    """Expose retention floors beside test and validation outcomes for all cells."""
    values = {}
    for name in decoders(cfg):
        seeds = {}
        for s in cfg["followup"]["seeds"]:
            key = f"{name}-{s}"
            item = scores[key]
            fit = fits[key]
            retention = fit["forgetting"]
            seeds[str(s)] = {
                **{
                    k: item[k]["family_macro"]
                    for k in ("parameter", "scalar_shift", "factorial")
                },
                "parameter_exact": item["parameter"]["exact_macro"],
                **{f: item["parameter"]["families"][f]["prompt_accuracy"] for f in FAMILIES},
                **{
                    f"{f}_{k}": retention[f][k]
                    for f in FAMILIES
                    for k in ("accuracy_drop", "loss_increase", "peak", "final")
                },
                **{f"{f}_rate_sum": fit["rate"]["family"][f] for f in FAMILIES},
            }
        values[name] = {
            k: stats([s[k] for s in seeds.values()]) for k in next(iter(seeds.values()))
        }
    changes = {}
    for arch, a, b, p in comparisons(cfg):
        left, right = f"{arch}_{a}_{p}", f"{arch}_{b}_{p}"
        changes[left + "-" + right] = {
            k: stats(
                [x - y for x, y in zip(v["values"], values[right][k]["values"], strict=True)]
            )
            for k, v in values[left].items()
        }
    return {"arms": values, "differences": changes}
