"""Shared, paired analysis on independent seed and group axes."""

import csv
import io
import statistics
from collections import defaultdict

import numpy as np

from ..geometry.records import publish_bytes


def table(path, rows):
    rows = list(rows)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    publish_bytes(path, output.getvalue().encode())


def summarize(rows, keys):
    """Mean across complete paired runs. Keep the count and missingness of each metric."""
    records = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in keys)
        records[key].append(row)
    for key, group in sorted(records.items()):
        result = {**dict(zip(keys, key, strict=True)), "runs": len(group)}
        for name in sorted({n for r in group for n in r} - set(keys) - {"seed"}):
            values = [r[name] for r in group if r.get(name) is not None]
            if values and all(isinstance(v, (int, float)) for v in values):
                result[name] = statistics.fmean(values)
                if len(values) != len(group):
                    result[name + "_runs"] = len(values)
        yield result


def _weights(rng, n, draws):
    """Replicate counts for n sampled labels per draw."""
    if n < 1 or draws < 1:
        raise ValueError("empty resampling axis")
    return rng.multinomial(n, np.full(n, 1 / n), draws) / n


def paired(values, seeds, config, *, higher, strata=None):
    """Draw seeds once and use each drawn group for every selected seed.

    Input [seed,group] or [seed,a,n]. Resample the two operand axes separately.
    With strata, retain original stratum sizes and resample groups within strata.
    """
    x = np.asarray(values, dtype=np.float64)
    if (
        x.ndim not in (2, 3)
        or x.shape[0] != len(seeds)
        or len(set(seeds)) != len(seeds)
        or min(x.shape) < 1
        or not np.isfinite(x).all()
    ):
        raise ValueError("missing or invalid primary differences")
    n = len(seeds)
    by_seed = x.reshape(n, -1).mean(1)
    mean = float(by_seed.mean())
    out = {
        "seed_differences": dict(zip(map(str, seeds), by_seed.tolist(), strict=True)),
        "shape": list(x.shape),
        "mean": mean,
        "sd": float(by_seed.std(ddof=1)) if n > 1 else None,
        "interval": None,
        "direction": "higher" if higher else "lower",
        "supported": None,
    }
    if n == 1:
        return out
    rng = np.random.default_rng(config["seed"])
    draws = config["draws"]
    seed_weights = _weights(rng, n, draws)
    if x.ndim == 3:
        if strata is not None:
            raise ValueError("choose crossed or stratified sampling")
        a = _weights(rng, x.shape[1], draws)
        b = _weights(rng, x.shape[2], draws)
        sample = np.einsum("ds,da,dn,san->d", seed_weights, a, b, x, optimize=True)
    else:
        groups = defaultdict(list)
        if strata is None:
            strata = [0] * x.shape[1]
        if len(strata) != x.shape[1]:
            raise ValueError("missing strata")
        for i, name in enumerate(strata):
            groups[name].append(i)
        sample = np.zeros(draws)
        for ids in groups.values():
            weights = _weights(rng, len(ids), draws)
            sample += (weights * (seed_weights @ x[:, ids])).sum(1) * (len(ids) / x.shape[1])
    out["interval"] = np.quantile(sample, [0.025, 0.975]).tolist()
    out["supported"] = mean > 0 if higher else mean < 0
    return out
