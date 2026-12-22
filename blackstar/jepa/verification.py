"""Post-decode evidence only, using existing observable metrics and SENTINEL v3."""

import torch

from ..geometry.measure import accuracy
from ..sentinel_v3.physical import balance
from ..sentinel_v3.types import Outcome


def balances(law, values, environment, *, exchanges=None, tolerance=1e-6):
    """Population indicators from individual sampled checks. Units follow the input."""
    if values.ndim not in (2, 3) or not len(values):
        raise ValueError("expected a batch of scalar or vector time series")
    if exchanges is not None and exchanges.shape != values[:, 1:].shape:
        raise ValueError("one exchange per sample interval required")
    reports = [
        balance(
            law,
            sequence,
            environment,
            None if exchanges is None else exchanges[i],
            tolerance=tolerance,
        )
        for i, sequence in enumerate(values)
    ]
    verified = torch.tensor(
        [r.outcome == Outcome.VERIFIED for r in reports], dtype=torch.float64
    )
    failed = torch.tensor(
        [r.outcome == Outcome.CONTRADICTED for r in reports], dtype=torch.float64
    )
    return {
        f"sentinel_{law}_verified": verified,
        f"sentinel_{law}_contradicted": failed,
        f"sentinel_{law}_unresolved": 1 - verified - failed,
    }


def prefixes(path, truth):
    return {
        f"through_{n}_nrmse": accuracy(path[:, : n + 1], truth[:, : n + 1])["state_nrmse"]
        for n in (8, 32, 96)
        if n < path.size(1)
    }
