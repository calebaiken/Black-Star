"""Record causal codes before scoring. Compare true future codes only after prediction."""

import torch

from ..composition.physics_data import decode_array, encode_array
from .auxiliary import Predictive, distance, unit
from .diagnostics import covariance
from .training import backbone, lags


@torch.no_grad()
def encode(view, model, spec, current, condition):
    x = view(backbone(model))(*current)
    result = {"current": encode_array(x.cpu().double().numpy())}
    if isinstance(model, Predictive):
        forecast = model.predict(current, lags(spec, spec["horizons"]), condition)
        result["predicted"] = encode_array(forecast.cpu().double().numpy())
    return result


def profile(x, views=1):
    return {"raw": covariance(x, views), "normalized": covariance(unit(x), views)}


@torch.no_grad()
def evaluate(view, model, spec, raw, current, y0, future, y, *, views=1):
    """Aligned diagnostics even for the shuffled training control. C uses fixed targets."""
    x = decode_array(raw["current"])
    diagnostics = {"codes": profile(x, views)}
    if len(y0) != len(x):
        raise ValueError("align observation rows with code rows first")
    horizons = spec["horizons"]
    b, h = len(x), len(horizons)
    if isinstance(model, Predictive):
        fixed = model.config.mode == "observable"
        f = model.targets(future, y if fixed else None).double()
        z0 = model.targets(
            tuple(u[:, None] for u in current), y0[:, None] if fixed else None
        ).double()
        pred = decode_array(raw["predicted"])
        err = distance(pred, f)
        diagnostics["predictions"] = profile(pred.flatten(0, 1))
        diagnostics["target_type"] = "observation" if fixed else "latent"
    else:
        f = view(model)(*(t.flatten(0, 1) for t in future)).view(b, h, -1).double()
        z0 = x[:, None]
    diagnostics["targets"] = profile(f.flatten(0, 1))
    repeated = distance(z0.expand_as(f), f)
    metrics = {}
    for i, lag in enumerate(horizons):
        metrics[f"persistence_{lag}"] = repeated[:, i]
        if isinstance(model, Predictive):
            metrics[f"prediction_{lag}"] = err[:, i]
    return metrics, diagnostics
