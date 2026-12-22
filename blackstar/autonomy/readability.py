"""Read-only encoder and decoder diagnostics. None of these inverses supplies a forecast."""

import torch
from torch import nn

from ..geometry.phase import circular


def differential(net, x):
    """Value and local Jacobian for Black Star's two-tanh MLP, [B,out,in]."""
    if len(net) != 5 or not all(
        isinstance(n, typ)
        for n, typ in zip(net, (nn.Linear, nn.Tanh, nn.Linear, nn.Tanh, nn.Linear), strict=True)
    ):
        raise ValueError("expected smooth_mlp")
    a = net[1](net[0](x))
    b = net[3](net[2](a))
    da = (1 - a.square()).unsqueeze(-1) * net[0].weight
    db = (1 - b.square()).unsqueeze(-1) * (net[2].weight @ da)
    return net[4](b), net[4].weight @ db


@torch.no_grad()
def recover(encoder, codes, origin, steps=12):
    """Damped Gauss–Newton using the code only, with a common training-mean start."""
    if (
        origin.shape != (3,)
        or not 1 <= steps <= 24
        or codes.ndim != 2
        or not codes.isfinite().all()
    ):
        raise ValueError("expected finite codes and one fixed initial guess")
    x = origin.expand(len(codes), -1)
    eye = torch.eye(3, dtype=x.dtype)
    for _ in range(steps):
        y, j = differential(encoder, x)
        rhs = j.mT @ (codes - y).unsqueeze(-1)
        delta = torch.linalg.solve(j.mT @ j + 1e-8 * eye, rhs).squeeze(-1)
        x = x + delta / delta.norm(dim=-1, keepdim=True).clamp_min(1)
    return x, (encoder(x) - codes).norm(dim=-1)


@torch.no_grad()
def inspect(net, x, codes, origin):
    """Readout conditioning is local. A small residual alone need not recover the input."""
    recovered, residual = recover(net.encoder, codes, origin)
    decoded, jac = differential(net.decoder, codes)
    singular = torch.linalg.svdvals(jac[:, :2])
    _, derivative = differential(net.encoder, x)
    singular_e = torch.linalg.svdvals(derivative)
    result = {
        "decoder_gain": singular[:, 0],
        "decoder_min": singular[:, -1],
        "decoder_condition": singular[:, 0] / singular[:, -1].clamp_min(1e-12),
        "encoder_min": singular_e[:, -1],
        "inverse_residual": residual,
        "inverse_max_error": (recovered - x).abs().amax(1),
        "inverse_recovered": (recovered - x).abs().amax(1) < 1e-7,
    }
    for label, values in (("inverse", recovered), ("decoder", decoded)):
        _, _, error, valid = circular(values[:, :2], x[:, :2])
        result[label + "_phase_chord"] = torch.where(valid, error, 4.0)
    return result


def decomposition(prediction, reconstruction, target, end):
    """Normalized squared errors, including the signed inner product. Omit time zero."""
    if not (
        prediction.shape == reconstruction.shape == target.shape and 1 <= end < target.size(1)
    ):
        raise ValueError("unaligned error decomposition")
    window = slice(1, end + 1)
    a = (reconstruction - target)[:, window]
    b = (prediction - reconstruction)[:, window]
    scale = target[:, window].square().sum((1, 2))
    if (scale <= 1e-14).any():
        raise ValueError("unresolved normalization")
    total = (prediction[:, window] - target[:, window]).square().sum((1, 2)) / scale
    recon = a.square().sum((1, 2)) / scale
    propagation = b.square().sum((1, 2)) / scale
    cross = 2 * (a * b).sum((1, 2)) / scale
    closure = (total - recon - propagation - cross).abs()
    if (closure > 1e-10 * (1 + total + recon + propagation)).any():
        raise ArithmeticError("observable error decomposition failed")
    return {
        f"mse_{end}": total,
        f"reconstruction_{end}": recon,
        f"propagation_{end}": propagation,
        f"cross_{end}": cross,
        f"closure_{end}": closure,
    }
