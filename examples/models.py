"""Fit each architecture on a small controlled physical task."""

import argparse
import json
import time

import torch

from blackstar import architectures as a
from blackstar.oscillator import energy, trajectories

MODELS = (
    a.FieldPINN,
    a.StateVAE,
    a.LatentFlow,
    a.BayesianLinear,
    a.MessageGraph,
    a.Fourier2D,
    a.StableSequence,
    a.Mixture,
    a.Fusion,
    a.SymbolicNet,
    a.GuidedDecoder,
    a.SymplecticStep,
)


def objective(model, z):
    """Returns loss and physical prediction error on unit-mass synthetic samples."""
    x, y = z[:, :-1], z[:, 1:]
    initial = z[:, 0]
    penalty = 0.0
    if isinstance(model, a.FieldPINN):
        t = initial[:, :1]

        def equation(t, f, d):
            return d(d(f, t, 0), t, 0) + f

        t0 = torch.zeros_like(t, requires_grad=True)
        v = model(t0)
        loss = (
            model.residual(t, equation).square().mean()
            + (v - 1).square().mean()
            + a.partial(v, t0, 0).square().mean()
        )
        return loss, (model(t) - t.cos()).square().mean()
    if isinstance(model, a.StateVAE):
        pred, kl = model(initial)
        penalty = 0.001 * kl.mean()
        y = initial
    elif isinstance(model, a.LatentFlow):
        pred = model(initial, 0.1, z.size(1) - 1)
        y = z
    elif isinstance(model, a.BayesianLinear):
        pred, kl = model(x)
        penalty = 1e-4 * kl
    elif isinstance(model, a.MessageGraph):
        # Spring network with unit spring constants.
        pos = z[:, :4]
        adj = (1 - torch.eye(4)).expand(len(z), 4, 4)
        pred = model(pos, adj)
        y = pos.sum(1, keepdim=True) - 4 * pos
    elif isinstance(model, a.Fourier2D):
        grid = torch.arange(12) * torch.pi / 6
        u = initial[:, 0, None, None] * grid.sin()[:, None] * grid.cos()
        pred = model(u[..., None])
        y = u[..., None] * torch.exp(torch.tensor(-0.2))
    elif isinstance(model, a.Fusion):
        # Read two scalar sensors tagged by their coordinate index.
        index = torch.arange(2).expand(len(z), 2)
        pred = model(
            torch.full_like(initial[:, None, :1], 0.1), torch.stack((index, initial), -1)
        )
        y = y[:, :1]
    elif isinstance(model, a.SymbolicNet):
        pred = model(initial)
        penalty = 0.0001 * model.coefficients().abs().sum()
        y = energy(initial)[:, None]
    elif isinstance(model, a.GuidedDecoder):
        pred, H = model(x)
        penalty = (H.squeeze(-1) - energy(y)).square().mean()
    elif isinstance(model, a.SymplecticStep):
        pred = model(x, 0.1)
    else:
        pred = model(x)
    if pred.shape != y.shape:
        raise ValueError("unexpected output dimensions")
    mse = (pred - y).square().mean()
    return mse + penalty, mse


def samples():
    return (
        trajectories(torch.rand(64) + 0.2, torch.rand(64) * 2 * torch.pi, 9, 0.1),
        trajectories(torch.linspace(0.3, 1.1, 32), torch.arange(32) * torch.pi / 16, 9, 0.1),
    )


def study(steps=100, seed=7):
    results = {}
    for cls in MODELS:
        torch.manual_seed(seed)
        train, test = samples()
        model = cls()
        opt = torch.optim.Adam(model.parameters(), lr=0.005)
        start = time.perf_counter()

        def score(model=model, test=test):
            model.eval()
            result = objective(model, test)[1].detach().sqrt().item()
            model.train()
            return result

        before = score()
        for _ in range(steps):
            loss, _ = objective(model, train)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        results[cls.__name__] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "before_rmse": before,
            "after_rmse": score(),
            "seconds": time.perf_counter() - start,
        }
        if cls == a.SymbolicNet:
            results[cls.__name__]["quadratic_form"] = model.coefficients().detach().tolist()
    return {"seed": seed, "steps": steps, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    torch.set_num_threads(1)
    print(json.dumps(study(parser.parse_args().steps), indent=2, allow_nan=False))
