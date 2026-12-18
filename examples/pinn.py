"""Train on the differential equation alone and compare with cos(t) afterward."""

import math

import torch

from blackstar import OscillatorPINN


def solve():
    torch.manual_seed(7)
    model = OscillatorPINN().double()
    train = torch.linspace(0, math.pi, 64, dtype=torch.float64)[:, None]
    optimizer = torch.optim.LBFGS(
        model.parameters(), max_iter=300, line_search_fn="strong_wolfe", tolerance_change=1e-12
    )

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = model.residual(train).square().mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    model.eval()
    with torch.no_grad():
        test = (torch.arange(256, dtype=train.dtype)[:, None] + 0.5) * math.pi / 256
        print("Residual RMS:", model.residual(test).square().mean().sqrt().item())
        print("Max position error:", (model(test) - test.cos()).abs().max().item())
    return model


if __name__ == "__main__":
    torch.set_num_threads(1)
    solve()
