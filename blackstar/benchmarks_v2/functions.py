"""Random periodic initial functions. Inputs and exact/reference trajectories are separate."""

from dataclasses import dataclass

import torch

from ..guidance.reference import tensor_hash
from .spectral import wavenumbers

VIEWS = ("test", "interior_parameter", "exterior_parameter", "new_modes", "noisy")


@dataclass(frozen=True)
class Functions:
    # [batch, cos/sin, mode], [batch, 1], [mode]
    coefficients: torch.Tensor
    diffusivity: torch.Tensor
    modes: torch.Tensor

    def fingerprint(self):
        return tensor_hash(self.coefficients, self.diffusivity, self.modes)


def draw(count, seed):
    generator = torch.Generator().manual_seed(seed)
    c = torch.randn(count, 2, 4, dtype=torch.double, generator=generator)
    rms = 0.16 + 0.2 * torch.rand(count, 1, 1, dtype=torch.double, generator=generator)
    c = c * rms / (c.square().sum((1, 2), keepdim=True) / 2).sqrt()
    nu = torch.tensor([0.12, 0.18, 0.24], dtype=torch.double)[
        torch.randint(3, (count, 1), generator=generator)
    ]
    return Functions(c, nu, torch.arange(1, 5, dtype=torch.double))


def partitions(cfg):
    rows = {
        s: draw(cfg[s], cfg["data_seed"] + i)
        for i, s in enumerate(("train", "validation", "calibration", "test"))
    }
    # Check uniqueness of the shared underlying coefficient vectors before constructing paired views.
    c = torch.cat([r.coefficients for r in rows.values()]).flatten(1)
    if len(c.unique(dim=0)) != len(c):
        raise ValueError("function overlap")
    test = rows["test"]
    for name, nu in (("interior_parameter", 0.15), ("exterior_parameter", 0.36)):
        rows[name] = Functions(
            test.coefficients, torch.full_like(test.diffusivity, nu), test.modes
        )
    rows["new_modes"] = Functions(test.coefficients, test.diffusivity, test.modes + 4)
    rows["noisy"] = test
    return rows


def basis(functions, n):
    x = 2 * torch.pi * torch.arange(n, dtype=torch.double) / n
    phase = functions.modes[:, None] * x
    return phase.cos(), phase.sin()


def sample(functions, n):
    cosine, sine = basis(functions, n)
    a, b = functions.coefficients.unbind(1)
    return a @ cosine + b @ sine


def reference(system, functions, n, time, resolution=512):
    """Direct Fourier sum for heat, Cole–Hopf potential propagation for Burgers."""
    if n < 2 or time < 0 or resolution % n:
        raise ValueError("positive nested grids and nonnegative time required")
    a, b = functions.coefficients.unbind(1)
    nu = functions.diffusivity
    if system == "heat":
        cos, sin = basis(functions, n)
        decay = (-time * nu * functions.modes.square()).exp()
        return (a * decay) @ cos + (b * decay) @ sin
    if system != "burgers":
        raise ValueError("unsupported equation")
    cos, sin = basis(functions, resolution)
    integral = (a / functions.modes) @ sin - (b / functions.modes) @ cos
    phi = torch.exp(-integral / (2 * nu))
    k = wavenumbers(resolution)
    fourier = torch.fft.fft(phi) * torch.exp(-time * nu * k.square())
    value = torch.fft.ifft(fourier).real
    slope = torch.fft.ifft(1j * k * fourier).real
    if not (value > 0).all():
        raise ArithmeticError("Cole-Hopf potential lost positivity")
    return (-2 * nu * slope / value)[:, :: resolution // n]


def data(cfg, system, split, functions, n):
    x = sample(functions, n)
    if split == "noisy":
        generator = torch.Generator().manual_seed(cfg["data_seed"] + n)
        x = x + cfg["noise_sd"] * torch.randn(x.shape, dtype=x.dtype, generator=generator)
    horizons = [1] if split in ("train", "validation") else cfg["horizons"]
    y = {}
    changes = {}
    for step in horizons:
        t = step * cfg["dt"]
        r = cfg["reference_grid"]
        y[step] = reference(system, functions, n, t, r)
        coarse = reference(system, functions, n, t, r // 2)
        changes[step] = (y[step] - coarse).abs().max().item()
        if changes[step] > 1e-8:
            raise ValueError("reference refinement exceeds tolerance")
    record = {
        "initial_sha256": tensor_hash(x, functions.diffusivity),
        "targets_sha256": tensor_hash(*y.values()),
        "max_refinement_change": max(changes.values()),
    }
    return x, functions.diffusivity, y, record
