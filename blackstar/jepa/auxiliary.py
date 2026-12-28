"""Optional joint-embedding predictive loss. No physical equations or time integrator."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

View = Callable[[nn.Module], nn.Module]
Inputs = tuple[Tensor, ...]
MODES = ("joint", "observable", "detached", "shuffled")


@dataclass(frozen=True)
class Auxiliary:
    weight: float = 0.0
    mode: str = "joint"
    decay: float | None = 0.99
    width: int = 16

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError("unknown auxiliary mode")
        if (
            type(self.weight) not in (int, float)
            or not math.isfinite(self.weight)
            or self.weight < 0
        ):
            raise ValueError("expected a finite nonnegative auxiliary weight")
        if self.decay is not None and (
            type(self.decay) not in (float, int) or not 0 <= self.decay < 1
        ):
            raise ValueError("EMA decay must be in [0,1) or None")
        if type(self.width) is not int or not 1 <= self.width <= 1024:
            raise ValueError("invalid predictor width")


def present(history: Tensor, at: int) -> Tensor:
    """Markov observation [B,D] at an observed index of [B,T,D]. No future pooling."""
    if history.ndim != 3 or type(at) is not int or not 0 <= at < history.size(1):
        raise ValueError("expected an in-bounds nonnegative time index")
    return history[:, at]


def unit(x: Tensor) -> Tensor:
    return F.normalize(x, dim=-1, eps=1e-8)


def distance(prediction: Tensor, target: Tensor) -> Tensor:
    """Squared chord per example and horizon. Both zero codes have zero loss."""
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.numel() == 0:
        raise ValueError("expected paired [batch,horizon,latent] codes")
    return (unit(prediction) - unit(target.detach())).square().sum(-1)


def _basis(dim: int, observed: int):
    # First columns of an orthonormal DCT-II basis. The constant column is nonzero everywhere.
    if not 1 <= observed < dim:
        raise ValueError("fixed observable code requires at least one spare dimension")
    i = torch.arange(dim, dtype=torch.float64)[:, None] + 0.5
    j = torch.arange(observed + 1, dtype=torch.float64)
    basis = (i * j * (math.pi / dim)).cos() * math.sqrt(2 / dim)
    basis[:, 0] /= math.sqrt(2)
    return basis


class Predictive(nn.Module):
    """Wrap an existing model while keeping its public forward exclusively observable.

    view(backbone) exposes a deterministic, sample-local encoder sharing backbone
    parameters. No stateful normalization, random masks or running statistics.
    Attach on CPU before moving the complete model to the requested device.
    """

    def __init__(
        self,
        backbone: nn.Module,
        view: View,
        config: Auxiliary,
        *,
        dim: int,
        context: int = 0,
        observed: int = 0,
        seed: int = 0,
    ):
        super().__init__()
        if any(type(n) is not int for n in (dim, context, observed, seed)) or not (
            1 <= dim <= 1024 and 0 <= context <= 1024 and observed >= 0 and config.weight > 0
        ):
            raise ValueError("invalid latent dimensions or inactive weight")
        self.backbone, self.view, self.config = backbone, view, config
        self.dim, self.context = dim, context
        encoder = self.encoder
        if (
            not set(encoder.parameters())
            or not set(encoder.parameters()) <= set(backbone.parameters())
            or list(encoder.buffers())
            or any(
                isinstance(m, (nn.modules.dropout._DropoutNd, nn.modules.batchnorm._BatchNorm))
                for m in encoder.modules()
            )
        ):
            raise ValueError("a shared deterministic encoder without buffers is required")
        param = next(encoder.parameters())
        if param.device.type != "cpu":
            raise ValueError("construct on CPU before device transfer")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.predictor = nn.Sequential(
                nn.Linear(dim + 1 + context, config.width),
                nn.Tanh(),
                nn.Linear(config.width, dim),
            ).to(param)
        self.target = None
        if config.mode == "observable":
            self.register_buffer("basis", _basis(dim, observed).to(param))
        elif config.decay is not None:
            self.target = copy.deepcopy(encoder).requires_grad_(False).eval()

    @property
    def encoder(self):
        # Use a view, never register the online weights a second time.
        return self.view(self.backbone)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.target is not None:
            self.target.eval()
        return self

    def forward(self, *args, **kwargs):
        return self.backbone(*args, **kwargs)

    @torch.no_grad()
    def update_target(self):
        """Call once after each optimizer update, before checkpointing."""
        if self.target is not None:
            for slow, fast in zip(
                self.target.parameters(), self.encoder.parameters(), strict=True
            ):
                slow.lerp_(fast, 1 - self.config.decay)

    def clip_gradients(self, limit: float) -> Tensor:
        """Independent clipping prevents a detached head changing the main optimizer."""
        norms = [
            nn.utils.clip_grad_norm_(block.parameters(), limit, error_if_nonfinite=True)
            for block in (self.backbone, self.predictor)
        ]
        return torch.linalg.vector_norm(torch.stack(norms))

    def predict(self, current: Inputs, lags: Tensor, context: Tensor | None = None) -> Tensor:
        """Predict [B,H,D] from current encoder inputs, known lags [H] and optional [B,C]."""
        z = self.encoder(*current)
        if z.ndim != 2 or not z.size(0) or z.shape[1] != self.dim:
            raise ValueError("encoder must return [batch,latent]")
        if (
            lags.ndim != 1
            or not lags.numel()
            or not torch.isfinite(lags).all()
            or (lags <= 0).any()
        ):
            raise ValueError("positive finite horizons required")
        if self.config.mode == "detached":
            z = z.detach()
        if self.context:
            if context is None or context.shape != (z.size(0), self.context):
                raise ValueError("expected known [batch,context] variables")
            z = torch.cat((z, context.detach().to(z)), 1)
        elif context is not None:
            raise ValueError("unexpected context")
        features = torch.cat(
            (
                z[:, None].expand(-1, len(lags), -1),
                lags.detach().to(z)[None, :, None].expand(z.size(0), -1, -1),
            ),
            2,
        )
        return self.predictor(features)

    @torch.no_grad()
    def targets(self, future: Inputs, observations: Tensor | None = None) -> Tensor:
        """Training or diagnostics only. No target tensor enters predict or forward."""
        if self.config.mode == "observable":
            if (
                observations is None
                or observations.ndim != 3
                or observations.shape[-1] + 1 != self.basis.shape[1]
            ):
                raise ValueError(
                    "expected future observations with shape [batch,horizon,features]"
                )
            return F.pad(observations, (0, 1), value=1) @ self.basis.T
        if observations is not None:
            raise ValueError("unexpected observation targets")
        if not future or any(t.ndim < 2 or t.shape[:2] != future[0].shape[:2] for t in future):
            raise ValueError("unaligned future views")
        b, h = future[0].shape[:2]
        target = self.target if self.target is not None else self.encoder
        y = target(*(t.flatten(0, 1) for t in future))
        if y.shape != (b * h, self.dim):
            raise ValueError("invalid target embedding")
        return y.detach().reshape(b, h, self.dim)

    def loss(
        self,
        current: Inputs,
        lags: Tensor,
        future: Inputs,
        *,
        context: Tensor | None = None,
        observations: Tensor | None = None,
        shuffle: Tensor | None = None,
    ) -> Tensor:
        pred = self.predict(current, lags, context)
        y = self.targets(future, observations)
        if self.config.mode == "shuffled":
            order = torch.arange(y.shape[0], device=y.device)
            if (
                shuffle is None
                or shuffle.dtype != torch.long
                or shuffle.shape != order.shape
                or not torch.equal(shuffle.sort().values, order)
                or (shuffle == order).any()
            ):
                raise ValueError("shuffled control needs a whole-batch derangement")
            y = y[shuffle]
        elif shuffle is not None:
            raise ValueError("unexpected permutation")
        loss = distance(pred, y).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite auxiliary prediction loss")
        return loss


def attach(
    backbone: nn.Module, view: View, config: Auxiliary | None = None, **options
) -> nn.Module:
    """Disabled by default. Preserve identity, keys, initialization and RNG when off."""
    if config is None or config.weight == 0:
        return backbone
    return Predictive(backbone, view, config, **options)
