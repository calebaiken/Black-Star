"""Post-fit diagnostics and read-only training instrumentation. No loss regularizers."""

import torch
from torch import Tensor

from ..composition.frequency import action
from ..geometry.phase import circular
from ..guidance.mechanics import energy


def covariance(x: Tensor, views: int = 1) -> dict:
    """Population covariance and conditional variation across adjacent phase views."""
    if (
        x.ndim != 2
        or min(x.shape) < 1
        or type(views) is not int
        or views < 1
        or len(x) % views
        or not x.isfinite().all()
    ):
        raise ValueError("finite, complete groups of latent vectors required")
    u = x.detach().double()
    centered = u - u.mean(0)
    cov = centered.T @ centered / len(u)
    variance = cov.diag().mean().item()
    spectrum = torch.linalg.eigvalsh(cov).flip(0).clamp_min(0)
    prob = spectrum / spectrum.sum().clamp_min(1e-30)
    active = prob[prob > 0]
    sd = cov.diag().sqrt().clamp_min(1e-12)
    corr = cov / sd[:, None] / sd
    off = ~torch.eye(cov.size(0), device=x.device, dtype=torch.bool)
    collapsed = variance <= 1e-10
    out = {
        "mean_variance": variance,
        "collapsed": collapsed,
        "effective_rank": 0.0 if collapsed else float((-active.dot(active.log())).exp()),
        "leading_fraction": float(prob[0]) if not collapsed else None,
        "offdiag_cov_rms": float(cov[off].square().mean().sqrt()) if off.any() else 0.0,
        "offdiag_corr_rms": float(corr[off].square().mean().sqrt()) if off.any() else 0.0,
        "near_constant_channels": int((cov.diag() <= 1e-10).sum()),
        "spectrum": spectrum.tolist(),
        "channel_variances": cov.diag().tolist(),
    }
    if views > 1:
        grouped = u.reshape(-1, views, u.size(1))
        within = (grouped - grouped.mean(1, keepdim=True)).square().mean().item()
        ratio = within / variance if variance else 0.0
        out.update(within_orbit_fraction=ratio, phase_blind=collapsed or ratio <= 1e-8)
    return out


@torch.no_grad()
def labels(z: Tensor, k: Tensor | None, system="harmonic"):
    """Instantaneous q−ip direction and radius. Only harmonic pairs define this action."""
    r = z.norm(dim=1, keepdim=True)
    if (r <= 1e-6).any():
        raise ValueError("phase labels require a resolved nonzero radius")
    out = {"phase": z / r, "amplitude": r}
    if system == "harmonic":
        out["action"] = action(z)
        out["energy"] = out["action"] if k is None else out["action"] * k.sqrt()
        if k is not None:
            out["stiffness"] = k
            out["frequency"] = k.sqrt()
    else:
        out["energy"] = energy(system, z)[:, None]
    return out


class LinearProbes:
    """Affine probes fit once on training contexts. Scalar targets in physical units."""

    @torch.no_grad()
    def __init__(self, codes: Tensor, targets: dict[str, Tensor]):
        if codes.ndim != 2 or len(codes) < 2 or not targets or not codes.isfinite().all():
            raise ValueError("invalid training features")
        x = codes.double()
        self.mu = x.mean(0)
        self.sd = x.std(0, unbiased=False).clamp_min(1e-6)
        x = (x - self.mu) / self.sd
        gram = x.T @ x / len(x) + 0.001 * torch.eye(x.size(1), dtype=x.dtype, device=x.device)
        self.weights = {}
        for name, y in targets.items():
            if y.shape != (len(x), 2 if name == "phase" else 1) or not y.isfinite().all():
                raise ValueError("invalid training labels")
            b = y.double().mean(0)
            self.weights[name] = (torch.linalg.solve(gram, x.T @ (y.double() - b) / len(x)), b)

    @torch.no_grad()
    def measure(self, codes: Tensor, targets: dict[str, Tensor]):
        x = (codes.double() - self.mu) / self.sd
        out = {}
        for key, (w, b) in self.weights.items():
            if key not in targets:
                continue
            reference = targets[key].double()
            y = x @ w + b
            if y.shape != reference.shape or not torch.isfinite(y).all():
                raise ValueError("invalid probe readout")
            if key == "phase":
                _, _, err, ok = circular(y, reference)
                out["probe_phase_chord"] = torch.where(ok, err, 4.0)
                out["probe_phase_coverage"] = ok.double()
                out["probe_quadrant"] = (ok & (y.sign() == reference.sign()).all(1)).double()
            else:
                out[f"probe_{key}_mae"] = (y - reference).abs().flatten()
                out[f"mean_{key}_mae"] = (b - reference).abs().flatten()
        return out


def gradients(base: Tensor, aux: Tensor | None, encoder, weight: float) -> dict:
    """Compare raw objective gradients on the same ordered parameters without writing .grad."""
    params = tuple(encoder.parameters())

    def vector(loss):
        grad = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return torch.cat(
            [
                torch.zeros_like(p).flatten() if g is None else g.detach().flatten()
                for p, g in zip(params, grad, strict=True)
            ]
        ).double()

    a = vector(base)
    b = vector(aux) if aux is not None else torch.zeros_like(a)
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise FloatingPointError("nonfinite objective gradient")
    x, y = a.norm(), b.norm()
    return {
        "primary": base.detach().item(),
        "auxiliary": aux.detach().item() if aux is not None else None,
        "primary_norm": x.item(),
        "auxiliary_norm": y.item(),
        "weighted_norm": weight * y.item(),
        "cosine": (a.dot(b) / (x * y)).clamp(-1, 1).item() if x > 0 and y > 0 else None,
    }
