"""Local diagnostics for independent canonical phase-space maps."""

import torch
from torch import Tensor

from .tensors import compatible, real


def symplectic_defect(jacobian: Tensor) -> Tensor:
    """Frobenius norm of J^T Ω J − Ω divided by ||Ω||, for [all q, all p]."""
    if not isinstance(jacobian, Tensor) or jacobian.ndim < 2:
        raise ValueError("expected square Jacobians")
    d = jacobian.size(-1)
    if jacobian.size(-2) != d or d % 2 or d == 0:
        raise ValueError("expected even square Jacobians")
    real(jacobian, tuple(jacobian.shape))
    eye = torch.eye(d, dtype=jacobian.dtype, device=jacobian.device)
    top, bottom = eye.chunk(2)
    omega = torch.cat([bottom, -top])
    return torch.linalg.matrix_norm(jacobian.mT @ omega @ jacobian - omega) / omega.norm()


def reverse_momenta(z: Tensor) -> Tensor:
    q, p = z.chunk(2, -1)
    return torch.cat([q, -p], -1)


def map_diagnostics(
    step, initial: Tensor, *, autonomous_reversible_system: bool
) -> dict[str, Tensor]:
    """One Jacobian per independent sample. Do not apply this screen to open systems."""
    if autonomous_reversible_system is not True:
        raise ValueError("requires an autonomous, reversible canonical target")
    if initial.ndim != 2 or not initial.size(1) or initial.size(1) % 2 or not initial.size(0):
        raise ValueError("expected [B,2*d] in q,p order")
    real(initial, tuple(initial.shape))
    with torch.enable_grad():
        x = initial.detach().requires_grad_(True)
        y = step(x)
        real(y, tuple(x.shape))
        compatible(x, y)
        jac = torch.stack(
            [torch.autograd.grad(out, x, retain_graph=True)[0] for out in y.sum(0)], 1
        )
    with torch.no_grad():
        rev = reverse_momenta(step(reverse_momenta(y.detach())))
        real(rev, tuple(x.shape))
        return {
            "symplectic_defect": symplectic_defect(jac),
            "reversibility_rmse": (rev - initial).square().mean(-1).sqrt(),
        }
