"""Fixed-design graph compatibility, conditional on measurements and known force noise.

This post-fit diagnostic targets sets, never a posterior over laws. The signs
define closed cones. In particular every negative constant is in the closure
of the affine-core family and cannot yield a unique push classification.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from .fields import Episode, library

FAMILIES = ("pull", "core", "push", "screened")


@dataclass(frozen=True)
class Compatible:
    families: tuple[str, ...]
    rank: int
    errors: tuple[float, ...]
    complementary_error: float
    projected_limit: float
    complementary_limit: float

    @property
    def disposition(self):
        if not self.families:
            return "outside"
        return "singleton" if len(self.families) == 1 else "ambiguous"


def _ray(a, y):
    size = a @ a
    scale = max(0.0, (a @ y) / size) if size > 0 else 0.0
    return np.linalg.norm(y - scale * a)


def residuals(r, z):
    """Minimize over the exact faces of the one- and two-generator cones."""
    one, s, screened = r.T
    pull, push = _ray(one, z), _ray(-one, z)
    # If the nonnegative interior solution is infeasible, the optimum is on a ray.
    core = min(push, _ray(s, z))
    h = np.stack([-one, s], axis=1)
    ab = np.linalg.lstsq(h, z, rcond=1e-12)[0]
    if np.min(ab) >= 0:
        core = min(core, np.linalg.norm(z - h @ ab))
    return np.array([pull, core, push, _ray(-screened, z)])


def _thresholds(m, sigma):
    if not sigma:
        return math.sqrt(m) * 1e-8, 0.0
    return tuple(float(sigma * math.sqrt(chi2.ppf(0.975, n))) for n in (3, m - 3))


def confidence(x, y, sigma):
    """Test observations [B,m] against columns [B,m,3]. Units are dimensionless."""
    if (
        type(sigma) not in (float, int)
        or not 0 <= sigma <= 1
        or x.ndim != 3
        or x.shape[-1] != 3
        or x.shape[:-1] != y.shape
        or y.shape[1] <= 3
        or x.dtype != np.float64
        or y.dtype != np.float64
        or not len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or max(np.abs(x).max(), np.abs(y).max()) > 1e8
    ):
        raise ValueError("finite, bounded graph features, forces and known noise required")
    left, right = _thresholds(y.shape[1], sigma)
    out = []
    for a, f in zip(x, y, strict=True):
        q, r = np.linalg.qr(a, mode="reduced")
        z = q.T @ f
        inner = residuals(r, z)
        outer = float(np.linalg.norm(f - q @ z))
        singular = np.linalg.svd(a, compute_uv=False)
        rank = int(np.count_nonzero(singular > max(singular[0] * 1e-8, 1e-10)))
        if sigma:
            accept = (inner <= left) & (outer <= right)
        else:
            accept = np.hypot(inner, outer) <= left
        families = tuple(k for k, ok in zip(FAMILIES, accept, strict=True) if ok)
        out.append(Compatible(families, rank, tuple(map(float, inner)), outer, left, right))
    return out


def observe(batch: Episode, count: int, sigma: float):
    """Only the first count frames. No queries, causal derivatives or law labels."""
    if (
        batch.edges is None
        or type(count) is not int
        or not 1 <= count <= batch.history.shape[1]
    ):
        raise ValueError("a graph and a nonempty measured prefix are required")
    q, _, f = batch.history[:, :count].detach().chunk(3, -1)
    x = library(q, batch.edges.detach()).flatten(1, -2)
    return confidence(x.cpu().numpy(), f.flatten(1).cpu().numpy(), sigma)
