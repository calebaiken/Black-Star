"""Fixed-context probes and maps. The independent DOP853 generator is never called here."""

import torch

from ..composition.physics_data import encode_array
from ..geometry.actions import rotation
from ..geometry.maps import symplectic_defect
from ..geometry.measure import rms
from ..geometry.particles import kick_drift_kick
from ..geometry.reference import pack, unpack
from ..guidance.mechanics import rk4
from .fields import combine, energy_basis, library
from .identification import from_history


def true_force(x, edges, theta):
    """Privileged numerical control. Includes the deliberately omitted terms."""
    if edges is None:
        q = x[..., 0]
        return (
            combine(library(x), theta[:, :4])
            - theta[:, 4:5] * q**5
            - theta[:, 5:6] * q * (-0.5 * q * q).exp()
        )
    delta = x[:, :, None, :, :] - x[:, :, :, None, :]
    s = delta.square().sum(-1)
    strength, rate = (v[:, None, None, None] for v in theta[:, 3:].unbind(-1))
    extra = (edges[:, None] * strength * (-rate * s).exp()).unsqueeze(-1)
    return combine(library(x, edges), theta[:, :3]) + (delta * extra).sum(3)


def true_potential(x, edges, theta):
    if edges is None:
        q = x[..., 0]
        return (
            energy_basis(theta[:, :4], x)
            + theta[:, 4:5] * q**6 / 6
            - theta[:, 5:6] * (-0.5 * q * q).expm1()
        )
    s = (x[:, :, None, :, :] - x[:, :, :, None, :]).square().sum(-1)
    strength, rate = (v[:, None, None, None] for v in theta[:, 3:].unbind(-1))
    extra = -strength * (-rate * s).expm1() / (2 * rate.clamp_min(1e-12))
    return energy_basis(theta[:, :3], x, edges) + (edges[:, None] * extra).sum((-1, -2)) / 2


class Frozen:
    """Condition once per episode. The history does not change inside the Jacobian."""

    def __init__(self, batch, spec, kind, model=None, oracle=None):
        if (kind == "known") != (oracle is not None):
            raise ValueError("oracle coefficients belong only to the known-law control")
        self.kind, self.spec = kind, spec
        self.batch, self.model, self.oracle = batch, model, oracle
        self.fit = self.coef = self.code = None
        if kind.startswith("sparse"):
            self.fit = from_history(batch, int(kind[6:]), spec["spacing"])
            self.coef = self.fit.coefficients
        elif model is not None:
            if model.kind != kind:
                raise ValueError("wrong learned model")
            self.code = model.encode(batch)
            if model.linear:
                self.coef = model.coefficients(self.code)
        elif oracle is None:
            raise ValueError("missing field")

    def force(self, x):
        a = self.batch.edges
        if self.oracle is not None:
            return true_force(x, a, self.oracle)
        if self.model is not None:
            return self.model.force(self.code, x, a)
        return combine(library(x, a), self.coef)

    def step(self, t, z):
        """Input [B,K,2] or [B,K,4N] with independent parallel map probes."""
        h = self.spec["dt"]
        if self.batch.edges is None:

            def rate(time, state):
                x = torch.cat([state, torch.full_like(state[..., 0:1], time)], -1)
                return torch.stack([state[..., 1], self.force(x)], -1)

            return rk4(rate, t, z, h)
        q, p = unpack(z)
        mass = self.batch.mass[:, None].expand(-1, q.size(1), -1, -1)

        def f(points):
            return self.force(points.reshape(q.shape)).flatten(0, 1)

        a, b = kick_drift_kick(f, q.flatten(0, 1), p.flatten(0, 1), mass.flatten(0, 1), h)
        return pack(a.reshape(q.shape), b.reshape(p.shape))

    def potential(self, x):
        if self.oracle is not None:
            return true_potential(x, self.batch.edges, self.oracle)
        if self.model is not None:
            if self.kind in ("equivariant", "direct"):
                return None
            return self.model.potential(self.code, x, self.batch.edges)
        return energy_basis(self.coef, x, self.batch.edges)

    def symmetry(self, force):
        errors = []
        eye = torch.eye(2, dtype=force.dtype)
        zero = force.new_zeros(2)
        indices = torch.arange(force.shape[-2])
        motions = [
            (eye, force.new_tensor([1.25, -0.75]), indices),
            (rotation(force.new_tensor(1.23)), zero, indices),
            (eye * force.new_tensor([1, -1]), zero, indices),
            (eye, zero, indices.flip(0)),
        ]
        for rot, offset, order in motions:
            moved = self.batch.transform(rot, offset, order)
            transformed = Frozen(moved, self.spec, self.kind, self.model, self.oracle)
            got = transformed.force(moved.probes)
            expected = force[:, :, order] @ rot.T
            errors.append(rms(got - expected))
        err = torch.stack(errors).amax(0)
        return err, err / rms(force).clamp_min(1e-12)


def local_defect(step, t, z, eps):
    """Central differences over canonical columns. Return one normalized defect per row."""
    directions = eps * torch.eye(z.size(1), dtype=z.dtype)
    values = step(t, z[:, None] + torch.cat((directions, -directions)))
    plus, minus = values.chunk(2, 1)
    return symplectic_defect(((plus - minus) / (2 * eps)).mT)


@torch.no_grad()
def forecast(field, length, plan):
    batch, spec = field.batch, field.spec
    t = spec["spacing"] * (spec["window"] - 1)
    current = batch.history[:, -1]
    z = current[:, :2] if batch.edges is None else pack(current[..., :2], current[..., 2:4])
    force = field.force(batch.probes)
    defect = local_defect(field.step, t, z, plan["jacobian_step"])
    record = {"forces": encode_array(force), "jacobian": encode_array(defect)}
    if batch.edges is not None:
        absolute, relative = field.symmetry(force)
        record.update(equivariance=encode_array(relative), absolute=encode_array(absolute))
    path, failed = [z], torch.zeros(len(z), dtype=torch.bool)
    for i in range(length):
        candidate = field.step(t + i * spec["dt"], z[:, None])[:, 0]
        failed |= (~candidate.isfinite() | (candidate.abs() > plan["max_state"])).any(-1)
        # Keep a finite prefix for inspection. A failed rollout receives the registered penalty.
        z = torch.where(failed[:, None], z, candidate)
        path.append(z)
    trajectory = torch.stack(path, 1)
    record.update(states=encode_array(trajectory), failed=failed.tolist())
    x = trajectory if batch.edges is None else unpack(trajectory)[0]
    v = field.potential(x)
    if v is not None:
        record["potential"] = encode_array(v)
    if field.coef is not None:
        record["coefficients"] = encode_array(field.coef)
    if field.fit is not None:
        record.update(
            estimate=list(field.fit.family),
            rank=field.fit.rank.tolist(),
            gap=field.fit.relative_gap.tolist(),
            residual=field.fit.residual.tolist(),
            compatible=field.fit.compatible.tolist(),
        )
    return record
