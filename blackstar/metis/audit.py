"""Independent checks of released easy proofs, clock references and integration error."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp

from ..autonomy.search_score import recheck
from ..geometry.records import publish, read
from . import physics, proofs
from .experiment import PROFILES


def easy():
    archive = read(Path("results/autonomy/search/confirm/review/proofs.json.gz"))
    checks = 0
    groups = set()
    for panel, group, method, _, key, _ in archive["runs"]:
        if panel == "compose" and method == "edit":
            proof = archive["proofs"][key]
            checks += recheck(proof)
            p = proofs.Problem(**proof["request"])
            if not proofs.execute(p, "edit", {})["success"]:
                raise ValueError("lost an easy proof")
            groups.add(group)
    if len(groups) != 32:
        raise ValueError("wrong easy regression count")
    return {"verified": len(groups), "archived_steps": checks}


def independent(h, ref):
    """Alternate scalar RHS and integrator at twice the sampling resolution."""
    k, b, g, d, c, s = ref.theta
    q0, v0, _ = h.samples[-1]

    def rhs(t, z):
        q, v = z
        force = (
            -k * q
            - b * q**3
            - g * v
            + d * np.cos(1.75 * t)
            - c * q**5
            - s * q * np.exp(-q * q / 2)
        )
        return (v, force)

    start = physics.DT * (len(h.samples) - 1)
    grid = start + np.arange(81) * physics.STEP / 2
    sol = solve_ivp(
        rhs, (start, grid[-1]), [q0, v0], method="RK45", t_eval=grid, rtol=2e-12, atol=2e-14
    )
    if not sol.success:
        raise ArithmeticError(sol.message)
    return float(abs(sol.y.T[2::2] - ref.trajectory).max())


@torch.no_grad()
def refinement(history, ref, action, models, substeps):
    f = physics.estimate(history, action, models)

    def rhs(t, z):
        x = torch.tensor([[z[0], z[1], t]], dtype=torch.float64)
        return np.array([z[1], float(f(x)[0])])

    z = np.array(history.samples[-1][:2])
    start = physics.DT * (len(history.samples) - 1)
    dt = physics.STEP / substeps
    path = [[*z, start]]
    for i in range(physics.HORIZON * substeps):
        t = start + i * dt
        a = rhs(t, z)
        b = rhs(t + 0.5 * dt, z + 0.5 * dt * a)
        c = rhs(t + 0.5 * dt, z + 0.5 * dt * b)
        d = rhs(t + dt, z + dt * c)
        z = z + dt / 6 * (a + 2 * b + 2 * c + d)
        if not np.isfinite(z).all() or abs(z).max() > 10:
            return False, None
        if (i + 1) % substeps == 0:
            path.append([*z, t + dt])
    path = np.array(path)
    probes = torch.tensor(np.column_stack((ref.trajectory, path[1:, 2])), dtype=torch.float64)
    diag = physics.diagnostics(path, f(probes).numpy(), ref)
    return all(diag[k] <= v for k, v in physics.LIMITS.items()), diag["state"]


def audit(root):
    cfg = PROFILES["qualification"]
    data, lessons = physics.bank(
        {k: getattr(cfg, k) for k in ("train", "development", "calibration", "confirmation")},
        cfg.lessons,
    )
    models = physics.specialists(lessons, cfg.fits)
    differences = []
    flips = []
    reference = []
    records = read(root / "clock-confirmation.json.gz")
    for (h, ref, _), row in zip(data["confirmation"], records, strict=True):
        reference.append(independent(h, ref))
        for action in physics.ACTIONS:
            old = row["outcomes"][action]
            ok, error = refinement(h, ref, action, models, 2)
            if error is not None and old["stable"]:
                differences.append(abs(old["metrics"]["state"] - error))
            if old["success"] != ok:
                flips.append((row["key"], action))
    return {
        "easy": easy(),
        "reference_max_abs": max(reference),
        "refined": len(records) * len(physics.ACTIONS),
        "flips": flips,
        "both_stable": len(differences),
        "state_error_change_median_max": [float(np.median(differences)), max(differences)],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    result = audit(args.root)
    publish(args.output, result)
    print(result)
