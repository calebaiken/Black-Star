"""Preregistered highest-excursion analysis for the unmodified bounded network."""

from fractions import Fraction

import numpy as np
from scipy.integrate import solve_ivp

from ..geometry.confinement import verify_escape


def escape_witness(model, path, h):
    """Selected continuous claim, certified without using any integrator tolerances."""
    if model.kind != "bounded":
        raise ValueError("certificate restricted to original tanh models")
    i = int(path[:, :, 0].abs().amax(1).argmax())
    selected = path[i].detach().cpu().numpy()
    start = selected[0]
    weights = model.potential.state_dict()
    report = verify_escape(weights, *start.tolist())
    q, p = map(Fraction, start.tolist())
    energy = (p**2 + q**2) / 2 + q**4 / 4
    if energy >= Fraction(3**2, 2) + Fraction(3**4, 4):
        raise ValueError("true potential does not exclude the excursion")
    matrices = [weights[f"{j}.weight"].numpy() for j in (0, 2, 4)]
    offsets = [weights[f"{j}.bias"].numpy() for j in (0, 2)]

    def force(x):
        first = np.tanh(matrices[0][:, 0] * x + offsets[0])
        second = np.tanh(matrices[1] @ first + offsets[1])
        slope = matrices[1] @ ((1 - first**2) * matrices[0][:, 0])
        return -float(matrices[2][0] @ ((1 - second**2) * slope))

    def solve(tol):
        times = np.arange(len(selected)) * h
        ivp = solve_ivp(
            lambda t, x: (x[1], force(x[0])),
            (0, times[-1]),
            start,
            t_eval=times,
            method="DOP853",
            atol=tol / 100,
            rtol=tol,
        )
        if not ivp.success or not np.isfinite(ivp.y).all():
            raise ArithmeticError("unresolved independent integration")
        return ivp.y.T, ivp.nfev

    tight, calls = solve(1e-12)
    loose, cheap = solve(1e-10)
    refinement = {}
    for subdivisions in (1, 2, 4):
        dt = h / subdivisions
        x, v = start
        samples = [start]
        a = force(x)
        for _ in range(len(selected) - 1):
            for _ in range(subdivisions):
                x = x + dt * v + dt**2 * a / 2
                b = force(x)
                v += dt * (a + b) / 2
                a = b
            samples.append([x, v])
        trajectory = np.asarray(samples)
        if subdivisions == 1:
            np.testing.assert_allclose(trajectory, selected, rtol=1e-8, atol=1e-8)
        refinement[str(subdivisions)] = {
            "peak_q": float(np.max(np.abs(trajectory[:, 0]))),
            "max_gap": float(np.max(np.abs(trajectory - tight))),
            "force_calls": 1 + subdivisions * (len(selected) - 1),
        }
    return {
        "view_index": i,
        "start": start.tolist(),
        "initial_duffing_energy": str(energy),
        "certificate": report.to_dict(),
        "tightening": float(np.max(np.abs(tight - loose))),
        "calls": calls,
        "loose_calls": cheap,
        "adaptive_peak_q": float(np.max(np.abs(tight[:, 0]))),
        "refinement": refinement,
    }
