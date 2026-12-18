"""Bound, timelike equatorial Schwarzschild geodesics in G=c=M=1."""

import math

from scipy.integrate import quad, solve_ivp


def constants(p, e):
    """Specific angular momentum squared and specific energy squared."""
    if not (0 < e < 1 and 6 + 2 * e < p < math.inf):
        raise ValueError("requires an eccentric stable bound orbit, p > 6 + 2e")
    factor = p - 3 - e * e
    return p**2 / factor, ((p - 2) ** 2 - 4 * e * e) / (p * factor)


def advance_integral(p, e):
    """Set r=p/(1+e cos χ). Rationalize dφ/dχ - 1 to retain weak-field precision."""
    constants(p, e)

    def integrand(chi):
        s = (6 + 2 * e * math.cos(chi)) / p
        root = math.sqrt(1 - s)
        return s / (root * (1 + root))

    return quad(integrand, 0, math.tau, epsabs=1e-14, epsrel=1e-13)


def advance_ode(p, e, tolerance):
    """Follow the scaled inverse radius v=p/r and its azimuthal derivative."""
    L2, E2 = constants(p, e)

    def rhs(phi, state):
        v, w = state
        return w, p / L2 - v + 3 * v**2 / p

    def periapsis(phi, state):
        return state[1]

    periapsis.direction = -1
    # Bound on the azimuth of one complete radial oscillation.
    stop = 1.01 * math.tau * math.sqrt(p / (p - 6 - 2 * e))
    trajectory = solve_ivp(
        rhs,
        (0, stop),
        (1 + e, 0),
        method="DOP853",
        events=periapsis,
        rtol=tolerance,
        atol=tolerance * 0.01 * e,
    )
    peaks = trajectory.t_events[0]
    if not trajectory.success or len(peaks) < 2 or peaks[0] != 0:
        raise ArithmeticError("periapsis pair was not resolved")
    u, du = trajectory.y / p
    energy2 = (1 - 2 * u) * (1 + L2 * u**2) + L2 * du**2
    return {
        "rtol": tolerance,
        "advance_rad": float(peaks[1] - math.tau),
        "energy_squared_max_error": float(abs(energy2 - E2).max()),
        "periapsis_relative_error": abs(float(trajectory.y_events[0][1, 0]) / (1 + e) - 1),
        "rhs_calls": trajectory.nfev,
    }


def study(cfg):
    rows = []
    for e in cfg["eccentricity"]:
        for p in cfg["semi_latus_rectum"]:
            excess, uncertainty = advance_integral(p, e)
            results = [advance_ode(p, e, tol) for tol in cfg["rtol"]]
            for item in results:
                item["abs_error_rad"] = abs(item["advance_rad"] - excess)
            rows.append(
                {
                    "p": p,
                    "e": e,
                    "quadrature_rad": excess,
                    "estimated_error_rad": uncertainty,
                    "leading_order_rad": 6 * math.pi / p,
                    "refinement": results,
                }
            )
    return rows
