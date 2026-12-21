"""Run deterministic FP64 acceptance checks on synthetic fixtures outside the study."""

import argparse
import math
from pathlib import Path

import torch

from blackstar.geometry import Chart, Components, Euclidean, rotation, verify_metric
from blackstar.geometry.dynamics import transition
from blackstar.geometry.graphs import ConservativeGraph, EquivariantGraph
from blackstar.geometry.maps import map_diagnostics
from blackstar.geometry.particles import Particles, angular
from blackstar.geometry.records import publish
from blackstar.sentinel_v3.physical import residual
from blackstar.sentinel_v3.types import Outcome

D = torch.float64
TOL = 1e-10


def check():
    torch.set_num_threads(1)
    torch.manual_seed(4511)
    result = {}
    for name, radius in [("cartesian", 1), ("polar", 1), ("sphere", 2.4)]:
        chart = Chart(name, radius)
        u = torch.tensor([1.23, -0.86], dtype=D)
        j = torch.autograd.functional.jacobian(chart.embed, u)
        result[name + "_metric"] = (chart.metric(u).value - j.T @ j).abs().max().item()
        result[name + "_inverse"] = (chart.coordinates(chart.embed(u)) - u).abs().max().item()
        if name == "polar":
            v = Components.vector(u, name)
            w = Components.covector(u.flip(0), name)
            basis = chart.to_cartesian(u)
            invariant = v.transform(basis).contract(w.transform(basis))
            result["contract"] = float((v.contract(w).value - invariant.value).abs())
    claims = {
        f"{chart}_{form}": verify_metric(chart, form).to_dict()
        for chart, form in (
            ("polar", "polar"),
            ("sphere", "round"),
            ("sphere", "inverse_round"),
            ("arbitrary", "identity"),
        )
    }
    expected = [Outcome.VERIFIED, Outcome.VERIFIED, Outcome.CONTRADICTED, Outcome.UNSUPPORTED]
    if [r["outcome"] for r in claims.values()] != expected:
        raise ArithmeticError("symbolic scope")
    counterexamples = {}
    for d in (2, 3):
        axis = torch.tensor([1, 2, -1], dtype=D) if d == 3 else None
        a = rotation(torch.tensor(1.23, dtype=D), axis)
        a[0] *= -1
        t = torch.arange(1, d + 1, dtype=D)
        g = Euclidean(a, t)
        unit = Euclidean.identity(d)
        x = torch.randn(2, 6, d, dtype=D)
        y = torch.randn_like(x)
        order = torch.tensor([4, 0, 3, 5, 1, 2])
        triangle = torch.rand(2, 6, 6, dtype=D).triu(1)
        mass = torch.rand(2, 6, 1, dtype=D) + 0.8
        batch = Particles(x, y, mass, triangle + triangle.mT, 0.1 * y)
        moved = batch.transform(g, order)
        result[f"inverse_{d}"] = (g.inverse().points(g.points(x)) - x).abs().max().item()
        result[f"orthogonal_{d}"] = (g.matrix.T @ g.matrix - unit.matrix).abs().max().item()
        result[f"composition_{d}"] = (
            (g.compose(g).points(x) - g.points(g.points(x))).abs().max().item()
        )
        for k, model in [
            ("directed", EquivariantGraph().double()),
            ("potential", ConservativeGraph().double()),
        ]:
            with torch.no_grad():
                actual = moved.force(model)
                expected = g.vectors(batch.force(model)[:, order])
                result[f"joint_equivariance_{k}_{d}"] = float(
                    (actual - expected).norm() / expected.norm()
                )
                broken = model(moved.q, moved.edges) + batch.source[:, order]
                counterexamples[f"fixed_external_vector_{k}_{d}"] = float(
                    (broken - expected).norm() / expected.norm()
                )
                if d == 2:
                    force = model(batch.q, batch.edges)
                    target = result if k == "potential" else counterexamples
                    target[k + "_net_force"] = force.sum(1).norm().item()
                    target[k + "_torque"] = angular(batch.q, force).norm().item()
        claims["missing_exchange"] = batch.isolated_claim(
            "momentum", [[0.0, 0.0], [0.0, 0.0]]
        ).to_dict()
    z = torch.tensor([[0.0, 0.0], [0.3, 0.5], [1.13, -0.7]], dtype=D)
    for name in ("symplectic", "action"):
        model = transition("harmonic", name).double()

        def step(x, model=model):
            return model(torch.zeros_like(x[:, 0:1]), x, 0.1)

        for k, v in map_diagnostics(step, z, autonomous_reversible_system=True).items():
            result[f"{name}_{k}"] = v.max().item()
    stationary = transition("harmonic", "action").double()
    with torch.no_grad():
        for p in stationary.parameters():
            p.zero_()
        y = stationary(torch.zeros_like(z[:, 0:1]), z, 0.1)
        result["stationary_radial"] = (y.norm(dim=1) - z.norm(dim=1)).abs().max().item()
        counterexamples["stationary_state_error"] = (
            (y - math.cos(0.1) * z - math.sin(0.1) * torch.stack([z[:, 1], -z[:, 0]], 1))
            .norm()
            .item()
        )
    summary = residual(list(result.values()), TOL, check="FP64 geometric fixtures")
    if (
        summary.outcome != Outcome.VERIFIED
        or min(counterexamples.values()) <= TOL
        or claims["missing_exchange"]["outcome"] != Outcome.ASSUMPTION_DEPENDENT
    ):
        raise ArithmeticError("geometry fixture failed")
    return {
        "seed": 4511,
        "tolerance": TOL,
        "measurements": result,
        "negative_controls": counterexamples,
        "verification": summary.to_dict(),
        "claims": claims,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    values = check()
    publish(parser.parse_args().path, values)
    print(values["verification"])
