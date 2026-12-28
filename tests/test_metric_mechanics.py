import math

import pytest
import torch

from blackstar.geometry.charts import Chart
from blackstar.geometry.riemannian import MetricMechanics
from blackstar.geometry.round import Round, Tangent


def vec(*values):
    return torch.tensor(values, dtype=torch.float64)


def close(a, b, tol=2e-12):
    torch.testing.assert_close(a, b, atol=tol, rtol=tol)


@pytest.mark.parametrize("name", ["polar", "sphere"])
def test_christoffel_components_and_potential(name):
    chart = Chart(name, 2.5 if name == "sphere" else 1)
    q = vec(1.4, 0.3)
    mech = MetricMechanics(lambda z: chart.metric(z).value, lambda z: z[0] ** 2 + z[1].sin())
    f, d = (q[0].sin(), q[0].cos()) if name == "sphere" else (q[0], 1)
    dg = torch.zeros(2, 2, 2, dtype=q.dtype)
    dg[1, 1, 0] = 2 * f * d * chart.radius**2
    gamma = torch.zeros_like(dg)
    gamma[0, 1, 1] = -f * d
    gamma[1, 1, 0] = gamma[1, 0, 1] = d / f
    close(mech.derivative(q), dg)
    close(mech.christoffel(q), gamma)
    v = vec(-0.7, 0.6)
    x, y = v
    expected = vec(
        f * d * y * y - 2 * q[0] / chart.radius**2,
        -2 * d / f * x * y - q[1].cos() / (chart.radius * f) ** 2,
    )
    close(mech.acceleration(q, v), expected)
    with torch.no_grad():
        close(mech.acceleration(q, v), expected)
    close(mech.velocity(q, mech.momentum(q, v)), v)
    close(mech.lagrangian(q, v), mech.energy(q, v) - 2 * mech.potential(q))
    with torch.inference_mode(), pytest.raises(ValueError, match="autograd"):
        mech.acceleration(q, v)


def test_off_diagonal_metric_via_independent_euler_lagrange_and_gradient():
    a = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)

    def metric(q):
        m = torch.eye(3, dtype=q.dtype) + a * torch.outer(q, q)
        return m

    mech = MetricMechanics(metric, lambda q: q[0] * q[1] + q[2].cos())
    x, v = vec(0.3, -0.2, 1.5), vec(1.2, 2.2, -0.4)

    def lagrangian(q, v):
        return (v.dot(v) + a * q.dot(v) ** 2) / 2 - q[0] * q[1] - q[2].cos()

    jac = torch.autograd.functional.jacobian(lagrangian, (x, v))
    hess = torch.autograd.functional.hessian(lagrangian, (x, v))
    expected = torch.linalg.solve(hess[1][1], jac[0] - hess[1][0] @ v)
    acc = mech.acceleration(x, v)
    close(mech.momentum(x, v), jac[1])
    close(acc, expected)
    assert torch.autograd.grad(acc.sum(), a)[0].abs() > 0
    assert torch.autograd.gradcheck(mech.acceleration, (x.requires_grad_(), v.requires_grad_()))


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_cartesian_limit(dimension):
    x = vec(0.4, -0.7, 1.3)[:dimension]
    mech = MetricMechanics(lambda q: torch.eye(len(q), dtype=q.dtype))
    close(mech.christoffel(x), x.new_zeros((dimension,) * 3))
    v = x * 1.2
    y, w = mech.step(x, v, -0.42)
    close(y, x - 0.42 * v)
    close(w, v)


@pytest.mark.parametrize(
    "matrix",
    [
        [[1, 0], [0, -0.5]],
        [[1, 0], [0, 0]],
        [[0, 0], [0, 0]],
        [[1, 0], [0, 1e-9]],
        [[1, 1], [0, 1]],
        [[1, 0], [0, float("nan")]],
        [[1, 0]],
    ],
)
def test_invalid_metrics_and_inputs(matrix):
    q = vec(0.1, 0.2)
    with pytest.raises(ValueError):
        MetricMechanics(lambda _: q.new_tensor(matrix)).acceleration(q, q)
    mech = MetricMechanics(lambda q: torch.eye(2, dtype=q.dtype))
    with pytest.raises(ValueError):
        mech.momentum(q, None)
    with pytest.raises(ValueError):
        mech.velocity(q, q.float())
    with pytest.raises(ValueError):
        mech.energy(q.repeat(2), q.repeat(2))
    with pytest.raises(ValueError):
        mech.step(q, q, math.inf)
    with pytest.raises(ValueError):
        MetricMechanics(lambda q: torch.eye(2, dtype=q.dtype), lambda q: q).energy(q, q)


def test_singular_charts_and_step_crossing():
    chart = Chart("polar")
    mech = MetricMechanics(lambda z: chart.metric(z).value)
    v = vec(-1.0, 0.0)
    with pytest.raises(ValueError, match="radius"):
        mech.derivative(vec(0.0, 0.0))
    with pytest.raises(ValueError, match="radius"):
        mech.step(vec(0.2, 0.0), v, 0.2)
    with pytest.raises(ValueError, match="ill-conditioned"):
        mech.momentum(vec(1e-5, 0.0), v)
    with pytest.raises(ValueError, match="ill-conditioned"):
        Round(2).chart().metric(vec(math.pi - 1e-5, 0.0))


@torch.no_grad()
def test_polar_rk4_converges_to_cartesian_line():
    chart = Chart("polar")
    model = MetricMechanics(lambda z: chart.metric(z).value)
    q0, v0 = vec(1.4, 0.1), vec(-0.8, 0.7)
    end = chart.embed(q0) + chart.jacobian(q0) @ v0
    errors = []
    for steps in (4, 8, 16):
        q, v = q0, v0
        for _ in range(steps):
            q, v = model.step(q, v, 1 / steps)
        errors.append(float((chart.embed(q) - end).norm()))
    assert errors[0] > 10 * errors[1] > 100 * errors[2]
    assert errors[-1] < 2e-6


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("radius", [0.7, 1.0, 3.2])
def test_lift_free_geodesic_and_metric_transition(d, radius):
    sphere = Round(d, radius)
    one, two = sphere.chart(), sphere.chart(1)
    q, v = vec(1.15, -0.27)[:d], vec(0.28, 0.62)[:d]
    u = one.push(q, v)
    r, w = two.pull(u)
    t = one.transition(two, q)
    close(t, torch.autograd.functional.jacobian(lambda p: two.coordinates(one.embed(p)), q))
    close(w, t @ v)
    close(t.T @ two.metric(r) @ t, one.metric(q))
    close(t.T @ (two.metric(r) @ w), one.metric(q) @ v)
    close(two.push(r, w).vector, u.vector)
    e = MetricMechanics(one.metric)

    # Independently lift q̈ via both the Jacobian and the Hessian of the embedding.
    def along(z):
        return one.embed(q + z * v)

    acc = e.acceleration(q, v)
    second = torch.stack(
        [
            torch.autograd.functional.hessian(lambda z, i=i: along(z)[i], q.new_zeros(()))
            for i in range(d + 1)
        ]
    )
    close(one.jacobian(q) @ acc + second, -u.vector.dot(u.vector) * u.base / radius**2)
    close(e.energy(q, v), u.vector.dot(u.vector) / 2)
    q1, v1 = e.step(q, v, 0.01)
    exact = sphere.advance(u, 0.01)
    close(one.embed(q1), exact.base, 5e-11)
    close(one.jacobian(q1) @ v1, exact.vector, 5e-11)


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_intrinsic_inverse_and_projection(d, dtype):
    s = Round(d, 2.5)
    x = s.chart().embed(vec(1.3, -0.1)[:d].to(dtype))
    a = vec(1.0, 2.0, 0.0)[: d + 1].to(dtype)
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    unit = s.project(x, a).vector
    unit = unit / unit.norm()
    close(s.project(x, x).vector, torch.zeros_like(x), tol)
    close(s.project(x, unit).vector, unit, tol)
    for angle in [0.0, 1e-10, 0.5, 2.6, math.pi]:
        u = s.tangent(x, unit * (angle * s.radius))
        y = s.exp(x, u)
        close(y, math.cos(angle) * x + math.sin(angle) * unit * s.radius, tol)
        close(s.distance(x, y), x.new_tensor(angle * s.radius), tol)
        if angle < math.pi:
            close(s.log(x, y).vector, u.vector, tol)
        else:
            with pytest.raises(ValueError, match="cut locus"):
                s.log(x, y)
        back = s.advance(s.advance(u, 1.0), -1.0)
        close(back.base, x, tol)
        close(back.vector, u.vector, tol)
    close(
        s.distance(x, s.retract(x, s.tangent(x, unit))),
        x.new_tensor(s.radius * math.atan(1 / s.radius)),
        tol,
    )


def test_stationary_geodesic_gradients():
    sphere = Round(2)
    x = vec(1.0, 0.0, 0.0)
    # The exponential is smooth at zero and its tangent derivative is the identity.
    v = vec(0.0, 0.0)

    def embedding(u):
        y = torch.cat((u.new_zeros(1), u))
        return sphere.exp(x, Tangent(x, y))

    close(torch.autograd.functional.jacobian(embedding, v), torch.eye(3, dtype=x.dtype)[:, 1:])
    close(
        torch.autograd.functional.hessian(lambda t: embedding(t)[0], v),
        -torch.eye(2, dtype=x.dtype),
    )
    assert torch.autograd.gradcheck(embedding, (v.requires_grad_(),))


@pytest.mark.parametrize("d", [1, 2])
def test_seams_and_rejections(d):
    s = Round(d)
    x = vec(1, 0, 0)[: d + 1]
    for e in torch.eye(d + 1, dtype=x.dtype):
        for sign in (-1, 1):
            point = sign * e
            patches = []
            for j in range(d + 1):
                chart = s.chart(j)
                try:
                    q = chart.coordinates(point)
                except ValueError:
                    continue
                close(chart.embed(q), point)
                patches.append(j)
            assert patches
    with pytest.raises(ValueError):
        s.chart().coordinates(-x)
    with pytest.raises(ValueError):
        s.chart().coordinates(x * 1.01)
    with pytest.raises(ValueError):
        s.chart(d + 1)
    with pytest.raises(ValueError):
        s.tangent(x, x)
    with pytest.raises(ValueError):
        s.project(x, x.float())
    with pytest.raises(ValueError, match="base point"):
        s.exp(x, Tangent(-x, torch.zeros_like(x)))
    with pytest.raises(ValueError, match="invalid tangent"):
        s.advance(Tangent(x, x), 0.5)
    with pytest.raises(ValueError, match="angular|unresolved"):
        s.advance(s.project(x, torch.ones_like(x)), 1e8)
    with pytest.raises(ValueError, match="different manifolds"):
        s.chart().transition(Round(d, 2.0).chart(), vec(1.0, 0.0)[:d])
    with pytest.raises(ValueError, match="cut locus"):
        s.log(x, s.exp(-x, s.project(-x, 1e-9 * torch.ones_like(x))))
