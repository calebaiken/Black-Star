import pytest
import torch

from blackstar.generalization.arithmetic import (
    METHODS,
    ArithmeticUnits,
    ProductControl,
    arithmetic,
    compute,
    examples,
    features,
)
from blackstar.generalization.interfaces import Query, exact_parse
from blackstar.generalization.partition import public_rows
from blackstar.generalization.train import digest_weights, restore, train_one


@pytest.mark.parametrize("method", METHODS)
def test_numeric_inputs_gradients_and_signed_operations(method):
    model = arithmetic(method).double()
    x = torch.tensor([[2.0, 3.0, 9.0, 1.0], [-2.0, 3.0, 1.0, 1.0]], dtype=torch.float64)
    y = model(x)
    assert y.shape == (2, 2) and y.isfinite().all()
    y.sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    if isinstance(model, ArithmeticUnits):
        with torch.no_grad():
            model.multiply.copy_(torch.tensor([2.0, 2.0, -1.0, -1.0]))
            model.add.copy_(torch.tensor([[0.0], [2.0], [0.0], [-2.0]]))
        model.project()
        assert model.penalty().item() == 0
        assert model(x).tolist() == [[6.0, 2.0], [-6.0, 2.0]]


def test_arithmetic_interfaces_and_control():
    rows = [r for r in public_rows() if r.split == "train"]
    f = exact_parse(Query(rows[0].prompt, "real"))
    assert features(f) == examples(rows[:1])[0][0].tolist()
    control = ProductControl(rows)
    fields = [
        exact_parse(Query("diff 7/2*y**(3/2)+9", "positive")),
        exact_parse(Query("diff 3*x**(-3)+2", "nonzero")),
        exact_parse(Query("diff x**3+x**2", "real")),
    ]
    assert [v for _, v in compute(control, fields)] == ["21/4*y**(1/2)", "-9*x**(-4)", None]
    with pytest.raises(ValueError):
        ProductControl(public_rows())


def test_projected_updates_restart_exactly(tmp_path):
    logs = []
    for run in ("restart", "direct"):
        directory = tmp_path / run
        if run == "restart":
            train_one("nmu", 17, directory, stop_at=4)
        train_one("nmu", 17, directory, resume=run == "restart", stop_at=8)
        model, log = restore(directory / "nmu-17" / "last.pt")
        assert log["step"] == 8
        assert (model.multiply >= 0).all() and (model.multiply <= 1).all()
        logs.append((log["history"], digest_weights(model)))
    assert logs[0] == logs[1]


def test_paired_initialization_and_no_legacy_load(tmp_path):
    logs = [
        train_one(name, 17, tmp_path, stop_at=1)
        for name in ("B_rotary", "C_scalar", "D_extract")
    ]
    assert len({log["meta"]["task"]["initial_trunk_sha256"] for log in logs}) == 1
    with pytest.raises(ValueError):
        train_one("unregistered", 17, tmp_path, stop_at=1)
