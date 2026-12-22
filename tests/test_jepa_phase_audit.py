"""Positive cases and failure witnesses for the exploratory phase checks."""

import hashlib

import pytest
import torch
from torch import nn

from blackstar.architectures import LatentFlow
from blackstar.jepa.harmonic import features
from examples.jepa_phase_audit import Inverse, flow_metrics, forecast_pair, independence, split


def encoder():
    net = nn.Sequential(nn.Linear(2, 3), nn.Tanh(), nn.Linear(3, 3), nn.Tanh()).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[1, 1], [0, 1], [1, -1]]))
        net[2].weight.copy_(torch.eye(3) / 2)
        for layer in (net[0], net[2]):
            layer.bias.fill_(0.125)
    return net


def test_exact_dyadic_determinants_are_signed_and_use_no_rank_cutoff():
    w = torch.tensor([[0.25, 1], [0.5, 0.75]], dtype=torch.float64)
    cert = independence(w)
    assert cert["scale_power"] == 2 and not cert["gram"]
    assert cert["signed_hex_sha256"] == hashlib.sha256(b"-0x5").hexdigest()
    w = torch.diag(torch.tensor([1.0, 2.0**-60], dtype=torch.float64))
    assert torch.linalg.matrix_rank(w) == 1
    assert independence(w)["full_column_rank"]
    with pytest.raises(ValueError):
        independence(w.float())


def test_inverse_recovers_inputs_but_action_cannot_identify_direction():
    net = encoder()
    test = Inverse(net)
    assert test.certified and test.checks[0]["gram"]
    assert test.checks[0]["signed_hex_sha256"] == hashlib.sha256(b"0x6").hexdigest()
    z = torch.tensor([[0.5, 0.1], [-0.5, -0.1]], dtype=torch.double)
    k = torch.full_like(z[:, :1], 1.0)
    rate = features("rate", z, k)
    assert torch.equal(net(rate)[0], net(rate)[1])
    assert test.measure(net(rate), rate, phase=False)["max_coordinate_error"] < 1e-13
    record = test.measure(net(z), z, phase=True)
    assert record["unresolved"] == 0 and record["quadrant_hits"] == 2
    assert record["max_coordinate_error"] < 1e-13 and record["max_squared_chord"] < 1e-24


@pytest.mark.parametrize("index", [0, 2])
def test_rank_loss_withholds_certificate(index):
    net = encoder()
    with torch.no_grad():
        net[index].weight[:, 0].zero_()
    test = Inverse(net)
    z = torch.zeros((1, 2), dtype=torch.double)
    assert not test.certified
    assert test.measure(net(z), z, phase=True)["unresolved"] == 1


def test_saturation_at_either_layer_is_not_clipped():
    net = encoder()
    z = torch.zeros((4, 2), dtype=torch.double)
    codes = net(z).detach()
    codes[0, 0] = -1
    codes[1, 0] = 1
    codes[2, 0] = 0.95  # atanh is defined but the recovered inner value exceeds one.
    result = Inverse(net).measure(codes, z, phase=True)
    assert result["unresolved"] == 3 and result["phase_resolved"] == 0
    assert result["max_squared_chord"] is None


def test_error_interaction_is_signed_and_zero_reference_abstains():
    true = torch.ones((4, 8, 2), dtype=torch.double)
    scores = split(true, true, 2 * true, 0.75 * true)
    assert (scores["cross"] == -2).all() and (scores["total_nmse"] == 0).all()
    assert (scores["step_halving_nrmse"] == 0.25).all()
    with pytest.raises(ValueError, match="scale"):
        split(true * 0, true, true, true)
    with pytest.raises(ValueError, match="aligned"):
        split(true, true[:, :1], true, true)


@torch.no_grad()
def test_reconstruction_diagnostic_cannot_update_either_forecast():
    net = LatentFlow(d=3, latent=8).double().eval()
    x = torch.ones((4, 3), dtype=torch.double)
    archived = net(x, 0.1, 192)[:, :, :2]
    paths = forecast_pair(net, x, 0.1, 192, archived)
    before = [path.clone() for path in paths]
    truth = torch.ones_like(archived)
    measures = flow_metrics(net, paths, x[:, 2:], truth)
    assert len(measures) == 24 and all(v.isfinite().all() for v in measures.values())
    flow_metrics(net, paths, x[:, 2:], -truth)
    assert all(torch.equal(a, b) for a, b in zip(before, paths, strict=True))
    with pytest.raises(ValueError, match="trajectory"):
        forecast_pair(net, x, 0.1, 192, archived + 1)
