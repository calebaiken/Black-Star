"""Mechanism tests on the unchanged H2 backbone. Embedding prediction remains opt-in."""

import torch

from ..composition.frequency import HarmonicRate, action, rotate
from ..composition.physics_data import decode_array
from ..generalization.partition import sha
from ..jepa import harmonic
from ..jepa.auxiliary import Auxiliary, Predictive, attach, distance
from ..jepa.diagnostics import gradients
from ..jepa.training import PairedAdapter, backbone
from .design import matched, settings

instrument = PairedAdapter
PREDICTORS = (
    "predict",
    "detached",
    "joint",
    "matched",
    "shuffled",
    "observable",
    "near",
    "far",
)
MATCH = ("matched", "shuffled", "observable", "near", "far", "propagate")


def names(plan, stage):
    return plan["models"]


def build(plan, name):
    if name not in plan["models"]:
        raise ValueError("unregistered representation intervention")
    if name == "rotation":
        return HarmonicRate("context", 24).double()
    spec = plan["head"]
    net = harmonic.build("flow", spec).double()
    if name not in PREDICTORS:
        return net
    mode = name if name in ("observable", "shuffled", "detached") else "joint"
    config = Auxiliary(spec["weight"], mode, spec["decay"], spec["width"])
    return attach(
        net,
        harmonic.view,
        config,
        dim=spec["dimension"],
        observed=3,
        seed=torch.initial_seed() + 50_000,
    )


def fixed(development):
    return {"exact": "known frequency and rotation", "persist": "hold start"}


def horizons(plan, name):
    if name == "near":
        return [1]
    if name == "far":
        return [8, 16, 32]
    return plan["lags"]


def lags(plan, name):
    h = horizons(plan, name)
    return torch.tensor(h, dtype=torch.float64) / max(h)


def _data(record):
    x = record["inputs"]
    z, k = decode_array(x["start"]), decode_array(x["k"])
    if decode_array(x["drive"]).any():
        raise ValueError("forced population is held out")
    y = decode_array(record["states"])
    if not torch.equal(z, y[:, 0]):
        raise ValueError("start state mismatch")
    return torch.cat([z, k], -1), torch.cat([y, k[:, None].expand(-1, y.size(1), -1)], -1)


def advance(net, x, dt, length):
    """Propagation and initial reconstruction. No truth argument is accepted."""
    if isinstance(net, HarmonicRate):
        z, k = x[:, :2], x[:, 2:]
        time = torch.arange(length + 1, dtype=x.dtype) * dt
        angle = net.rate(action(z), k)[:, None] * time[None, :, None]
        physical = rotate(z[:, None], angle)
        return torch.cat([physical, k[:, None].expand(-1, length + 1, -1)], -1), None
    z = net.encoder(x)
    codes = torch.cat([z[:, None], net.flow(z, dt, length)], 1)
    return net.decoder(codes), codes


def scale(primary, auxiliary, encoder, spec, match):
    """Use a detached scalar. Do not backpropagate through the norm computation."""
    record = gradients(primary, auxiliary, encoder, 1.0)
    weight = spec["weight"] if auxiliary is not None else 0.0
    if match:
        y = record["auxiliary_norm"]
        weight = min(spec["cap"], spec["ratio"] * record["primary_norm"] / y) if y > 0 else 0.0
    record["weighted_norm"] = weight * record["auxiliary_norm"]
    return weight, {**record, "weight": weight}


class SignalTask:
    def __init__(self, plan, stage, name, seed, development, banks, prefixes):
        self.cfg = settings(plan, stage, seed)
        self.name, self.plan, self.h = name, plan, plan["clock"]["dt"]
        self.bank, self.shuffle = banks["order"], banks["shuffle"]
        self.milestones = {"last": self.cfg.steps}
        self.x, self.y = _data(development["train"])
        self.valid = _data(development["validation"])
        self.length = 32 if name == "extended" else plan["window"]
        self.lags = horizons(plan, name)
        self.tau = lags(plan, name)
        naux = len(self.lags) if name in (*PREDICTORS, "propagate") else 0
        recon = name in ("reconstruct", "joint")
        labels = 3 * (self.length + 1) + 3 * plan["window"] * recon
        self.supervised = [labels] * len(self.x)
        self.extra = {
            "name": name,
            "time_step": self.h,
            "base_horizon": self.length,
            "extra_reconstruction": recon,
            "auxiliary_steps": self.lags if naux else [],
            "auxiliary_vectors": naux * self.cfg.steps * self.cfg.batch,
            "head_seed": seed + 50_000 if name in PREDICTORS else None,
            "shuffle_sha256": sha(self.shuffle) if name == "shuffled" else None,
            "labels": "scalar observable terms, including the known k channel",
        }

    def loss(self, model, indices, step):
        net = backbone(model)
        x, y = self.x[indices], self.y[indices]
        observable, z = advance(net, x, self.h, self.length)
        primary = (observable - y[:, : self.length + 1]).square().mean()
        trace = step == 1 or step % 10 == 0
        self.trace = None
        encoder = net.net if self.name == "rotation" else net.encoder
        reconstruction = None
        if self.name in ("reconstruct", "joint"):
            future = y[:, 1 : self.plan["window"] + 1]
            reconstruction = (net.decoder(net.encoder(future)) - future).square().mean()
            if trace:
                recon_record = gradients(primary, reconstruction, encoder, 1.0)
            primary = primary + reconstruction
        aux = None
        if isinstance(model, Predictive):
            future = y[:, self.lags]
            order = torch.tensor(self.shuffle[step - 1]) if self.name == "shuffled" else None
            aux = model.loss(
                (x,),
                self.tau,
                (future,),
                observations=future if self.name == "observable" else None,
                shuffle=order,
            )
        elif self.name == "propagate":
            with torch.no_grad():
                target = net.encoder(y[:, self.lags])
            aux = distance(z[:, self.lags], target).mean()
        weight = self.plan["head"]["weight"]
        match = self.name in MATCH
        if trace or match:
            weight, info = scale(primary, aux, encoder, self.plan["head"], match)
            if trace:
                self.trace = {"step": step, **info}
                if reconstruction is not None:
                    self.trace["reconstruction"] = recon_record
        value = primary if aux is None else primary + weight * aux
        return value, len(indices) * self.supervised[0]

    def project(self, model):
        if isinstance(model, Predictive):
            model.update_target()

    def validate(self, model):
        x, y = self.valid
        horizon = self.plan["window"]
        pred, _ = advance(backbone(model), x, self.h, horizon)
        return {"loss": float((pred - y[:, : horizon + 1]).square().mean())}


task = SignalTask


def audit(stage, records, plan):
    grid = names(plan, stage)
    matched(records, grid, ["settings", "presentations", "order_sha256", "exposure_sha256"])
    matched(records, [k for k in grid if k != "rotation"], ["backbone_start"])
    matched(records, PREDICTORS, ["predictor_start", "parameters"])
    matched(records, ["base", "detached"], ["backbone_final"])
    for row in records:
        if row["name"] not in MATCH:
            continue
        for item in row["objective_gradients"]:
            target = plan["head"]["ratio"] * item["primary_norm"]
            if (
                item["weight"] < plan["head"]["cap"]
                and item["auxiliary_norm"]
                and abs(item["weighted_norm"] - target) > 1e-12
            ):
                raise ValueError("unmatched gradient norm")
