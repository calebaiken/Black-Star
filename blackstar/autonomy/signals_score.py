"""Publish free forecasts first. Offline reconstruction and inverse diagnostics are separate."""

import math

import torch

from ..composition.frequency import rotate
from ..composition.physics_data import decode_array, encode_array
from ..geometry.measure import accuracy, drift
from ..geometry.phase import diagnostics as phase
from ..geometry.records import publish
from ..jepa.auxiliary import Predictive, distance
from ..jepa.diagnostics import LinearProbes, covariance, labels
from ..jepa.training import backbone
from .readability import decomposition, inspect
from .signals import _data, advance, build, horizons, lags


def snapshots(plan, stage, name):
    return ["last"]


def controls(plan):
    return ["persist", "exact"]


def particular(t, k, drive, nu=2.3):
    """Supplied off-resonance response, known stiffness and external drive."""
    if (k <= 0).any() or ((k - nu**2).abs() < 1e-6).any():
        raise ValueError("requires positive stiffness away from resonance")
    a, b = drive.split(1, dim=1)
    c, s = (nu * t).cos(), (nu * t).sin()
    q = k.sqrt() * (a * c - b * s) / (k - nu**2)
    p = -nu * (a * s + b * c) / (k - nu**2)
    return torch.stack((q, p), -1)


def _initial(plan, row, compensate):
    z, k, drive = (decode_array(row[key]) for key in ("start", "k", "drive"))
    t = torch.arange(row["steps"] + 1, dtype=z.dtype) * plan["clock"]["dt"]
    correction = particular(t, k, drive) if compensate else z.new_zeros(len(z), len(t), 2)
    return z, k, drive, t, correction


@torch.no_grad()
def direct(plan, name, model, row, compensate):
    z, k, _, t, correction = _initial(plan, row, compensate)
    x = torch.cat([z - correction[:, 0], k], -1)
    output = {}
    if model is None:
        if name not in ("persist", "exact"):
            raise ValueError("missing learned flow")
        speed = k.sqrt() if name == "exact" else torch.zeros_like(k)
        pred = rotate(x[:, None, :2], speed[:, None] * t[None, :, None])
    else:
        y, codes = advance(backbone(model), x, plan["clock"]["dt"], row["steps"])
        pred = y[..., :2]
        output["k"] = encode_array(y[..., 2])
        if codes is not None:
            output["flow"] = encode_array(codes)
        if isinstance(model, Predictive):
            output["head"] = encode_array(model.predict((x,), lags(plan, name)))
    output["path"] = encode_array(torch.cat([z[:, None], (pred + correction)[:, 1:]], 1))
    return output


@torch.no_grad()
def predict(plan, name, model, data, development):
    forecasts = {key: direct(plan, name, model, value, False) for key, value in data.items()}
    forecasts["corrected"] = direct(plan, name, model, data["forced"], True)
    if model is not None and name != "rotation":
        # Keep this small readout tape with ignored predictions only. It excludes the flow
        # and predictor so the grading step cannot use it to modify a forecast.
        net = backbone(model)
        modules = {"encoder": net.encoder, "decoder": net.decoder}
        if isinstance(model, Predictive) and model.target is not None:
            modules["target"] = model.target
        forecasts["readout"] = {
            k: {n: encode_array(v) for n, v in block.state_dict().items()}
            for k, block in modules.items()
        }
    return forecasts


def _offline(plan, name, tape, dev):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = build(plan, name).eval().requires_grad_(False)
    net = backbone(model)
    for key, weights in tape.items():
        if key not in ("encoder", "decoder", "target"):
            raise ValueError("readout tape must exclude dynamics")
        block = model.target if key == "target" else getattr(net, key)
        block.load_state_dict({k: decode_array(v) for k, v in weights.items()})
    train, _ = _data(dev["train"])
    probe = LinearProbes(net.encoder(train), labels(train[:, :2], train[:, 2:]))
    return model, probe, train.mean(0)


def _errors(path, truth, k, drive, t, h):
    metrics = accuracy(path, truth)
    metrics.update(phase(path, truth, h))
    r = path.norm(dim=-1)
    target = truth.norm(dim=-1)
    e = k.sqrt() * r.square() / 2
    a, b = drive.split(1, dim=1)
    power = k.sqrt() * path[..., 1] * (a * (t * 2.3).cos() - b * (t * 2.3).sin())
    work = (0.5 * h * (power[:, :-1] + power[:, 1:])).cumsum(1)
    metrics.update(
        amplitude_ratio=r[:, -1] / target[:, -1].clamp_min(1e-10),
        amplitude_mae=(r[:, 1:] - target[:, 1:]).abs().mean(1),
        work_balance=(e[:, 1:] - e[:, :1] - work).abs().mean(1),
        state_mse_8=(path[:, 1:9] - truth[:, 1:9]).square().mean((1, 2)),
    )
    if not drive.any():
        metrics["energy_drift"] = drift(e)
    return metrics


def _skill(pred, y, persistence, prefix, steps):
    error = distance(pred, y)
    baseline = distance(persistence, y)

    def relative(a, b):
        return torch.where(b > 1e-12, 1 - a / b.clamp_min(1e-12), torch.nan)

    out = {prefix + "_skill": relative(error.sum(1), baseline.sum(1))}
    for j, h in enumerate(steps):
        out[f"{prefix}_skill_{h}"] = relative(error[:, j], baseline[:, j])
        out[f"{prefix}_error_{h}"] = error[:, j]
        out[f"{prefix}_persistence_{h}"] = baseline[:, j]
    return out


@torch.no_grad()
def _latent(plan, name, offline, row, truth, correction, k, path):
    model, probe, origin = offline
    net = backbone(model)
    code = decode_array(row["flow"])
    y = torch.cat([truth - correction, k[:, None].expand(-1, truth.shape[1], -1)], -1)
    target = net.encoder(y)
    z = code[:, 0]
    if not torch.allclose(z, target[:, 0], rtol=0, atol=1e-12):
        raise ValueError("wrong initial code")
    reconstruction = net.decoder(target)[..., :2] + correction
    results = inspect(net, y[:, 0], z, origin)
    results.update(probe.measure(z, labels(y[:, 0, :2], k)))
    for end in (1, 8, path.shape[1] - 1):
        results.update(decomposition(path, reconstruction, truth, end))
    results["k_mae"] = (decode_array(row["k"])[:, 1:] - k).abs().mean(1)
    hs = plan["clock"]["targets"]
    results.update(
        _skill(code[:, hs], target[:, hs], z[:, None].expand_as(target[:, hs]), "flow", hs)
    )
    if isinstance(model, Predictive):
        future = horizons(plan, name)

        def encode(v):
            return model.targets((v,), v if model.config.mode == "observable" else None)

        labels_y = encode(y[:, future])
        results.update(
            _skill(
                decode_array(row["head"]),
                labels_y,
                encode(y[:, :1]).expand_as(labels_y),
                "head",
                future,
            )
        )
    return results, covariance(z, 4)


@torch.no_grad()
def observe(plan, name, snapshot, data, reference, outputs, dev):
    offline = _offline(plan, name, outputs["readout"], dev) if "readout" in outputs else None
    for panel in [*plan["panels"], "corrected"]:
        source = "forced" if panel == "corrected" else panel
        spec, ref = data[source], reference[source]
        _, k, drive, t, shift = _initial(plan, spec, panel == "corrected")
        truth = decode_array(ref["states"])
        path = decode_array(outputs[panel]["path"])
        measures = _errors(path, truth, k, drive, t, plan["clock"]["dt"])
        covariance_record = None
        if offline:
            latent, covariance_record = _latent(
                plan, name, offline, outputs[panel], truth, shift, k, path
            )
            measures.update(latent)
        values = {m: v.tolist() for m, v in measures.items()}
        for i in range(len(truth)):
            yield {
                "arm": name,
                "panel": panel,
                "group": ref["groups"][i // 4],
                "stratum": str(round(float(k[i, 0]) * 100)),
                "view": i % 4,
                "metrics": {
                    m: (v[i] if math.isfinite(v[i]) else None) for m, v in values.items()
                },
                **({"covariance": covariance_record} if i == 0 and offline else {}),
            }


def diagnostics(rows, output):
    spectra = [
        {"seed": r["seed"], "panel": r["panel"], "arm": r["arm"], **r["covariance"]}
        for r in rows
        if "covariance" in r
    ]
    publish(output / "spectra.json.gz", spectra)
    return {
        "collapsed": sum(s["collapsed"] for s in spectra),
        "phase_blind": sum(s["phase_blind"] for s in spectra),
        "spectra": len(spectra),
        "max_closure": max(
            v for r in rows for k, v in r["metrics"].items() if k.startswith("closure_")
        ),
    }


def contrasts(plan, stage):
    end = plan["stages"][stage].get("horizon", plan["clock"]["horizon"])
    primary = [("matched", b) for b in ("base", "detached", "shuffled", "observable")]
    checks = [
        ("reconstruct", "base"),
        ("joint", "reconstruct"),
        ("predict", "base"),
        ("matched", "predict"),
        ("propagate", "matched"),
        ("near", "matched"),
        ("far", "matched"),
        ("extended", "base"),
        ("rotation", "base"),
        ("exact", "base"),
        ("base", "persist"),
    ]
    for panel in [*plan["panels"], "corrected"]:
        for a, b in primary + checks:
            for metric in ("state_nrmse", "circular_mse", "amplitude_mae"):
                test = panel == "joint" and (a, b) in primary and metric != "amplitude_mae"
                yield panel, a, b, metric, False, "primary" if test else "diagnostic"
            if a in ("rotation", "exact") or b == "persist":
                continue
            for metric in (
                f"reconstruction_{end}",
                f"propagation_{end}",
                f"cross_{end}",
                "probe_phase_chord",
                "decoder_phase_chord",
            ):
                test = (
                    panel == "joint"
                    and a == "reconstruct"
                    and metric == f"reconstruction_{end}"
                )
                yield panel, a, b, metric, False, "primary" if test else "diagnostic"
