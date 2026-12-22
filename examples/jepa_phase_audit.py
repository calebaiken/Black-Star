"""Exploratory checks of frozen encoders and trajectories. See JEPA_PHASE_AUDIT.md."""

import argparse
import hashlib
from pathlib import Path

import sympy as sp
import torch
from torch import nn

from blackstar.composition.analysis import paired
from blackstar.composition.physics_data import clock_input, decode_array
from blackstar.generalization.partition import sha
from blackstar.geometry.phase import circular
from blackstar.geometry.records import publish, read, require_hash
from blackstar.jepa.design import ARMS, Study
from blackstar.jepa.harmonic import features, view
from blackstar.jepa.score import Locked
from blackstar.jepa.training import Run, backbone


def independence(w):
    """Exact column test for the two frozen FP64 affine maps, ignoring bias."""
    if (
        w.dtype != torch.float64
        or w.ndim != 2
        or not 1 <= w.size(1) <= w.size(0) <= 24
        or not torch.isfinite(w).all()
    ):
        raise ValueError("expected a finite tall or square FP64 map up to 24 rows")
    ratios = [v.as_integer_ratio() for v in w.detach().flatten().tolist()]
    # Each denominator is a power of 2, so the largest clears every entry.
    scale = max(d for _, d in ratios)
    m = sp.Matrix(*w.shape, [n * (scale // d) for n, d in ratios])
    square = m.rows == m.cols
    det = int((m if square else m.T * m).det(method="domain-ge"))
    return {
        "shape": list(w.shape),
        "scale_power": scale.bit_length() - 1,
        "gram": not square,
        "signed_hex_sha256": hashlib.sha256(hex(det).encode("ascii")).hexdigest(),
        "full_column_rank": det != 0,
        "condition_2": torch.linalg.cond(w).item() if det else None,
    }


class Inverse:
    def __init__(self, encoder):
        if (
            [type(m) for m in encoder] != [nn.Linear, nn.Tanh, nn.Linear, nn.Tanh]
            or encoder[0].out_features != encoder[2].in_features
            or encoder[2].out_features != encoder[2].in_features
        ):
            raise ValueError("expected two affine-tanh pairs with a square second matrix")
        self.first, self.second = encoder[0], encoder[2]
        self.checks = [independence(m.weight) for m in (self.first, self.second)]
        self.certified = all(c["full_column_rank"] for c in self.checks)

    @torch.no_grad()
    def recover(self, z):
        """Invert only resolved rows, without clipping into the image."""
        indices = torch.arange(len(z))
        if not self.certified:
            return indices[:0], z.new_empty(0, self.first.in_features)
        for layer in (self.second, self.first):
            ok = (z.abs() < 1).all(1)
            indices = indices[ok]
            if not len(indices):
                return indices, z.new_empty(0, self.first.in_features)
            rhs = (z[ok].atanh() - layer.bias).T
            if layer is self.second:
                solution, info = torch.linalg.solve_ex(layer.weight, rhs)
                if info.item():
                    return indices[:0], z.new_empty(0, self.first.in_features)
                z = solution.T
            else:
                z = torch.linalg.lstsq(layer.weight, rhs, driver="gels").solution.T
        finite = z.isfinite().all(1)
        return indices[finite], z[finite]

    def measure(self, codes, truth, phase):
        index, x = self.recover(codes)
        out = {
            "count": len(codes),
            "unresolved": len(codes) - len(index),
            "max_coordinate_error": (x - truth[index]).abs().max().item() if len(x) else None,
        }
        if phase:
            _, _, chord, ok = circular(x, truth[index])
            same_quadrant = (x.sign() == truth[index].sign()).all(1) & ok
            out.update(
                phase_resolved=int(ok.sum()),
                quadrant_hits=int(same_quadrant.sum()),
                max_squared_chord=chord[ok].max().item() if ok.any() else None,
            )
        return out


def split(truth, forecast, reconstructed, refined):
    """All four paths have shape [B,T,2] excluding t=0. Return one value per path."""
    if (
        truth.ndim != 3
        or truth.shape[-1] != 2
        or not truth.numel()
        or any(
            v.shape != truth.shape or v.dtype != torch.float64 or not v.isfinite().all()
            for v in (truth, forecast, reconstructed, refined)
        )
    ):
        raise ValueError("expected finite aligned FP64 planar paths")
    scale = truth.square().sum((1, 2))
    if (scale <= 1e-18).any():
        raise ValueError("unresolved reference scale")

    def mse(v):
        return v.square().sum((1, 2)) / scale

    a, b = reconstructed - truth, forecast - reconstructed
    total, recon, dynamics = mse(forecast - truth), mse(a), mse(b)
    cross = 2 * (a * b).sum((1, 2)) / scale
    torch.testing.assert_close(total, recon + dynamics + cross, atol=1e-12, rtol=1e-12)
    return {
        "total_nmse": total,
        "reconstruction_nmse": recon,
        "decoded_gap_nmse": dynamics,
        "cross": cross,
        "total_nrmse": total.sqrt(),
        "reconstruction_nrmse": recon.sqrt(),
        "decoded_gap_nrmse": dynamics.sqrt(),
        "step_halving_nrmse": mse(refined - forecast).sqrt(),
    }


@torch.no_grad()
def forecast_pair(net, x, dt, steps, archived):
    """Forecast solely from x. Require exact replay of the submitted states."""
    ordinary = net(x, dt, steps)[:, 1:, :2]
    if not torch.equal(ordinary, archived[:, 1:]):
        raise ValueError("free trajectory does not match sealed prediction")
    refined = net(x, dt / 2, steps * 2)[:, 2::2, :2]
    return ordinary, refined


@torch.no_grad()
def flow_metrics(net, paths, k, truth):
    """Post-forecast only. No feedback from the offline reconstruction to either path."""
    observed = truth[:, 1:]
    inputs = torch.cat([observed, k[:, None].expand(-1, observed.size(1), 1)], -1)
    reconstructed = net.decoder(net.encoder(inputs))[..., :2]
    forecast, refined = paths
    return {
        f"{name}_{h}": values
        for h in (1, 8, 192)
        for name, values in split(
            observed[:, :h], forecast[:, :h], reconstructed[:, :h], refined[:, :h]
        ).items()
    }


def flow_comparisons(plan, groups, rows):
    out = {}
    seeds = plan["stages"]["confirm"]["seeds"]
    strata = [row["k"] for row in rows]
    for key in groups["base", seeds[0]]:
        diff = torch.stack([groups["joint", s][key] - groups["base", s][key] for s in seeds])
        record = paired(diff.numpy(), seeds, plan["bootstrap"], higher=False, strata=strata)
        # A more negative cross term need not indicate a better model.
        del record["direction"], record["supported"]
        out[key] = record
    return out


@torch.no_grad()
def audit(archive):
    study = Study("harmonic")
    run = Run(study, "confirm")
    plan, data = run.plan, archive / study.name
    ledger = data / "sealed/confirm"
    original = study.root / "confirm"
    locked = Locked(run, data / "confirm", ledger if ledger.exists() else original)
    inputs = locked.test_data()
    reference = study.data("confirm", "reference")
    public = read(original / "evaluation/inference.json")
    summary = read(original / "evaluation/analysis.json")
    require_hash(
        {n: r["outputs_sha256"] for n, r in public.items()},
        summary["outputs_sha256"],
        "outputs",
    )
    require_hash(inputs, summary["inputs_sha256"], "inputs")
    require_hash(reference, summary["reference_sha256"], "reference")
    first = read(original / "training.json.gz")
    require_hash(first, read(original / "lock.json")["training_sha256"], "fits")
    clock = plan["clock"]
    views, dt, length = clock["views"], clock["dt"], clock["horizon"]
    if views != 4 or length != 192 or dt != 0.1:
        raise ValueError("expected the published harmonic confirmation grid")
    records, groups = [], {}
    for item in first:
        name, seed = item["name"], item["seed"]
        system, arm = name.split("-")
        tag = f"{name}-{seed}"
        spec = plan["systems"][system]
        key = spec["input"]
        model = backbone(locked.model(name, seed)).eval()
        record = locked.fits[name, seed]
        if record["backbone_final"] != item["backbone_final"]:
            raise ValueError("wrong frozen backbone")
        from_disk = read(data / "predictions-confirm" / (tag + ".json.gz"))["outputs"]
        digest = public[tag]["outputs_sha256"]
        require_hash(from_disk, digest, tag)
        raw = from_disk[str(item["snapshots"]["last"])]
        if set(raw) != set(inputs[key]):
            raise ValueError("incomplete evaluation panels")
        result = {
            "code": spec["code"],
            "arm": arm,
            "seed": seed,
            "weights": item["backbone_final"],
            "outputs": digest,
            "panels": {},
        }
        encoder = view(model)
        if system != "flow":
            inverse = Inverse(encoder)
            result["affine"] = inverse.checks
        for panel, rows in inputs[key].items():
            z, k = clock_input(rows, key)
            x = features(system, z, k)
            code = decode_array(raw[panel]["codes"]["current"])
            if not torch.equal(encoder(x), code):
                raise ValueError("codes do not match frozen backbone")
            if system == "flow":
                paths = forecast_pair(model, x, dt, length, decode_array(raw[panel]["path"]))
                stats = flow_metrics(model, paths, k, decode_array(reference[key][panel]))
                means = {n: t.view(len(rows), views).mean(1) for n, t in stats.items()}
                values = {n: t.mean().item() for n, t in means.items()}
                if panel == spec["primary"]:
                    groups[arm, seed] = means
            else:
                values = inverse.measure(code, x, phase=system == "harmonic")
                if system == "rate":
                    opposite = encoder(features(system, -z, k))
                    values["antipodes_equal"] = int(
                        ((code == opposite).all(1) & (z.norm(dim=1) > 0)).sum()
                    )
            result["panels"][panel] = values
        records.append(result)
    expected = {
        (s["code"], a, i) for s in plan["systems"].values() for a in ARMS for i in locked.seeds
    }
    if (
        len(records) != len(expected)
        or {(r["code"], r["arm"], r["seed"]) for r in records} != expected
    ):
        raise ValueError("incomplete frozen grid")
    return {
        "scope": "Exploratory only. Released harmonic cases, last weights, no updates.",
        "records": records,
        "h2_joint_minus_base": flow_comparisons(plan, groups, inputs["variable"]["joint"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    obj = audit(args.archive)
    publish(args.output, obj)
    print(len(obj["records"]), "frozen encoders", sha(obj))
