"""Full-batch local fits. Reconstruct each schedule from step, seed and immutable inputs."""

from dataclasses import dataclass
from time import process_time

import torch
from torch import Tensor, nn

from ..discovery import storage
from ..generalization.partition import sha
from ..generalization.train import digest_weights
from ..jepa.auxiliary import Auxiliary, Predictive, attach
from .model import Router, objective
from .state import ACTIONS, DIM, batch, observe

ARMS = (
    "metis",
    "logistic",
    "mlp",
    "raw",
    "constant",
    "no_id",
    "additive",
    "no_cost",
    "shuffled",
    "semantic",
    "new_id",
    "new_semantic",
    "adapters",
    "heads",
    "joint",
    "pretrain",
    "frozen",
    "permuted",
    "unrelated",
    "half",
)
AUX = ("jepa_joint", "jepa_observable", "jepa_detached", "jepa_shuffled")
TRANSFER = ("pretrain", "frozen", "permuted", "unrelated")
JOINT = ("adapters", "heads", "joint")
NEW = {"proof": "beam_bag", "clock": "ridge"}


@dataclass(frozen=True)
class Data:
    x: Tensor
    ids: Tensor
    valid: Tensor
    y: Tensor
    cost: Tensor
    future: Tensor | None = None

    def fingerprint(self):
        return sha(
            [
                a.tolist() if a is not None else None
                for a in (self.x, self.ids, self.valid, self.y, self.cost, self.future)
            ]
        )


def dataset(domain, cases, records, auxiliary=False):
    x, ids, valid = batch([observe(c[0]) for c in cases])

    def values(k):
        rows = [[r["outcomes"][a].get(k) for a in ACTIONS[domain]] for r in records]
        if any(v is None for row in rows for v in row):
            raise ValueError("recover missing labels before benchmark fitting")
        return torch.tensor(rows, dtype=torch.float32)

    future = None
    if auxiliary and domain == "clock":
        future = batch([observe(c[1].future) for c in cases])[0][:, None, :]
    return Data(x, ids, valid, values("success"), values("cost"), future)


class Independent(nn.Module):
    def __init__(self, n, linear, width):
        super().__init__()
        self.net = (
            nn.Linear(DIM, n)
            if linear
            else nn.Sequential(nn.Linear(DIM, width), nn.Tanh(), nn.Linear(width, n))
        )

    def forward(self, x, ids, domain):
        logits = self.net(x)
        return logits, torch.zeros_like(logits)


def build(domain, arm, seed, width):
    torch.manual_seed(seed)
    if arm in ("logistic", "mlp"):
        return Independent(len(ACTIONS[domain]), arm == "logistic", width)
    if arm not in (*ARMS, *AUX):
        raise ValueError("unknown arm")
    model = Router(
        width,
        representation="semantic"
        if arm.endswith("semantic")
        else "none"
        if arm == "no_id"
        else "id",
        product=arm != "additive",
        private={"adapters": "adapter", "heads": "head"}.get(arm, "none"),
    )
    if arm in AUX:
        if domain != "clock":
            raise ValueError("no future target for proofs")
        return attach(
            model,
            lambda m: m.encoder,
            Auxiliary(0.1, arm[5:]),
            dim=width,
            observed=DIM,
            seed=seed,
        )
    return model


def view(x, arm):
    if arm == "constant":
        return torch.zeros_like(x)
    if arm == "raw":
        return nn.functional.pad(x[:, :6], (0, DIM - 6))
    return x


def treatment(data, domain, arm, seed):
    x, y, c, valid = data.x, data.y, data.cost, data.valid.clone()
    gen = torch.Generator().manual_seed(seed)
    if arm in ("new_id", "new_semantic"):
        valid[:, ACTIONS[domain].index(NEW[domain])] = False
    if arm in ("permuted", "shuffled"):
        offset = int(torch.randint(1, len(x), (1,), generator=gen))
        y, c = y.roll(offset, 0), c.roll(offset, 0)
    if arm == "unrelated":
        x = torch.randn(x.shape, generator=gen).tanh()
        w = torch.randn((DIM, y.shape[1]), generator=gen)
        y = (x @ w > 0).float()
        c = (x @ w.flip(0)).sigmoid()
    return Data(view(x, arm), data.ids, valid, y, c, data.future)


@torch.no_grad()
def validation(model, data, domain):
    logits, _ = model(data.x, data.ids, domain)
    pred = logits.sigmoid()
    return {
        "brier": float((pred - data.y).square().mean()),
        "success": float(data.y.gather(1, pred.argmax(1, keepdim=True)).mean()),
    }


def fit(db, train, development, target, arm, seed, updates, width=32, stop=None, require=False):
    if updates < 2 or updates % 2 or (stop is not None and not 1 <= stop <= updates):
        raise ValueError("need two equal phases")
    source = "proof" if target == "clock" else "clock"
    key = f"{target}/{arm}/{seed}"
    active = [target, source] if arm in (*TRANSFER, *JOINT) else [target]
    binding = sha(["metis-v1", key, width, updates, [train[d].fingerprint() for d in active]])
    model = build(target, arm, seed, width)
    opt = torch.optim.Adam(model.parameters(), lr=0.02 if arm == "logistic" else 0.006)
    done = storage.load(db, key, binding, model, opt, required=require)
    end = updates // 2 if arm == "half" else updates
    if require and done != end:
        raise ValueError("incomplete checkpoint")
    prepared = {
        d: treatment(train[d], d, "metis" if arm in TRANSFER and d == target else arm, seed)
        for d in active
    }
    cpu = 0.0
    if done:
        cpu = storage.get(db, f"history/{key}/{done}")["cpu"]
    start = process_time()
    half = updates // 2
    for step in range(done, min(end, stop or end)):
        pre = step < half
        d = source if (arm in TRANSFER and pre) or (arm in JOINT and step % 2 == 0) else target
        block = prepared[d]
        opt.zero_grad(set_to_none=True)
        logits, cost = model(block.x, block.ids, d)
        beta = 0 if arm in ("no_cost", "mlp", "logistic") else 0.25
        loss = objective(logits, cost, block.y, block.cost, block.valid, beta)
        if isinstance(model, Predictive):
            kwargs = {}
            if arm == "jepa_observable":
                kwargs["observations"] = block.future
            if arm == "jepa_shuffled":
                kwargs["shuffle"] = torch.arange(len(block.x)).roll(1)
            loss = loss + model.config.weight * model.loss(
                (block.x,), torch.tensor([0.15]), (block.future,), **kwargs
            )
        if arm == "frozen" and not pre:
            model.encoder.requires_grad_(False)
        loss.backward()
        if isinstance(model, Predictive):
            model.clip_gradients(2)
        else:
            nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        if isinstance(model, Predictive):
            model.update_target()
        if step + 1 in (half, end, stop):
            meta = {
                "cpu": cpu + process_time() - start,
                "weights": digest_weights(model),
                "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            }
            if arm in TRANSFER:
                meta["source"] = validation(model, development[source], source)
            storage.save(db, key, step + 1, model, opt, binding, meta, mid=step + 1 == half)
    receipts = [storage.get(db, f"history/{key}/{n}") for n in (half, end)]
    return (model.backbone if isinstance(model, Predictive) else model).eval(), receipts
