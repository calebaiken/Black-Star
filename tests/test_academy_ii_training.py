import gzip
import json
import random
from collections import Counter
from dataclasses import replace

import pytest
import torch

from blackstar.academy_ii.components import primitives
from blackstar.academy_ii.config import RECORDS, read, settings
from blackstar.academy_ii.data import development
from blackstar.academy_ii.decoders import DecoderTask, supervision
from blackstar.academy_ii.problems import FAMILIES
from blackstar.academy_ii.schedule import ORDERS, bank, manifest, plans, verify_plan
from blackstar.academy_ii.train import make_task, restore, run
from blackstar.generalization.partition import sha
from blackstar.generalization.train import digest_weights
from blackstar.nano import T, prompt_ids
from blackstar.training import Settings, load


@pytest.fixture(scope="module")
def train():
    return [r for r in development() if r.split == "train"]


@pytest.mark.parametrize("seed", [7, 8, 9])
def test_all_plans_match_exactly(train, seed):
    banks = json.loads(gzip.decompress((RECORDS / "batches.json.gz").read_bytes()))
    state = random.getstate()
    a = plans(train, seed, frozen=banks[str(seed)])
    assert a == plans(train, seed)
    assert random.getstate() == state
    assert manifest(train, seed) == read(RECORDS / "exposure.json")[seed - 7]
    assert sha(banks) == read(RECORDS / "budget.json")["banks_sha256"]
    assert a["shuffle"] != plans(train, seed + 1)["shuffle"]
    assert len({a[k] for k in ORDERS}) == 4
    for method in ORDERS:
        assert Counter(a[method]) == Counter(bank(train, seed))
        assert all(len({train[i].family for i in b}) == 1 for b in a[method])
        for family in FAMILIES:
            assert [b for b in a[method] if train[b[0]].family == family] == [
                b for b in a["shuffle"] if train[b[0]].family == family
            ]
    for method in ("strict", "reverse", "replay"):
        seq = [train[b[0]].family for b in a[method]]
        if method == "replay":
            assert set(seq[:75]) == {"add"}
            assert Counter(seq[75:175]) == {"add": 15, "linear": 85}
            assert Counter(seq[175:]) == {"add": 10, "linear": 15, "power": 100}
        else:
            assert seq == [
                f
                for f in (FAMILIES if method == "strict" else FAMILIES[::-1])
                for _ in range(100)
            ]
    assert Counter(i for b in a["heterogeneous"] for i in b) == dict.fromkeys(range(480), 10)
    assert all(len({train[i].family for i in b}) == 3 for b in a["heterogeneous"])


def test_training_leaks_and_batch_edits(train):
    fake = replace(train[0], split="validation")
    with pytest.raises(ValueError):
        bank([fake] + train[1:], 7)
    with pytest.raises(ValueError):
        supervision(fake, "shuffle", 7, 0)
    with pytest.raises(ValueError):
        DecoderTask(
            [*development(), replace(train[0], split="blind")],
            {"method": "small_shuffle"},
            Settings(),
        )
    reference = bank(train, 7)
    for b in [
        (-1, *reference[0][1:]),
        (480, *reference[0][1:]),
        reference[2],
        reference[0][::-1],
    ]:
        with pytest.raises(ValueError):
            verify_plan(train, [b, *reference[1:]], reference)
    with pytest.raises(ValueError):
        plans(train, 7, frozen=bank(train, 8))
    for steps in (0, 1, 301):
        with pytest.raises(ValueError):
            bank(train, 7, steps=steps)


def test_token_exposure_and_causal_masks(train):
    results = {}
    for method in [*ORDERS, *settings()["small_controls"]]:
        task, cfg = make_task(settings(), "small_" + method, 7)
        indices = torch.tensor(task.batches)
        results[method] = int((task.y[indices] != -100).sum()), int(task.primary[indices].sum())
        for i, b in enumerate(task.batches):
            for index, pos in zip(task.plan[i], b):
                assert task.x[pos, 0] == T.BOS
                assert (task.y[pos, : len(prompt_ids(train[index].prompt)) - 1] == -100).all()
        assert cfg.accumulate == 1 and cfg.steps == 300
    for method in (*ORDERS, "heterogeneous", "syntax_mix"):
        assert results[method] == (22400, 22400)
    assert results["trace_updates"] == (92030, 22400)
    assert results["trace_tokens"] == (22400, 12800)
    assert results["answer_mask"] == (12800, 12800)
    for r in train[::9]:
        x, y, _ = supervision(r, "trace_tokens", 9, 1)
        _, masked, _ = supervision(r, "answer_mask", 9, 1)
        assert y[: len(masked)] == masked
        assert x[len(masked)] == T.EOS


def test_smoke_and_resume(tmp_path):
    out = tmp_path / "restart"
    expected = run(tmp_path / "direct", "small_trace_tokens", 7, smoke=True)
    run(out, "small_trace_tokens", 7, smoke=True, stop_at=2)
    with pytest.raises(ValueError, match="mismatch"):
        run(out, "small_reverse", 7, smoke=True, resume=True)
    resumed = run(out, "small_trace_tokens", 7, smoke=True, resume=True)
    for key in ("last", "best"):
        model, log = restore(out / (key + ".pt"))
        assert log["step"] == 3
        assert digest_weights(model) == expected["checkpoints"][key]["weights_sha256"]
    assert resumed["curve"] == expected["curve"]
    with pytest.raises(FileExistsError):
        run(out, "small_trace_tokens", 7, smoke=True)
    with pytest.raises(FileExistsError):
        run(out, "small_trace_tokens", 7, smoke=True, resume=True)
    state = load(out / "last.pt")
    state["log"]["meta"]["task"]["tokenizer"] = "unknown"
    torch.save(state, tmp_path / "foreign.pt")
    with pytest.raises(ValueError):
        restore(tmp_path / "foreign.pt")


def test_initialization_and_actual_exposure(tmp_path):
    logs = [run(tmp_path / m, "small_" + m, 8, smoke=True) for m in ORDERS]
    assert len({r["meta"]["task"]["initial_sha256"] for r in logs}) == 1
    assert (
        len({(r["supervised_tokens"], r["exposure_sha256"], r["lr_sha256"]) for r in logs}) == 1
    )
    assert all(r["step"] == 3 and r["presentations"] == 48 for r in logs)
    assert all(r["peak_process_bytes"] > 0 and r["training_seconds"] > 0 for r in logs)


@pytest.mark.parametrize(
    "method", ["nano_shuffle", "rotary_shuffle", "reader", "reader_varied", "units", "mlp"]
)
def test_remaining_fits(tmp_path, method):
    fit = run(tmp_path / method, method, 7, smoke=True)
    assert fit["step"] == 3
    assert fit["presentations"] == (96 if method in ("units", "mlp") else 48)
    model, _ = restore(tmp_path / method / "last.pt")
    assert all(p.isfinite().all() for p in model.parameters())


def test_standalone_operator_domain():
    for kind in ("product", "decrement"):
        data = primitives(23020, kind)
        assert len(data) == 320
        for (u, v, z, bias), label in data:
            assert abs(u) <= 32 and 2 <= v <= 6 and abs(z) <= 3 and bias == 1
            assert label == (u * v if kind == "product" else v - 1)
            assert abs(label) < 220
    for method in ("genesis", "proto", "other"):
        with pytest.raises(ValueError):
            make_task(settings(), method, 7)
