from collections import Counter

import pytest
import torch

from blackstar.academy_ii.followup.design import settings
from blackstar.academy_ii.followup.train import make_task, mask, restore, run
from blackstar.academy_ii.train import build
from blackstar.academy_ii.train import make_task as original
from blackstar.generalization.train import digest_weights
from blackstar.nano import T, prompt_ids
from blackstar.training import load


def test_paired_order_and_policy():
    config = settings()
    tasks = {}
    for arm in config["followup"]["orders"]:
        for name, profile in config["followup"]["profiles"].items():
            task, budget = make_task(config, f"small_{arm}_{name}", 11)
            assert budget.lr == profile["lr"] and budget.schedule == profile["schedule"]
            assert task.metadata["planned_tokens"] == 22400
            tasks[arm, name] = task.plan
    assert len(set(tasks.values())) == 4
    assert all(Counter(x) == Counter(tasks["shuffle", "flat"]) for x in tasks.values())
    assert all(tasks[arm, profile] == tasks[arm, "flat"] for arm, profile in tasks)
    old, old_budget = original(config, "nano_strict", 7)
    new, new_budget = make_task(config, "nano_strict_cosine", 7)
    assert old_budget == new_budget and old.plan == new.plan
    with pytest.raises(ValueError, match="unregistered"):
        make_task(config, "small_shuffle_flat", 12)


def test_mask_preserves_alignment_and_training_streams():
    cfg = settings()
    raw = torch.tensor(prompt_ids("diff 134*y**8+3") + [T.PAD])
    assert torch.equal(
        mask(raw, "reader_classes"), torch.tensor(prompt_ids("diff 000*x**0+0") + [T.PAD])
    )
    assert T.decode(mask(raw, "reader_digits")[1:-2]) == "diff 000*y**0+0"
    assert T.decode(raw[1:-2]) == "diff 134*y**8+3"
    with pytest.raises(ValueError):
        mask(raw, "reader_mystery")
    varied, _ = make_task(cfg, "reader_varied", 10)
    for name in ["reader_digits", "reader_classes"]:
        task, _ = make_task(cfg, name, 10)
        assert task.selection == varied.selection and task.plan == varied.plan
        assert torch.equal(task.y, varied.y)
        assert torch.equal(task.x, mask(varied.x, name))
        assert torch.equal(task.vx, mask(varied.vx, name))


def test_only_nuisance_stream_changes():
    cfg = settings()
    baseline, budget = make_task(cfg, "units_original", 7)
    task, _ = make_task(cfg, "units_crossed", 7)
    assert baseline.plan == task.plan
    assert all(torch.equal(a, b) for a, b in zip(baseline.data[0], task.data[0]))
    seen = Counter()
    visits = {"exposure": {}}
    for step, (product, decrement) in enumerate(baseline.plan, 1):
        p, d = task.sample(step, budget, visits)
        assert product == p
        assert [i % 320 for i in d] == list(decrement)
        x, y = task.data[1]
        old, labels = baseline.data[1]
        assert torch.equal(old[list(decrement)][:, [0, 1, 3]], x[d][:, [0, 1, 3]])
        assert torch.equal(labels[list(decrement)], y[d])
        seen.update((i % 320, int(x[i, 2])) for i in d)
    assert seen == {(i, z): 5 for i in range(320) for z in (-3, 0, 3)}


@pytest.mark.parametrize(
    "name", ["reader_digits", "reader_classes", "units_crossed", "small_replay_flat"]
)
def test_gradients_and_resume(name, tmp_path):
    cfg = settings()
    task, plan = make_task(cfg, name, 8, smoke=True)
    model = build(task.metadata["method"], cfg)
    loss, _ = task.loss(model, task.sample(1, plan, {"exposure": {}}))
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert any(p.grad.abs().max() > 0 for p in model.parameters())
    full = run(tmp_path / "full", name, 8, smoke=True)
    dest = tmp_path / "resume"
    run(dest, name, 8, smoke=True, stop_at=1)
    with pytest.raises(ValueError, match="mismatch"):
        run(dest, name, 9, smoke=True, resume=True)
    done = run(dest, name, 8, smoke=True, resume=True)
    assert done["curve"] == full["curve"]
    for part in ("best", "last"):
        model, record = restore(dest / f"{part}.pt")
        assert record["step"] == 3
        assert digest_weights(model) == full["checkpoints"][part]["weights_sha256"]
    with pytest.raises(FileExistsError):
        run(dest, name, 8, smoke=True, resume=True)
    changed = load(dest / "last.pt")
    changed["log"]["meta"]["settings"]["lr"] *= 2
    torch.save(changed, tmp_path / "altered.pt")
    with pytest.raises(ValueError, match="incompatible"):
        restore(tmp_path / "altered.pt")


def test_fitting_has_no_panel_imports_or_file_reads():
    import subprocess
    import sys

    script = """
import sys
from pathlib import Path

def guard(event, args):
    if event != 'open' or not isinstance(args[0],str):
        return
    name = Path(args[0]).name
    if name.startswith(('panel.', 'panel_', 'predictions.', 'scores.')):
        raise AssertionError('read evaluation data during task construction')

sys.addaudithook(guard)
from blackstar.academy_ii.followup.train import make_task, settings

for name in ('small_shuffle_flat', 'reader_digits', 'units_crossed'):
    task, cfg = make_task(settings(),name,7)
    task.sample(1,cfg,{'exposure':{}})
for name in ('holdout', 'evaluate', 'followup.panels', 'followup.inference', 'followup.score'):
    assert 'blackstar.academy_ii.'+name not in sys.modules
assert 'examples.academy_followup_holdouts' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)
