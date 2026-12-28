from dataclasses import replace

import pytest

from blackstar.academy_ii.followup.design import settings
from blackstar.academy_ii.followup.lock import (
    check_pairs,
    linear_control,
    preflight,
    rate_audit,
)
from blackstar.generalization.manifest import file_sha
from blackstar.training import Settings


def test_control_uses_full_rank_training_only():
    control = linear_control(settings())
    assert control["rows"] == 320 and control["rank"] == 4
    assert control["weights"] == pytest.approx([0, 1, 0, -1], abs=1e-12)
    assert control["max_train_residual"] < 1e-10


def test_rate_assignment_requires_logged_steps_and_homogeneous_families():
    cfg = Settings(steps=6, lr=0.001, schedule="constant")
    families = ["add", "linear", "power"]
    plan = [[k, k] for k in range(3) for _ in range(2)]
    actual = [cfg.lr] * cfg.steps
    assert rate_audit(actual, cfg, plan, families)["family"] == dict.fromkeys(families, 0.002)
    with pytest.raises(ValueError, match="rate"):
        rate_audit(actual, replace(cfg, schedule="cosine"))
    with pytest.raises(ValueError, match="rate"):
        rate_audit(actual[:-1], cfg)
    with pytest.raises(ValueError, match="constant"):
        rate_audit([cfg.lr + 1e-17, *actual[1:]], cfg)
    with pytest.raises(ValueError, match="mixed"):
        rate_audit(actual, cfg, [[0, 1], *plan[1:]], families)
    with pytest.raises(ValueError, match="counts"):
        rate_audit(actual, cfg, [[2, 2], *plan[1:]], families)


def test_preflight_rejects_changed_bytes_before_reading(tmp_path):
    with pytest.raises(ValueError, match="incomplete"):
        check_pairs({}, settings())
    (tmp_path / "cell").mkdir()
    path = tmp_path / "cell" / "last.pt"
    path.write_bytes(b"trusted")
    fits = {"cell": {"checkpoints": {"last": {"file_sha256": file_sha(path)}}}}
    preflight(tmp_path, fits)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed checkpoint"):
        preflight(tmp_path, fits)
