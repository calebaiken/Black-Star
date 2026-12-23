"""Open an existing trusted local scientific stage whose tensor values match the archive."""

from pathlib import Path

from ..composition.score import Locked
from ..geometry.records import read, require_hash
from .design import Run, Study
from .run import stable


def restored(root: Path, name: str, stage: str = "confirm") -> Locked:
    """Check data, run, checkpoint files and estimated weights before post-fit use.

    Accept a strict uninterrupted replay under its own local file hashes.
    Loading pickled checkpoints remains limited to local runs you trust.
    """
    if stage not in ("pilot", "confirm"):
        raise ValueError("expected a registered pilot or confirmation")
    study = Study(name, root / name)
    path = study.root / stage
    run = Run(study, stage)
    locked = Locked(run, path / "training", path / "lock")
    archive = study.archive / stage / "lock"
    rows = read(archive / "training.json.gz")
    require_hash(rows, read(archive / "lock.json")["training_sha256"], "archived fits")
    if stable(list(locked.fits.values())) != stable(rows):
        raise ValueError("frozen fit values changed")
    return locked
