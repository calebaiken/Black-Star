"""Blind archives stay external even when the wheel and sources live apart."""

import pytest

from blackstar.academy_ii.audit import blind_rows
from blackstar.academy_ii.evaluate import external


@pytest.fixture
def unpacked(tmp_path):
    root = tmp_path / "release"
    (root / "configs").mkdir(parents=True)
    (root / "pyproject.toml").touch()
    (root / "configs" / "academy_ii.json").touch()
    return root


def refused(folder):
    with pytest.raises(ValueError, match="outside any checkout"):
        external(folder)
    with pytest.raises(ValueError, match="external blind archive"):
        blind_rows(folder, {})
    assert not (folder / "blind.jsonl").exists()


def test_extracted_project_without_git_metadata(unpacked, monkeypatch):
    monkeypatch.chdir(unpacked.parent)
    refused(unpacked)
    refused(unpacked.relative_to(unpacked.parent) / "runs" / "new")


@pytest.mark.parametrize("worktree", [False, True])
def test_blind_reader_also_rejects_other_checkouts(tmp_path, worktree):
    git = tmp_path / "other" / ".git"
    git.parent.mkdir()
    if worktree:
        git.touch()
    else:
        git.mkdir()
        (git / "HEAD").touch()
    refused(git.parent / "private")


def test_alias_to_extracted_project(unpacked):
    alias = unpacked.parent / "alias"
    try:
        alias.symlink_to(unpacked, target_is_directory=True)
    except OSError:
        pytest.skip("This account cannot create directory symlinks")
    refused(alias / "runs")


def test_separate_folder_with_unrelated_metadata(unpacked):
    sibling = unpacked.with_name("release-private")
    sibling.mkdir()
    (sibling / "pyproject.toml").touch()
    assert external(sibling) == sibling.resolve()
    with pytest.raises(FileNotFoundError):
        blind_rows(sibling, {})
