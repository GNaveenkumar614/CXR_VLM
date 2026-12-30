"""Runs the whole notebook on synthetic images with the stand-in model, cloning the code from a local repository."""
import shutil
import subprocess

import pytest

from conftest import ROOT

nbformat = pytest.importorskip("nbformat")
torch = pytest.importorskip("torch")
from boxtrust.inference.records import read_records  # noqa: E402
from fake_maira2 import make_fake_maira2  # noqa: E402

NOTEBOOK = nbformat.read(ROOT / "notebooks" / "01_maira2_pilot.ipynb", as_version=4)
REPO = "https://github.com/GNaveenkumar614/CXR_VLM.git"


def test_notebook_is_committed_without_outputs():
    """Its figures show competition images, which may not be published."""
    assert not any(cell.get("outputs") for cell in NOTEBOOK.cells)


@pytest.fixture
def local_repo(tmp_path):
    """The current code as a git repository, so the test needs no network and covers unpushed changes."""
    repo = tmp_path / "repo"
    for folder in ("src", "configs"):
        shutil.copytree(ROOT / folder, repo / folder, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    for command in (["init", "-q", "-b", "main"], ["add", "."],
                    ["-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "test"]):
        subprocess.run(["git", *command], cwd=repo, check=True, capture_output=True)
    return repo


def test_whole_notebook(kaggle, config, monkeypatch, local_repo):
    monkeypatch.setenv("HF_HOME", "")
    shown = []
    scope = {"display": shown.append, "model": make_fake_maira2(config.model), "torch": torch}
    for cell in NOTEBOOK.cells:
        if cell.cell_type != "code" or {"install", "load"} & set(cell.metadata.get("tags", [])):
            continue
        source = (cell.source.replace("/kaggle/", f"{kaggle.as_posix()}/").replace("/tmp/", f"{kaggle.as_posix()}/tmp/")
                  .replace(REPO, local_repo.as_posix()))
        exec(compile(source, cell["id"], "exec"), scope)

    assert (kaggle / "tmp" / "CXR_VLM" / "src" / "boxtrust").is_dir()
    records = read_records(kaggle / "working" / "maira2_records.jsonl")
    assert len(records) == len(scope["sample"]) > 0 and all(r["ok"] for r in records)
    assert set(scope["claims"]["finding"]) == {"Pleural effusion", "Cardiomegaly"} and len(shown) >= 8
    assert {p.name for p in (kaggle / "working").iterdir()} == {
        "maira2_records.jsonl", "claims.csv", "pilot_image_ids.csv", "reader_agreement.csv", "sentences_to_check.csv"}
