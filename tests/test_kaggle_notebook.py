"""Runs the whole notebook from the real bundle, on synthetic images with the stand-in model."""
import subprocess
import sys
import zipfile

import pytest

from conftest import ROOT

nbformat = pytest.importorskip("nbformat")
torch = pytest.importorskip("torch")
from boxtrust import code_version  # noqa: E402
from boxtrust.inference.records import read_records  # noqa: E402
from fake_maira2 import make_fake_maira2  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from build_kaggle_bundle import build  # noqa: E402


def test_bundle_is_complete_and_works_on_its_own(tmp_path):
    with zipfile.ZipFile(build(tmp_path / "b.zip")) as bundle:
        names = bundle.namelist()
        bundle.extractall(tmp_path / "b")
    assert "configs/pilot.yaml" in names
    assert all(n.startswith(("src/boxtrust/", "configs/")) and n.endswith((".py", ".yaml")) for n in names)
    command = "import sys; sys.path.insert(0, 'src'); import boxtrust; print(boxtrust.code_version())"
    result = subprocess.run([sys.executable, "-c", command], cwd=tmp_path / "b", capture_output=True, text=True,
                            check=True)
    assert result.stdout.strip() == code_version()


def test_whole_notebook(kaggle, config, monkeypatch, tmp_path):
    with zipfile.ZipFile(build(tmp_path / "b.zip")) as bundle:
        bundle.extractall(kaggle / "input" / "datasets" / "someone" / "boxtrust-bundle")
    monkeypatch.setattr(sys, "path", list(sys.path))  # the notebook adds the bundle to sys.path
    monkeypatch.setenv("HF_HOME", "")
    shown = []
    scope = {"display": shown.append, "model": make_fake_maira2(config.model), "torch": torch}
    for cell in nbformat.read(ROOT / "notebooks" / "01_maira2_pilot.ipynb", as_version=4).cells:
        if cell.cell_type != "code" or {"install", "load"} & set(cell.metadata.get("tags", [])):
            continue
        source = cell.source.replace("/kaggle/", f"{kaggle.as_posix()}/")
        exec(compile(source, cell["id"], "exec"), scope)

    records = read_records(kaggle / "working" / "maira2_records.jsonl")
    assert len(records) == len(scope["sample"]) > 0 and all(r["ok"] for r in records)
    assert set(scope["claims"]["finding"]) == {"Pleural effusion", "Cardiomegaly"} and len(shown) >= 8
    assert {p.name for p in (kaggle / "working").iterdir()} == {
        "maira2_records.jsonl", "claims.csv", "pilot_image_ids.csv", "reader_agreement.csv", "sentences_to_check.csv"}
