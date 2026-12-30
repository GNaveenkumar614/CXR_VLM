"""Runs every notebook cell on synthetic X-rays with a stand-in for MAIRA-2.

The stand-in uses the real Maira2 wrapper and a real Llama tokenizer with MAIRA-2-style box
tokens, but a scripted model. It therefore checks our code, not MAIRA-2 itself."""
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
torch = pytest.importorskip("torch")
nbformat = pytest.importorskip("nbformat")
transformers = pytest.importorskip("transformers")
import maira_runner as mr
import pilot_utils as pu
from test_pilot_utils import make_train, write_dicom


@pytest.fixture(scope="session")
def tokenizer():
    tok = transformers.AutoTokenizer.from_pretrained("lmsys/vicuna-7b-v1.5", use_fast=True)
    tok.add_tokens(["<obj>", "</obj>", "<box>", "</box>"] + [f"<{a}{i}>" for a in "xy" for i in range(100)])
    return tok


class FakeProcessor:
    """Same method names and signatures as the documented MAIRA-2 processor."""

    def __init__(self, tok):
        self.tok, self.next_text = tok, None

    def _inputs(self, image, text):
        assert image.mode == "RGB"
        self.next_text = text
        return {"input_ids": torch.ones(1, 7, dtype=torch.long), "pixel_values": torch.zeros(1, 3, 4, 4)}

    def format_and_preprocess_reporting_input(self, current_frontal, current_lateral, prior_frontal, indication,
                                              technique, comparison, prior_report, return_tensors, get_grounding):
        assert get_grounding and current_lateral is None and indication is None
        shade = int(np.asarray(current_frontal)[0, 0, 0]) % 3
        lead = ["<obj> There is a small right pleural effusion.<box><x5><y27><x44><y66></box></obj>",
                "<obj> The heart is enlarged.<box><x30><y40><x70><y80></box></obj>",
                "<obj> The lungs are clear.</obj>"][shade]
        return self._inputs(current_frontal, lead + "<obj> No pneumothorax.</obj>")

    def format_and_preprocess_phrase_grounding_input(self, frontal_image, phrase, return_tensors):
        box = "" if phrase.startswith("Atel") else "<box><x10><y20><x40><y60></box>"
        return self._inputs(frontal_image, f"<obj> {phrase}{box}</obj>")

    def decode(self, ids, **kw):
        return self.tok.decode(ids, **kw)

    def convert_output_to_plaintext_or_grounded_sequence(self, text):
        out = []
        for body in re.findall(r"<obj>(.*?)</obj>", text):
            b = [tuple(int(v) / 100 + .005 for v in re.findall(r"\d+", x)) for x in re.findall(r"<box>(.*?)</box>", body)]
            out.append((body.split("<box>")[0].strip(), b or None))
        return out

    def adjust_box_for_original_image_size(self, box, width, height):
        s, (x0, y0, x1, y1) = min(width, height), box
        fx, fy = (lambda x: (x * s + (width - s) / 2) / width), (lambda y: (y * s + (height - s) / 2) / height)
        return fx(x0), fy(y0), fx(x1), fy(y1)


class FakeModel:
    generation_config = types.SimpleNamespace(eos_token_id=2)

    def __init__(self, proc):
        self.proc = proc

    def generate(self, input_ids, pixel_values, max_new_tokens, **kw):
        assert kw["do_sample"] is False and pixel_values.dtype == torch.float32
        ids = self.proc.tok(self.proc.next_text, add_special_tokens=False)["input_ids"][: max_new_tokens - 1] + [2]
        logits = []
        for k, i in enumerate(ids):
            step = torch.zeros(1, len(self.proc.tok))
            step[0, i] = 8 + k % 5
            logits.append(step)
        return types.SimpleNamespace(sequences=torch.cat([input_ids, torch.tensor([ids])], 1), logits=tuple(logits))


@pytest.fixture(scope="session")
def fake_maira(tokenizer):
    proc = FakeProcessor(tokenizer)
    return mr.Maira2(FakeModel(proc), proc, "fake-revision", device="cpu", dtype=torch.float32)


def test_word_probabilities_belong_to_the_sentence(fake_maira):
    tok = fake_maira.processor.tok
    text = "<obj> There is cardiomegaly.<box><x5><y27><x44><y66></box></obj><obj> No effusion.</obj>"
    ids = tok(text, add_special_tokens=False)["input_ids"] + [2]
    probs = list(range(len(ids)))
    raw, sents, agrees = fake_maira._parse(ids, probs)
    assert agrees is True and [s["sentence"] for s in sents] == ["There is cardiomegaly.", "No effusion."]
    words = tok.convert_ids_to_tokens([ids[k] for k in sents[0]["word_probs"]])
    assert "".join(words).replace("\u2581", " ").strip() == "There is cardiomegaly."
    boxes = tok.convert_ids_to_tokens([ids[k] for k in sents[0]["box_probs"]])
    assert [b for b in boxes if b.strip("\u2581 ")] == ["<box>", "<x5>", "<y27>", "<x44>", "<y66>", "</box>"]


@pytest.fixture
def kaggle(tmp_path):
    comp = tmp_path / "input" / "vinbigdata-chest-xray-abnormalities-detection"
    (comp / "train").mkdir(parents=True)
    (tmp_path / "working").mkdir()
    train = make_train(180)
    train.to_csv(comp / "train.csv", index=False)
    rng = np.random.default_rng(1)
    for k, i in enumerate(train["image_id"].unique()):
        arr = rng.integers(0, 4000, (80, 64))
        arr[0, 0], arr[1, 1], arr[1, 2] = (k % 3) * 16 + 160, 0, 4095
        write_dicom(comp / "train" / f"{i}.dicom", arr)
    return tmp_path


def test_whole_notebook(kaggle, fake_maira, monkeypatch):
    nb = nbformat.read(HERE.parent / "01_maira2_pilot.ipynb", as_version=4)
    monkeypatch.chdir(kaggle)
    shown = []
    ns = {"display": shown.append, "maira": fake_maira, "__name__": "__main__"}
    for cell in nb.cells:
        tag = (cell.metadata.get("tags") or [""])[0]
        if cell.cell_type != "code" or tag in ("install", "load"):
            continue
        src = cell.source
        if tag.startswith("file:"):  # the notebook must carry the tested files unchanged
            assert src.split("\n", 1)[1].strip() == (HERE.parent / tag[5:]).read_text(encoding="utf-8").strip()
            continue
        src = src.replace("/kaggle/input", (kaggle / "input").as_posix()).replace("/kaggle/working", (kaggle / "working").as_posix())
        src = src.replace("PER_FINDING = 25", "PER_FINDING = 4").replace("N_NORMAL = 65", "N_NORMAL = 6")
        exec(compile(src, "cell", "exec"), ns)
    recs = pu.load_jsonl(kaggle / "working" / "maira2_records.jsonl")
    assert len(recs) == len(ns["sample"]) and all(r["ok"] for r in recs)
    assert {"claims.csv", "pilot_image_ids.csv", "sentences_to_check.csv"} <= set(os.listdir(kaggle / "working"))
    assert len(ns["claims"]) and set(ns["claims"]["finding"]) == {"Pleural effusion", "Cardiomegaly"}
    before = len(recs)  # running again must not repeat finished images
    mr.run(fake_maira, ns["sample"], ns["votes"], f"{ns['DATA']}/train", ns["RECORDS"])
    assert len(pu.load_jsonl(ns["RECORDS"])) == before


def test_broken_setup_stops_early_and_is_recorded(kaggle, monkeypatch):
    class Broken:
        revision = "x"

        def report(self, image):
            raise ValueError("boom")

    train = pd.read_csv(next((kaggle / "input").iterdir()) / "train.csv")
    votes = pu.reader_votes(train)
    out = kaggle / "working" / "r.jsonl"
    with pytest.raises(RuntimeError, match="first 3 images"):
        mr.run(Broken(), pu.select_pilot(votes, 4, 6), votes, f"{next((kaggle / 'input').iterdir())}/train", out)
    recs = pu.load_jsonl(out)
    assert len(recs) == 3 and not any(r["ok"] for r in recs) and "boom" in recs[0]["error"]
