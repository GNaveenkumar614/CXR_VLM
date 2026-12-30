import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pilot_utils as pu

P, N, U = "positive", "negative", "uncertain"


@pytest.mark.parametrize("sentence,expected", [
    ("There is a large right pleural effusion.", {"Pleural effusion": P}),
    ("No pneumothorax is identified.", {}),
    ("There is no focal consolidation, pleural effusion, or pneumothorax.", {"Consolidation": N, "Pleural effusion": N}),
    ("Small left pleural effusion with adjacent atelectasis.", {"Pleural effusion": P, "Atelectasis": P}),
    ("Left basilar opacity may represent atelectasis or consolidation.",
     {"Lung Opacity": P, "Atelectasis": U, "Consolidation": U}),
    ("No pleural effusion, but there is bibasilar atelectasis.", {"Pleural effusion": N, "Atelectasis": P}),
    ("The heart is mildly enlarged.", {"Cardiomegaly": P}),
    ("The cardiac silhouette is enlarged.", {"Cardiomegaly": P}),
    ("Moderate cardiomegaly.", {"Cardiomegaly": P}),
    ("There is no cardiomegaly.", {"Cardiomegaly": N}),
    ("The heart is not enlarged.", {"Cardiomegaly": N}),
    ("The heart size is normal.", {"Cardiomegaly": N}),
    ("Heart size is top normal.", {"Cardiomegaly": U}),
    ("Heart size is borderline enlarged.", {"Cardiomegaly": U}),
    ("The cardiomediastinal silhouette is within normal limits.", {}),
    ("A small effusion cannot be excluded.", {"Pleural effusion": U}),
    ("Pericardial effusion.", {}),
    ("The right pleural effusion has resolved.", {"Pleural effusion": N}),
    ("No significant change in the left pleural effusion.", {"Pleural effusion": P}),
    ("There is a 2 cm nodule in the right upper lobe.", {"Nodule/Mass": P}),
    ("No suspicious nodules or masses.", {"Nodule/Mass": N}),
    ("Biapical pleural thickening.", {"Pleural thickening": P}),
    ("The lungs are clear without focal opacity.", {"Lung Opacity": N}),
    ("Right lower lobe infiltrate.", {"Lung Opacity": P}),
    ("The lungs are clear.", {}),
])
def test_label_sentence(sentence, expected):
    assert pu.label_sentence(sentence) == expected


def test_parse_grounded_boxes_and_truncation():
    text = ("<obj> Right effusion.<box><x5><y27><x44><y66></box><box><x0><y0><x9><y9></box></obj>"
            "<obj> No pneumothorax.</obj><obj> Unfinished<box><x1>")
    got = pu.parse_grounded(text)
    assert [g["sentence"] for g in got] == ["Right effusion.", "No pneumothorax."]
    assert got[0]["boxes"][0] == pytest.approx((0.055, 0.275, 0.445, 0.665))  # matches the model card example
    assert len(got[0]["boxes"]) == 2 and got[1]["boxes"] == [] and got[1]["box_span"] is None
    a, b = got[0]["text_span"]
    assert text[a:b].strip() == "Right effusion."


def test_tokens_map_to_the_right_characters():
    pieces = ["<obj>", " No", " eff", "usion", ".", "</obj>", ""]
    decode = lambda ids: "".join(pieces[i] for i in ids)
    ends = pu.token_char_ends(decode, list(range(len(pieces))))
    span = pu.parse_grounded("".join(pieces))[0]["text_span"]
    assert pu.tokens_in_span(ends, span) == [1, 2, 3, 4]


@pytest.mark.parametrize("w,h,full", [(200, 100, (0.25, 0, 0.75, 1)), (100, 200, (0, 0.25, 1, 0.75)), (90, 90, (0, 0, 1, 1))])
def test_crop_to_original(w, h, full):
    assert pu.crop_to_original((0, 0, 1, 1), w, h) == pytest.approx(full)
    assert pu.crop_to_original((0.5, 0.5, 0.5, 0.5), w, h) == pytest.approx((0.5,) * 4)


def test_union_iou_hand_values():
    a = [(0, 0, .5, 1)]
    assert pu.union_iou(a, a) == pytest.approx(1)
    assert pu.union_iou(a, [(.5, 0, 1, 1)]) == 0
    assert pu.union_iou(a, [(.25, 0, .75, 1)]) == pytest.approx(1 / 3)
    assert pu.union_iou([(0, 0, .5, 1), (0, 0, .5, 1)], a) == pytest.approx(1)  # duplicates not double counted
    assert pu.union_iou([(0, 0, .5, .5), (.5, .5, 1, 1)], [(0, 0, 1, 1)]) == pytest.approx(.5)
    assert pu.union_iou([], a) == 0


def test_union_iou_matches_pixel_count():
    rng = np.random.default_rng(0)
    for _ in range(20):
        sets = []
        for _ in range(2):
            p = np.sort(rng.integers(0, 41, (3, 2, 2)), axis=1)
            sets.append([(x0, y0, x1, y1) for (x0, y0), (x1, y1) in p if x1 > x0 and y1 > y0])
        masks = []
        for s in sets:
            m = np.zeros((40, 40), bool)
            for x0, y0, x1, y1 in s:
                m[x0:x1, y0:y1] = True
            masks.append(m)
        want = (masks[0] & masks[1]).sum() / max(1, (masks[0] | masks[1]).sum())
        assert pu.union_iou(*[[tuple(v / 40 for v in b) for b in s] for s in sets]) == pytest.approx(want)


def test_auroc():
    assert pu.auroc([3, 2, 1, 0], [1, 1, 0, 0]) == 1
    assert pu.auroc([1, 1], [1, 0]) == .5
    assert pu.auroc([np.nan, 2, 1], [1, 1, 0]) == 1
    assert np.isnan(pu.auroc([1], [1]))


def make_train(n=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        image_id = f"{i:032x}"
        abnormal = i % 3 == 0
        for r in ("R1", "R2", "R3"):
            hits = [f for k, f in enumerate(pu.FINDINGS) if abnormal and (i // 3) % 7 == k and rng.random() < .85]
            for f in hits:
                rows += [(image_id, f, r, 10, 20, 50, 60)] * 2
            if not hits:
                rows.append((image_id, pu.NO_FINDING, r, np.nan, np.nan, np.nan, np.nan))
    return pd.DataFrame(rows, columns=["image_id", "class_name", "rad_id", "x_min", "y_min", "x_max", "y_max"])


def test_votes_count_readers_not_boxes():
    v = pu.reader_votes(make_train())
    assert v.to_numpy().max() == 3


def test_selection_is_deterministic_unique_and_enriched():
    v = pu.reader_votes(make_train())
    a, b = pu.select_pilot(v, 10, 20), pu.select_pilot(v, 10, 20)
    assert a.equals(b) and a["image_id"].is_unique
    for f in pu.FINDINGS:
        assert (v.loc[a["image_id"], f] >= 2).sum() >= 10
    normal = a[a["selected_for"] == pu.NO_FINDING]["image_id"]
    assert len(normal) == 20 and (v.loc[normal, pu.NO_FINDING] == 3).all()


def test_verdict_strict_and_lenient():
    row = pd.Series({"Lung Opacity": 0, "Consolidation": 3, "Cardiomegaly": 1})
    assert pu.verdict("Lung Opacity", row) == "false"
    assert pu.verdict("Lung Opacity", row, lenient=True) == "true"
    assert pu.verdict("Cardiomegaly", row) == "disputed"


def write_dicom(path, arr, photometric="MONOCHROME2", window=None):
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.1"
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.SOPClassUID, ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPClassUID, ds.file_meta.MediaStorageSOPInstanceUID
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    if window:
        ds.WindowCenter, ds.WindowWidth = window
    ds.PixelData = arr.astype("<u2").tobytes()
    ds.save_as(path, enforce_file_format=True)


def test_render_dicom(tmp_path):
    ramp = np.tile(np.linspace(0, 4095, 50).astype(int), (30, 1))
    for name, kw in {"m2": {}, "m1": {"photometric": "MONOCHROME1"}, "win": {"window": (2048, 400)}}.items():
        write_dicom(tmp_path / f"{name}.dicom", ramp, **kw)
    m2, meta = pu.render_dicom(tmp_path / "m2.dicom")
    assert m2.size == (50, 30) and m2.mode == "RGB" and (meta["width"], meta["height"]) == (50, 30)
    left, right = m2.getpixel((0, 0))[0], m2.getpixel((49, 0))[0]
    assert (left, right) == (0, 255)
    m1, _ = pu.render_dicom(tmp_path / "m1.dicom")
    assert (m1.getpixel((0, 0))[0], m1.getpixel((49, 0))[0]) == (255, 0)
    win, meta = pu.render_dicom(tmp_path / "win.dicom")
    assert meta["has_window"] and win.getpixel((10, 0))[0] == 0 and win.getpixel((40, 0))[0] == 255


def test_load_jsonl_skips_half_written_line(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text(json.dumps({"a": 1}) + "\n" + '{"a": 2, "b"')
    assert pu.load_jsonl(f) == [{"a": 1}]
    assert pu.load_jsonl(tmp_path / "missing") == []


def test_gate():
    c = pd.DataFrame({"true": [10, 10, 10, 10, 3], "false": [10, 12, 30, 10, 50], "disputed": 0}, index=list("abcde"))
    assert pu.gate(c) == (True, list("abcd"))
    assert pu.gate(c.iloc[1:])[0] is False
