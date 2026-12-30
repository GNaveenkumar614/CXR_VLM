import json

import pytest

from boxtrust.inference.records import append_record, read_records


def test_missing_file_is_empty(tmp_path):
    assert read_records(tmp_path / "missing") == []


def test_successful_retry_replaces_a_failure(tmp_path):
    path = tmp_path / "r.jsonl"
    append_record(path, {"image_id": "a", "ok": False, "error": "x"})
    append_record(path, {"image_id": "a", "ok": True})
    assert [r["ok"] for r in read_records(path)] == [True]


def test_half_written_line_does_not_damage_the_next_record(tmp_path):
    path = tmp_path / "r.jsonl"
    append_record(path, {"image_id": "a", "ok": True})
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"image_id": "b", "o')  # the session died here
    append_record(path, {"image_id": "c", "ok": True})
    assert [r["image_id"] for r in read_records(path)] == ["a", "c"]


def test_records_from_the_original_pilot_are_converted(tmp_path):
    old = {"image_id": "a", "ok": True, "width": 100, "height": 200, "model_revision": "m",
           "sentences": [{"sentence": "s", "boxes": [[0, 0, 1, 1]], "word_probs": [.5], "box_probs": [.6],
                          "min_word_prob": .5, "states": {}}],
           "asked": [{"finding": "Atelectasis", "boxes": [[0, 0, 1, 1]]}]}
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps(old) + "\n" + json.dumps({"image_id": "b", "ok": False}) + "\n", encoding="utf-8")
    record, failure = read_records(path)
    square = pytest.approx((0, .25, 1, .75))
    assert record["sentences"] == [{"sentence": "s", "boxes": [square], "word_probs": [.5], "box_probs": [.6]}]
    assert record["asked"][0]["boxes"] == [square]
    assert record["settings_id"] is None and not failure["ok"]


def test_unknown_schema_is_an_error(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text('{"schema": 99, "image_id": "a", "ok": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown schema 99"):
        read_records(path)
