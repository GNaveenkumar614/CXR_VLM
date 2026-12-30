"""Saved model outputs: one JSON object per line and per image.

A record holds what the model wrote, never our interpretation of it. Sentence labels, verdicts
and signals are computed later, so changing a rule does not need another GPU run.

Schema 1 is the original pilot notebook: boxes are in MAIRA-2's central-square frame.
Schema 2 stores boxes in full-image coordinates. Schema 1 files are converted when read.
"""
import json
import os
from pathlib import Path

from boxtrust.geometry import centre_crop_to_full

SCHEMA = 2


def append_record(path, record: dict) -> None:
    """Add one record. If an earlier session died in the middle of a line, start a new line first."""
    path = Path(path)
    unfinished = False
    if path.exists() and path.stat().st_size:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            unfinished = f.read(1) != b"\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(("\n" if unfinished else "") + json.dumps({"schema": SCHEMA, **record}) + "\n")


def read_records(path) -> list[dict]:
    """The latest record for each image, so a successful retry replaces an earlier failure."""
    path = Path(path)
    if not path.exists():
        return []
    latest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:  # half-written line from an interrupted session
            continue
        latest[record["image_id"]] = _to_current_schema(record)
    return list(latest.values())


def _to_current_schema(record: dict) -> dict:
    schema = record.get("schema", 1)
    if schema == SCHEMA:
        return record
    if schema != 1:
        raise ValueError(f"record {record['image_id']} has unknown schema {schema}")
    record = {**record, "schema": SCHEMA, "settings_id": None, "code_version": None}
    if not record["ok"]:
        return record

    def to_full(boxes):
        return [centre_crop_to_full(b, record["width"], record["height"]) for b in boxes]

    raw_keys = ("sentence", "word_probs", "box_probs")
    record["sentences"] = [{**{k: s[k] for k in raw_keys}, "boxes": to_full(s["boxes"])}
                           for s in record["sentences"]]
    record["asked"] = [{**a, "boxes": to_full(a["boxes"])} for a in record["asked"]]
    return record
